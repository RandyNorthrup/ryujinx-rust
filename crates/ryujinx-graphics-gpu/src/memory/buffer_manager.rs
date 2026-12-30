// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Buffer manager -- orchestrates buffer binding for compute and graphics.
//!
//! Tracks index, vertex, transform feedback, uniform, and storage buffer
//! bindings. Commits them to the host pipeline on demand.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.BufferManager`.

use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

static CBUF_PROF_COMMITS: AtomicU64 = AtomicU64::new(0);
static CBUF_PROF_SYNC_ALL: AtomicU64 = AtomicU64::new(0);
static CBUF_PROF_IB_NS: AtomicU64 = AtomicU64::new(0);
static CBUF_PROF_VB_NS: AtomicU64 = AtomicU64::new(0);
static CBUF_PROF_SSBO_NS: AtomicU64 = AtomicU64::new(0);
static CBUF_PROF_UBO_NS: AtomicU64 = AtomicU64::new(0);
static CBUF_PROF_SUP_NS: AtomicU64 = AtomicU64::new(0);
static CBUF_PROF_UBO_FAST_HIT: AtomicU64 = AtomicU64::new(0);
static CBUF_PROF_UBO_SYNC_HIT: AtomicU64 = AtomicU64::new(0);
static CBUF_PROF_UBO_CACHE_MISS: AtomicU64 = AtomicU64::new(0);
static CBUF_PROF_UBO_MULTI: AtomicU64 = AtomicU64::new(0);
static CBUF_PROF_UBO_GAL_NS: AtomicU64 = AtomicU64::new(0);

/// Returns `(commits, sync_all_cnt, ib_ns, vb_ns, ssbo_ns, ubo_ns, sup_ns)`
/// recorded while `RYUJINX_PERF_PROFILE=1` is active.
#[must_use]
pub fn cbuf_sub_prof() -> (u64, u64, u64, u64, u64, u64, u64) {
    (
        CBUF_PROF_COMMITS.load(Ordering::Relaxed),
        CBUF_PROF_SYNC_ALL.load(Ordering::Relaxed),
        CBUF_PROF_IB_NS.load(Ordering::Relaxed),
        CBUF_PROF_VB_NS.load(Ordering::Relaxed),
        CBUF_PROF_SSBO_NS.load(Ordering::Relaxed),
        CBUF_PROF_UBO_NS.load(Ordering::Relaxed),
        CBUF_PROF_SUP_NS.load(Ordering::Relaxed),
    )
}

/// Returns `(fast_hit, sync_hit, cache_miss, multi_range, gal_ns)` inside UBO
/// binding commits while `RYUJINX_PERF_PROFILE=1` is active.
///
/// `fast_hit` counts lookups bound without entering the synchronization path,
/// `sync_hit` those that found data to upload (or to copy back from a virtual
/// buffer) in an already resolved buffer. What a `SyncBatch` uploaded before the
/// lookups is no longer found by them.
#[must_use]
pub fn cbuf_ubo_detail_prof() -> (u64, u64, u64, u64, u64) {
    (
        CBUF_PROF_UBO_FAST_HIT.load(Ordering::Relaxed),
        CBUF_PROF_UBO_SYNC_HIT.load(Ordering::Relaxed),
        CBUF_PROF_UBO_CACHE_MISS.load(Ordering::Relaxed),
        CBUF_PROF_UBO_MULTI.load(Ordering::Relaxed),
        CBUF_PROF_UBO_GAL_NS.load(Ordering::Relaxed),
    )
}

#[inline]
fn diag_ib_vb_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

/// Per-channel IB / VB / lazy-UBO hit-rate counters (`RYUJINX_DIAG_STATS=1`).
struct IbVbUboDiag {
    enabled: bool,
    ib_same: u64,
    ib_unmap_hit: u64,
    ib_pool_hit: u64,
    ib_hash_hit: u64,
    ib_direct_hit: u64,
    ib_cache_hit: u64,
    ib_multi_hit: u64,
    ib_slow_contig: u64,
    ib_slow_multi: u64,
    ib_slow_multi_grow: u64,
    ib_slow_multi_cold: u64,
    ib_slow_multi_cg: u64,
    ib_slow_multi_unmap_stop: u64,
    ib_slow_unmap: u64,
    vb_same: u64,
    vb_unmap_hit: u64,
    vb_pool_hit: u64,
    vb_hash_hit: u64,
    vb_direct_hit: u64,
    vb_cache_hit: u64,
    vb_multi_hit: u64,
    vb_slow_contig: u64,
    vb_slow_multi: u64,
    vb_slow_unmap: u64,
    ubo_lazy_skip: u64,
    ubo_lazy_defer: u64,
    ubo_resolve: u64,
    ubo_resolve_pp: u64,
    ubo_resolve_pool: u64,
    ubo_resolve_hash: u64,
    ubo_resolve_cache: u64,
    ubo_resolve_slow: u64,
    cbuf_ib_ns: u64,
    cbuf_vb_ns: u64,
    cbuf_ssbo_ns: u64,
    cbuf_ubo_bind_ns: u64,
    cbuf_ubo_sync_ns: u64,
    cbuf_vk_call_ns: u64,
    cbuf_tbo_ns: u64,
    ubo_bind_p1_ns: u64,
    ubo_bind_p2_ns: u64,
    ubo_bind_p2_cnt: u64,
    ubo_bind_unchanged_skips: u64,
    ubo_bind_sfdg_hits: u64,
    ubo_bind_p1_dirty_syncs: u64,
    ubo_bind_p1_vol_syncs: u64,
    ubo_p2_multi: u64,
    ubo_p2_slot_miss: u64,
    ubo_p2_vdeps: u64,
    ubo_p2_dirty_range: u64,
    ubo_p2_non_gran: u64,
}

impl IbVbUboDiag {
    fn new() -> Self {
        Self {
            enabled: diag_ib_vb_enabled(),
            ib_same: 0,
            ib_unmap_hit: 0,
            ib_pool_hit: 0,
            ib_hash_hit: 0,
            ib_direct_hit: 0,
            ib_cache_hit: 0,
            ib_multi_hit: 0,
            ib_slow_contig: 0,
            ib_slow_multi: 0,
            ib_slow_multi_grow: 0,
            ib_slow_multi_cold: 0,
            ib_slow_multi_cg: 0,
            ib_slow_multi_unmap_stop: 0,
            ib_slow_unmap: 0,
            vb_same: 0,
            vb_unmap_hit: 0,
            vb_pool_hit: 0,
            vb_hash_hit: 0,
            vb_direct_hit: 0,
            vb_cache_hit: 0,
            vb_multi_hit: 0,
            vb_slow_contig: 0,
            vb_slow_multi: 0,
            vb_slow_unmap: 0,
            ubo_lazy_skip: 0,
            ubo_lazy_defer: 0,
            ubo_resolve: 0,
            ubo_resolve_pp: 0,
            ubo_resolve_pool: 0,
            ubo_resolve_hash: 0,
            ubo_resolve_cache: 0,
            ubo_resolve_slow: 0,
            cbuf_ib_ns: 0,
            cbuf_vb_ns: 0,
            cbuf_ssbo_ns: 0,
            cbuf_ubo_bind_ns: 0,
            cbuf_ubo_sync_ns: 0,
            cbuf_vk_call_ns: 0,
            cbuf_tbo_ns: 0,
            ubo_bind_p1_ns: 0,
            ubo_bind_p2_ns: 0,
            ubo_bind_p2_cnt: 0,
            ubo_bind_unchanged_skips: 0,
            ubo_bind_sfdg_hits: 0,
            ubo_bind_p1_dirty_syncs: 0,
            ubo_bind_p1_vol_syncs: 0,
            ubo_p2_multi: 0,
            ubo_p2_slot_miss: 0,
            ubo_p2_vdeps: 0,
            ubo_p2_dirty_range: 0,
            ubo_p2_non_gran: 0,
        }
    }
}

impl Drop for IbVbUboDiag {
    fn drop(&mut self) {
        if !self.enabled {
            return;
        }
        let ib_slow = self.ib_slow_contig + self.ib_slow_multi + self.ib_slow_unmap;
        let vb_slow = self.vb_slow_contig + self.vb_slow_multi + self.vb_slow_unmap;
        let total = self.ib_same
            + self.ib_unmap_hit
            + self.ib_pool_hit
            + self.ib_hash_hit
            + self.ib_direct_hit
            + self.ib_cache_hit
            + self.ib_multi_hit
            + ib_slow
            + self.vb_same
            + self.vb_unmap_hit
            + self.vb_pool_hit
            + self.vb_hash_hit
            + self.vb_direct_hit
            + self.vb_cache_hit
            + self.vb_multi_hit
            + vb_slow
            + self.ubo_lazy_skip
            + self.ubo_lazy_defer
            + self.ubo_resolve;
        if total == 0 {
            return;
        }
        eprintln!(
            "[diag-ib-vb] ib[same={} unmap={} pool={} hash={} dir={} cache={} multi={} slow={}(c={} m={}(g={} c={} cg={} us={}) u={})] vb[same={} unmap={} pool={} hash={} dir={} cache={} multi={} slow={}(c={} m={} u={})] ubo[skip={} defer={} res={}(pp={} pool={} hash={} cache={} slow={})]",
            self.ib_same,
            self.ib_unmap_hit,
            self.ib_pool_hit,
            self.ib_hash_hit,
            self.ib_direct_hit,
            self.ib_cache_hit,
            self.ib_multi_hit,
            ib_slow,
            self.ib_slow_contig,
            self.ib_slow_multi,
            self.ib_slow_multi_grow,
            self.ib_slow_multi_cold,
            self.ib_slow_multi_cg,
            self.ib_slow_multi_unmap_stop,
            self.ib_slow_unmap,
            self.vb_same,
            self.vb_unmap_hit,
            self.vb_pool_hit,
            self.vb_hash_hit,
            self.vb_direct_hit,
            self.vb_cache_hit,
            self.vb_multi_hit,
            vb_slow,
            self.vb_slow_contig,
            self.vb_slow_multi,
            self.vb_slow_unmap,
            self.ubo_lazy_skip,
            self.ubo_lazy_defer,
            self.ubo_resolve,
            self.ubo_resolve_pp,
            self.ubo_resolve_pool,
            self.ubo_resolve_hash,
            self.ubo_resolve_cache,
            self.ubo_resolve_slow,
        );
        let cbuf_total = self.cbuf_ib_ns
            + self.cbuf_vb_ns
            + self.cbuf_ssbo_ns
            + self.cbuf_ubo_bind_ns
            + self.cbuf_ubo_sync_ns
            + self.cbuf_vk_call_ns
            + self.cbuf_tbo_ns;
        if cbuf_total > 0 {
            eprintln!(
                "[diag-cbuf-break] total={:.1}ms ib={:.1}ms vb={:.1}ms ssbo={:.1}ms ubo_bind={:.1}ms ubo_sync={:.1}ms vk_call={:.1}ms tbo={:.1}ms",
                cbuf_total as f64 / 1e6,
                self.cbuf_ib_ns as f64 / 1e6,
                self.cbuf_vb_ns as f64 / 1e6,
                self.cbuf_ssbo_ns as f64 / 1e6,
                self.cbuf_ubo_bind_ns as f64 / 1e6,
                self.cbuf_ubo_sync_ns as f64 / 1e6,
                self.cbuf_vk_call_ns as f64 / 1e6,
                self.cbuf_tbo_ns as f64 / 1e6,
            );
        }
        if self.ubo_bind_p1_ns + self.ubo_bind_p2_ns > 0 {
            eprintln!(
                "[diag-ubo-bind] p1={:.1}ms p2={:.1}ms(cnt={}) unch={} sfdg={} p1_inline={}(dirty={} vol={})",
                self.ubo_bind_p1_ns as f64 / 1e6,
                self.ubo_bind_p2_ns as f64 / 1e6,
                self.ubo_bind_p2_cnt,
                self.ubo_bind_unchanged_skips,
                self.ubo_bind_sfdg_hits,
                self.ubo_bind_p1_dirty_syncs + self.ubo_bind_p1_vol_syncs,
                self.ubo_bind_p1_dirty_syncs,
                self.ubo_bind_p1_vol_syncs,
            );
            if self.ubo_bind_p2_cnt > 0 {
                eprintln!(
                    "[diag-ubo-p2-why] multi={} slot_miss={} vdeps={} dirty_range={} non_gran={}",
                    self.ubo_p2_multi,
                    self.ubo_p2_slot_miss,
                    self.ubo_p2_vdeps,
                    self.ubo_p2_dirty_range,
                    self.ubo_p2_non_gran,
                );
            }
        }
    }
}

use ryujinx_graphics_gal::enums::IndexType;
use ryujinx_graphics_gal::types::{
    BufferAssignment, BufferRange, Capabilities, VertexBufferDescriptor,
};
use ryujinx_graphics_gal::{Pipeline, Renderer, ShaderStage};
use ryujinx_graphics_shader::descriptors::BufferDescriptor;
use ryujinx_graphics_shader::enums::{BufferUsageFlags, TextureUsageFlags};
use ryujinx_memory::range::{AddressRange, MemoryRange, MultiRange};

use crate::constants;
use crate::image::TextureBindingInfo;
use crate::memory::buffer::{
    BOUND_KIND_IB, BOUND_KIND_SSBO, BOUND_KIND_TF, BOUND_KIND_UBO, BOUND_KIND_VB, Buffer,
    compact_cpu_gen,
};
use crate::memory::buffer_cache::BufferCache;
use crate::memory::{
    BufferBounds, BufferStage, BufferTextureArrayBinding, BufferTextureBinding, IndexBuffer,
    MemoryManager, MultiRangeBuffer, PTE_UNMAPPED, VertexBuffer,
};
use crate::shader::{CachedShaderBindings, CachedShaderProgram};

use ryujinx_common::utilities::bit_utils;

// ---------------------------------------------------------------------------
// Per-slot resolved buffer cache
// ---------------------------------------------------------------------------

/// Number of sets that [`PhysBufCache`] finds buffers in by address.
const PHYS_BUF_CACHE_SETS: usize = 512;

/// Number of buffers in each of them. Games pack several small ones into the same 1 MiB
/// block of memory.
const PHYS_BUF_CACHE_WAYS: usize = 8;

/// Number of most recently used buffers that [`PhysBufCache`] finds by range.
const PHYS_BUF_MRU_LEN: usize = 4;

/// Maximum 1 MiB hash buckets populated per [`PhysBufCache::insert`] (`64 MiB`).
const PHYS_BUF_MAX_INSERT_BUCKETS: u64 = 64;

/// Size of the channel-wide direct-mapped cache for genuine multi-range
/// read-only buffer bindings (`range.count() > 1`).
const MULTI_BUF_CACHE_LEN: usize = 2048;

/// Number of MRU enclosing read-only [`MultiRangeBuffer`] arenas kept per
/// channel so sub-slices inside virtual IB/VB pools resolve without
/// `BufferCache` lookups or `find_overlaps_multi` allocations.
const RECENT_MULTI_BUFS: usize = 8;

/// Number of inline LRU buffer ways kept per [`CachedSlot`].
const CACHED_SLOT_WAYS: usize = 8;

/// Number of inline LRU buffer ways kept for the single index-buffer slot so
/// alternating across more than 8 index arenas avoids `seed_buf` `Arc` churn.
const IB_CACHED_SLOT_WAYS: usize = 16;

/// [`CachedSlot::cache_gen`] of a slot that has nothing cached.
const NO_CACHE_GEN: u64 = u64::MAX;

/// [`CachedSlot::buf_ranges`] and [`RecentBufs::ranges`] entry of an empty way. No address
/// is inside of it.
const NO_BUF_RANGE: (u64, u64) = (u64::MAX, 0);

/// Every 1 MiB block of an aligned 512 MiB one has its own set, so that a large ring
/// buffer takes up few of them.
#[inline]
const fn phys_buf_hash(addr: u64) -> usize {
    (((addr >> 20) ^ (addr >> 30)) as usize) & (PHYS_BUF_CACHE_SETS - 1)
}

/// The most recently used out of a number of [`Buffer`]s.
struct RecentBufs<const WAYS: usize> {
    /// `(address, end_address)` of each of `bufs`, most recently used first.
    ranges: [(u64, u64); WAYS],
    bufs: [Option<Arc<Buffer>>; WAYS],
}

impl<const WAYS: usize> RecentBufs<WAYS> {
    const EMPTY: Self = Self {
        ranges: [NO_BUF_RANGE; WAYS],
        bufs: [const { None }; WAYS],
    };

    /// Returns the buffer that contains all of `[addr, addr + sz)`, if there is one.
    #[inline]
    fn find(&mut self, addr: u64, sz: u64) -> Option<&Arc<Buffer>> {
        let way = self.position(addr, sz)?;
        if way != 0 {
            self.ranges[..=way].rotate_right(1);
            self.bufs[..=way].rotate_right(1);
        }
        self.bufs[0].as_ref()
    }

    /// [`Self::find`] that does not count as a use.
    fn peek(&self, addr: u64, sz: u64) -> Option<&Buffer> {
        self.position(addr, sz)
            .and_then(|way| self.bufs[way].as_deref())
    }

    #[inline]
    fn position(&self, addr: u64, sz: u64) -> Option<usize> {
        let end = addr + sz;
        self.ranges
            .iter()
            .position(|&(buf_start, buf_end)| addr >= buf_start && end <= buf_end)
    }

    /// Put `buf` in front of the others, in place of the one with the same range or
    /// else of the least recently used one, promoting an already-present entry
    /// without `Arc::clone`/`Arc::drop` churn.
    #[inline]
    fn set_most_recent(&mut self, buf: &Arc<Buffer>) {
        let range = (buf.address(), buf.end_address());
        if let Some(way) = self.ranges.iter().position(|&known| known == range) {
            if way != 0 {
                self.ranges[..=way].rotate_right(1);
                self.bufs[..=way].rotate_right(1);
            }
            if !self.bufs[0].as_ref().is_some_and(|b| Arc::ptr_eq(b, buf)) {
                self.bufs[0] = Some(Arc::clone(buf));
            }
            return;
        }
        self.ranges.rotate_right(1);
        self.bufs.rotate_right(1);
        self.ranges[0] = range;
        self.bufs[0] = Some(Arc::clone(buf));
    }
}

/// Cache of live physical [`Buffer`]s, all of the same buffer cache generation.
///
/// The most recently used ones are found by any range inside of them, no matter how
/// far it is from the one they were looked up with before. All others are found by
/// the 1 MiB block that the range starts in, unless too many others were used there since.
struct PhysBufCache {
    recent: RecentBufs<PHYS_BUF_MRU_LEN>,
    /// Indexed by [`phys_buf_hash`].
    hashed: Box<[RecentBufs<PHYS_BUF_CACHE_WAYS>; PHYS_BUF_CACHE_SETS]>,
}

impl PhysBufCache {
    fn new() -> Self {
        Self {
            recent: RecentBufs::EMPTY,
            hashed: boxed_array(|| RecentBufs::EMPTY),
        }
    }

    /// Returns a cached buffer that contains all of `[addr, addr + sz)`.
    ///
    /// Probes the MRU table first, then returns directly from the 1 MiB
    /// set-associative table without cloning `Arc<Buffer>` or rotating `recent`.
    #[inline]
    fn find(&mut self, addr: u64, sz: u64) -> Option<&Arc<Buffer>> {
        if self.recent.position(addr, sz).is_some() {
            return self.recent.find(addr, sz);
        }
        self.hashed[phys_buf_hash(addr)].find(addr, sz)
    }

    /// [`Self::find`] that does not count as a use.
    fn peek(&self, addr: u64, sz: u64) -> Option<&Buffer> {
        self.recent
            .peek(addr, sz)
            .or_else(|| self.hashed[phys_buf_hash(addr)].peek(addr, sz))
    }

    /// Remember `buf`, which contains `addr`, populating every 1 MiB bucket
    /// spanned by `buf` (up to [`PHYS_BUF_MAX_INSERT_BUCKETS`]) so large
    /// multi-MiB arenas hit at any offset without falling through to `BufferCache`.
    fn insert(&mut self, addr: u64, buf: &Arc<Buffer>) {
        let start_addr = buf.address();
        let end_addr = buf.end_address();
        if end_addr > start_addr {
            let start_mb = start_addr >> 20;
            let last_mb = (end_addr - 1) >> 20;
            let total = last_mb - start_mb + 1;
            let (first_mb, count) = if total <= PHYS_BUF_MAX_INSERT_BUCKETS {
                (start_mb, total)
            } else {
                let focus = (addr >> 20).clamp(start_mb, last_mb);
                let max_first = last_mb + 1 - PHYS_BUF_MAX_INSERT_BUCKETS;
                (
                    focus.saturating_sub(8).clamp(start_mb, max_first),
                    PHYS_BUF_MAX_INSERT_BUCKETS,
                )
            };
            for i in 0..count {
                let bucket = phys_buf_hash((first_mb + i) << 20);
                self.hashed[bucket].set_most_recent(buf);
            }
        } else {
            self.hashed[phys_buf_hash(addr)].set_most_recent(buf);
        }
        self.recent.set_most_recent(buf);
    }

    fn clear(&mut self) {
        self.recent = RecentBufs::EMPTY;
        // Most sets are empty.
        for set in self.hashed.iter_mut().filter(|set| set.bufs[0].is_some()) {
            *set = RecentBufs::EMPTY;
        }
    }
}

/// Ranges of the slots of a draw or dispatch that the guest wrote to, all of them
/// synchronized at once ahead of resolving the slots.
///
/// Write-protecting the pages of a buffer after it was uploaded one by one takes as many
/// OS calls as there are slots, even if their pages are next to each other.
#[derive(Default)]
struct SyncBatch<'a> {
    first: Option<(&'a Buffer, u64, u64)>,
    /// All of them, once there is more than one.
    items: Vec<(&'a Buffer, u64, u64)>,
}

impl<'a> SyncBatch<'a> {
    /// Add what [`CachedSlot::pending_sync`] returned for a slot of `bound_kind`.
    #[inline]
    fn push(&mut self, pending: Option<(&'a Buffer, u64, u64)>, bound_kind: u8) {
        let Some(item) = pending else {
            return;
        };
        // How it is uploaded depends on that.
        item.0.mark_bound_kind(bound_kind);
        let Some(first) = self.first else {
            self.first = Some(item);
            return;
        };
        if self.items.is_empty() {
            self.items.push(first);
        }
        self.items.push(item);
    }

    /// Leaves a single one to its slot, as there is nothing to gain.
    /// Returns `true` when at least two ranges were batch-synchronized.
    #[inline]
    fn synchronize(self) -> bool {
        if !self.items.is_empty() {
            Buffer::synchronize_ranges_batched(&self.items);
            return true;
        }
        false
    }
}

#[inline]
const fn multi_buf_hash(sub0_pa: u64, sub0_sz: u64, sub1_pa: u64, total_size: u64) -> usize {
    const { assert!(MULTI_BUF_CACHE_LEN == 2048) };
    let mut h = sub0_pa.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= sub0_sz.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= sub1_pa.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= total_size.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 32;
    // The upper 11 bits, which is one of `MULTI_BUF_CACHE_LEN`.
    ((h.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize) & (MULTI_BUF_CACHE_LEN - 1)
}

/// Enclosing read-only [`MultiRangeBuffer`] cached across sub-slices so
/// virtual IB/VB arenas whose sub-meshes have distinct `(sub0_pa, sub0_sz)`
/// resolve in O(1) via `MultiRangeBuffer::get_range`.
struct CachedMultiBuf {
    multi_buf: Arc<MultiRangeBuffer>,
    cache_gen: u64,
    sync_seq: i32,
    bound_kind: u8,
    kind_fdg: u64,
    mod_seq: i32,
    virtual_mod_seq: i32,
    last_touched_frame: u64,
}

/// Number of direct-mapped entries caching enclosing sparse [`MultiRangeBuffer`]s
/// for writable multi-range storage buffers (`check_cache_generation` clears on
/// buffer-cache removal).
const WRITE_MULTI_BUF_CACHE_LEN: usize = 128;
/// Number of MRU enclosing sparse [`MultiRangeBuffer`]s checked on writable
/// multi-range sub-slice misses before locking `BufferCache::multi_range_buffers`.
const RECENT_WRITE_MULTI_BUFS: usize = 4;

#[inline]
const fn write_multi_buf_hash(sub0_pa: u64, sub0_sz: u64, sub1_pa: u64, total_size: u64) -> usize {
    const { assert!(WRITE_MULTI_BUF_CACHE_LEN == 128) };
    let mut h = sub0_pa.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= sub0_sz.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= sub1_pa.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= total_size.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 32;
    ((h.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 57) as usize) & (WRITE_MULTI_BUF_CACHE_LEN - 1)
}

/// Cached enclosing sparse [`MultiRangeBuffer`] for one writable multi-range
/// storage buffer binding.
///
/// Only sparse virtual buffers are cached here; non-sparse buffers fall through
/// to [`BufferCache::get_buffer_range_multi_cached`] so `add_modified_region`
/// and `virtual_modified_sequence` updates stay identical.
#[derive(Clone)]
struct CachedWriteMultiSlot {
    sub0_pa: u64,
    sub0_sz: u64,
    sub1_pa: u64,
    total_size: u64,
    range: MultiRange,
    multi_buf: Arc<MultiRangeBuffer>,
    cache_gen: u64,
    last_touched_frame: u64,
}

/// Channel-local cache of enclosing sparse [`MultiRangeBuffer`]s for writable
/// multi-range storage buffers, avoiding `BufferCache::multi_range_buffers`
/// lock + overlap-vector allocations on every compute/graphics write bind.
struct WriteMultiBufCache {
    slots: Box<[Option<CachedWriteMultiSlot>; WRITE_MULTI_BUF_CACHE_LEN]>,
    recent: [Option<(Arc<MultiRangeBuffer>, u64, u64)>; RECENT_WRITE_MULTI_BUFS],
}

impl WriteMultiBufCache {
    fn new() -> Self {
        Self {
            slots: boxed_array(|| None),
            recent: [const { None }; RECENT_WRITE_MULTI_BUFS],
        }
    }

    fn clear(&mut self) {
        self.slots.fill(None);
        self.recent.fill_with(|| None);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn lookup(
        &mut self,
        wh: usize,
        cache_gen: u64,
        sub0_pa: u64,
        sub0_sz: u64,
        sub1_pa: u64,
        total_size: u64,
        range: &MultiRange,
        cur_frame: u64,
        buffer_cache: &BufferCache,
    ) -> Option<&MultiRangeBuffer> {
        let direct_hit = self.slots[wh].as_ref().is_some_and(|slot| {
            slot.cache_gen == cache_gen
                && slot.sub0_pa == sub0_pa
                && slot.sub0_sz == sub0_sz
                && slot.sub1_pa == sub1_pa
                && slot.total_size == total_size
                && slot.range == *range
                && slot.multi_buf.is_sparse()
        });
        if direct_hit {
            if let Some(slot) = self.slots[wh].as_mut() {
                if slot.last_touched_frame != cur_frame {
                    slot.last_touched_frame = cur_frame;
                    buffer_cache.touch_multi_range_buffer(&slot.multi_buf);
                }
            }
            return self.slots[wh].as_ref().map(|slot| slot.multi_buf.as_ref());
        }
        let way = self.recent.iter().position(|slot| {
            slot.as_ref().is_some_and(|(mb, cg, _)| {
                *cg == cache_gen && mb.is_sparse() && mb.range().contains(range)
            })
        })?;
        if way != 0 {
            self.recent[..=way].rotate_right(1);
        }
        if let Some((mb, _, touched)) = self.recent[0].as_mut() {
            if *touched != cur_frame {
                *touched = cur_frame;
                buffer_cache.touch_multi_range_buffer(mb);
            }
        }
        self.recent[0].as_ref().map(|(mb, _, _)| mb.as_ref())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        wh: usize,
        sub0_pa: u64,
        sub0_sz: u64,
        sub1_pa: u64,
        total_size: u64,
        range: &MultiRange,
        multi_buf: Arc<MultiRangeBuffer>,
        cache_gen: u64,
        cur_frame: u64,
    ) {
        if let Some(way) = self.recent.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|(mb, _, _)| Arc::ptr_eq(mb, &multi_buf))
        }) {
            if way != 0 {
                self.recent[..=way].rotate_right(1);
            }
        } else {
            self.recent.rotate_right(1);
        }
        self.recent[0] = Some((Arc::clone(&multi_buf), cache_gen, cur_frame));
        self.slots[wh] = Some(CachedWriteMultiSlot {
            sub0_pa,
            sub0_sz,
            sub1_pa,
            total_size,
            range: range.clone(),
            multi_buf,
            cache_gen,
            last_touched_frame: cur_frame,
        });
    }
}

/// Cached host [`BufferRange`] + owning [`MultiRangeBuffer`] for one genuine
/// non-contiguous read-only binding slot.
#[derive(Clone)]
struct CachedMultiSlot {
    sub0_pa: u64,
    sub0_sz: u64,
    sub1_pa: u64,
    total_size: u64,
    range: MultiRange,
    multi_buf: Arc<MultiRangeBuffer>,
    host_range: BufferRange,
    cache_gen: u64,
    sync_seq: i32,
    bound_kind: u8,
    kind_fdg: u64,
    mod_seq: i32,
    virtual_mod_seq: i32,
    last_touched_frame: u64,
}

impl CachedMultiSlot {
    #[inline]
    fn matches(
        &self,
        cache_gen: u64,
        sub0_pa: u64,
        sub0_sz: u64,
        sub1_pa: u64,
        total_size: u64,
        range: &MultiRange,
    ) -> bool {
        self.cache_gen == cache_gen
            && self.sub0_pa == sub0_pa
            && self.sub0_sz == sub0_sz
            && self.sub1_pa == sub1_pa
            && self.total_size == total_size
            && self.range == *range
    }
}

/// Maximum physical buffer size (`256 KiB`, 64 pages) eligible for whole-buffer
/// [`Buffer::has_pending_cpu_sync_for_seq`] scans to stamp `buf_clean_seq`.
/// Larger pool arenas rely on narrow per-range `is_synced_for_seq` checks so
/// draws never scan multi-megabyte page bitmaps.
const MAX_WHOLE_BUF_CLEAN_SCAN_BYTES: u64 = 256 * 1024;

/// Low 30-bit frame mask stored inside [`CachedSlotImpl::last_touched_frame`],
/// leaving bit 31 free for [`VERIFIED_SPAN_VOLATILE_BIT`] while keeping
/// `size_of::<CachedSlot>() == 320`.
const TOUCHED_FRAME_MASK: u32 = 0x3FFF_FFFF;
/// Sentinel stored in the low 31 bits of [`CachedSlotImpl::last_touched_frame`]
/// when `bufs[0].touch_used_frame` has not been called for the current buffer.
const TOUCHED_FRAME_NONE: u32 = 0x7FFF_FFFF;
/// Bit 31 of [`CachedSlotImpl::last_touched_frame`]: set when every 4 KiB page
/// in `[verified_page_start_off, verified_page_end_off)` is confirmed
/// volatile-only and verified at `verified_cpu_gen`, letting `page_verified`
/// hit in O(1) across GPU-internal `cur_seq` advances without falling into
/// 6-atomic `Buffer::volatile_verified_ignoring_inline_span`.
const VERIFIED_SPAN_VOLATILE_BIT: u32 = 1u32 << 31;

/// Cached host [`BufferRange`] + owning [`Buffer`] for one single-subrange
/// read-only binding slot (UBO, read-only SSBO, VB, or IB), avoiding repeated
/// `RangeList` binary searches and `MultiRegionHandle` lock traffic across draws
/// within the same sequence number when `Buffer::force_dirty_gen` is unchanged.
///
/// Hot fields (`cache_gen`, `last_addr`, `last_size`, `last_sync_size`,
/// `synced_ubo_fdg`, `sync_seq`, `buf_clean_seq`, and `buf_ranges[0]`) are
/// packed into the first 64-byte cache line (`#[repr(C)]`) ahead of `bufs`.
#[repr(C)]
#[derive(Clone)]
struct CachedSlotImpl<const WAYS: usize> {
    /// [`BufferCache::removal_generation`] that `bufs` belong to, or [`NO_CACHE_GEN`].
    cache_gen: u64,
    last_addr: u64,
    last_size: u64,
    last_sync_size: u64,
    /// Global `fdg_ubo` at which this slot was last confirmed synchronized
    /// (used with `ubo_dirty_uid_bloom_since` for O(1) unchanged skips).
    synced_ubo_fdg: u64,
    sync_seq: i32,
    /// Sequence number at which the entire `bufs[0]` buffer was confirmed clean
    /// (zero dirty/volatile pages, zero pending inline dirties, zero virtual
    /// dependencies) for `force_dirty_gen`, or `i32::MIN`. Preserved across
    /// `invalidate_range` so ring-buffer offset advances inside the same
    /// `Buffer` skip redundant `is_synced_for_seq` checks.
    buf_clean_seq: i32,
    /// `(address, end_address)` of each of `bufs`, so that looking for a range
    /// does not have to load the buffers themselves. `buf_ranges[0]` resides at
    /// bytes `48..64` (cache line 0). A buffer never changes its range, it is
    /// replaced instead.
    buf_ranges: [(u64, u64); WAYS],
    range: BufferRange,
    force_dirty_gen: u64,
    granular_fdg: u64,
    /// `Buffer::uid` of `bufs[0]` (`0` when empty), enabling lock-free
    /// UBO dirty-bloom checks without dereferencing `Arc<Buffer>`.
    cached_buf_uid: u64,
    /// Sequence number at which `[verified_page_start_off, verified_page_end_off)`
    /// (byte offsets relative to `buf_ranges[0].0`) inside `bufs[0]` was
    /// confirmed synchronized with zero pending inline dirties for
    /// `(force_dirty_gen, granular_fdg)`, or `i32::MIN`. Preserved across
    /// `invalidate_range` so `+256B` UBO steps within the same 4 KiB page skip
    /// `Buffer` tracking/bitmap probes even on large/volatile buffers.
    verified_page_seq: i32,
    verified_page_start_off: u32,
    verified_page_end_off: u32,
    /// Compact non-zero tag of `guest_cpu_write_gen` paired with
    /// `[verified_page_start_off, verified_page_end_off)` (`0` when untracked
    /// or invalid), allowing granular volatile-only UBO pages to skip redundant
    /// re-hashing across GPU-internal sequence advances while re-syncing
    /// immediately on any new submission, CPU sync wait, frame boundary, or
    /// `force_dirty_gen`/`granular_fdg` bump.
    verified_cpu_gen: u32,
    /// Last `cur_seq` at which `try_mark_whole_clean_for_seq` was already probed
    /// for `bufs[0]`, skipping repeated atomic probes on dirty streaming arenas.
    whole_clean_tried_seq: i32,
    /// Low 30-bit frame tag of the last presented frame in which
    /// `bufs[0].touch_used_frame` was called (`TOUCHED_FRAME_NONE` = never),
    /// skipping redundant atomic updates on repeated binds in the same frame.
    /// Bit 31 stores [`VERIFIED_SPAN_VOLATILE_BIT`] (`verified_span_is_volatile`).
    last_touched_frame: u32,
    /// Inline LRU of recent physical buffers bound to this slot (`bufs[0]`
    /// is MRU), avoiding `BufferCache` lookups and `Arc` refcount churn when a
    /// slot rotates across scene/material/object buffers per frame.
    bufs: [Option<Arc<Buffer>>; WAYS],
    /// Cache for genuine multi-range bindings (`range.count() > 1` whose active
    /// read range does not fit inside sub-range 0), avoiding `MultiRangeList`
    /// locks on repeated draws with the same non-contiguous UBO/SSBO. Few slots
    /// ever have one, so it does not take up space in all of them.
    last_multi: Option<Box<CachedMultiSlot>>,
}

type CachedSlot = CachedSlotImpl<CACHED_SLOT_WAYS>;

const _: () = {
    assert!(std::mem::offset_of!(CachedSlot, cache_gen) < 64);
    assert!(std::mem::offset_of!(CachedSlot, last_addr) < 64);
    assert!(std::mem::offset_of!(CachedSlot, last_size) < 64);
    assert!(std::mem::offset_of!(CachedSlot, last_sync_size) < 64);
    assert!(std::mem::offset_of!(CachedSlot, synced_ubo_fdg) < 64);
    assert!(std::mem::offset_of!(CachedSlot, sync_seq) < 64);
    assert!(std::mem::offset_of!(CachedSlot, buf_clean_seq) < 64);
    assert!(std::mem::offset_of!(CachedSlot, buf_ranges) + 16 <= 64);
    assert!(std::mem::size_of::<CachedSlot>() <= 320);
};

impl<const WAYS: usize> Default for CachedSlotImpl<WAYS> {
    fn default() -> Self {
        Self {
            cache_gen: NO_CACHE_GEN,
            last_addr: u64::MAX,
            last_size: 0,
            last_sync_size: 0,
            synced_ubo_fdg: 0,
            sync_seq: i32::MIN,
            buf_clean_seq: i32::MIN,
            buf_ranges: [NO_BUF_RANGE; WAYS],
            range: BufferRange::EMPTY,
            force_dirty_gen: 0,
            granular_fdg: 0,
            cached_buf_uid: 0,
            verified_page_seq: i32::MIN,
            verified_page_start_off: 0,
            verified_page_end_off: 0,
            verified_cpu_gen: 0,
            whole_clean_tried_seq: i32::MIN,
            last_touched_frame: TOUCHED_FRAME_NONE,
            bufs: [const { None }; WAYS],
            last_multi: None,
        }
    }
}

impl<const WAYS: usize> CachedSlotImpl<WAYS> {
    #[inline]
    fn invalidate(&mut self) {
        self.cache_gen = NO_CACHE_GEN;
        self.clear_bufs();
        self.last_multi = None;
        self.invalidate_range();
    }

    /// Invalidates this slot unless its cached `Arc<Buffer>`s already belong to
    /// `keep_cache_gen`, in which case only the bound sub-range (and any stale
    /// multi-range cache entry) is cleared so freshly seeded buffers survive
    /// `check_cache_generation` and hit `way0_hit` in O(1).
    #[inline]
    fn invalidate_except(&mut self, keep_cache_gen: u64) {
        if self.cache_gen != keep_cache_gen {
            self.invalidate();
            return;
        }
        if self
            .last_multi
            .as_ref()
            .is_some_and(|m| m.cache_gen != keep_cache_gen)
        {
            self.last_multi = None;
        }
        self.invalidate_range();
    }

    #[inline]
    fn clear_bufs(&mut self) {
        self.bufs = [const { None }; WAYS];
        self.buf_ranges = [NO_BUF_RANGE; WAYS];
        self.buf_clean_seq = i32::MIN;
        self.verified_page_seq = i32::MIN;
        self.verified_page_start_off = 0;
        self.verified_page_end_off = 0;
        self.verified_cpu_gen = 0;
        self.whole_clean_tried_seq = i32::MIN;
        self.cached_buf_uid = 0;
        self.synced_ubo_fdg = 0;
        self.last_touched_frame = TOUCHED_FRAME_NONE;
    }

    #[inline]
    const fn verified_span_is_volatile(&self) -> bool {
        (self.last_touched_frame & VERIFIED_SPAN_VOLATILE_BIT) != 0
    }

    #[inline]
    fn set_verified_span_volatile(&mut self, is_volatile: bool) {
        if is_volatile {
            self.last_touched_frame |= VERIFIED_SPAN_VOLATILE_BIT;
        } else {
            self.last_touched_frame &= !VERIFIED_SPAN_VOLATILE_BIT;
        }
    }

    /// Clear cached sub-range while keeping the underlying [`Arc<Buffer>`]s
    /// (and any cached multi-range view) warm so subsequent bindings at
    /// different offsets inside the same ring buffer resolve in O(1) without
    /// touching `BufferCache`.
    #[inline]
    const fn invalidate_range(&mut self) {
        self.last_addr = u64::MAX;
        self.last_size = 0;
        self.last_sync_size = 0;
        self.sync_seq = i32::MIN;
        self.synced_ubo_fdg = 0;
    }

    /// Promotes an already-resident live `bufs[0]` to `cache_gen` in O(1)
    /// (zero `Arc::clone`/`Arc::drop`, zero `BufferCache` lookup) after the
    /// caller verified `!buf.is_disposed()`, dropping all other ways and
    /// clearing cached handle/range stamps so any in-place
    /// [`Buffer::change_backing`] handle update is observed cleanly.
    #[inline]
    fn refresh_live_way0(&mut self, cache_gen: u64) {
        for i in 1..WAYS {
            self.bufs[i] = None;
            self.buf_ranges[i] = NO_BUF_RANGE;
        }
        self.cache_gen = cache_gen;
        self.last_multi = None;
        self.buf_clean_seq = i32::MIN;
        self.verified_page_seq = i32::MIN;
        self.verified_page_start_off = 0;
        self.verified_page_end_off = 0;
        self.verified_cpu_gen = 0;
        self.whole_clean_tried_seq = i32::MIN;
        self.last_touched_frame = TOUCHED_FRAME_NONE;
        self.invalidate_range();
    }

    /// If `bufs[0]` is alive (`!buf.is_disposed()`) and covers `[pa, pa + size)`,
    /// refreshes this slot to `cache_gen` in-place (touching `cur_frame`) and
    /// returns `true`, avoiding `BufferCache` lookup and `Arc` refcount churn
    /// across unrelated `removal_generation` bumps.
    #[inline]
    fn try_reuse_live_way0(&mut self, pa: u64, size: u64, cache_gen: u64, cur_frame: u64) -> bool {
        let alive = self.bufs[0]
            .as_deref()
            .is_some_and(|b| !b.is_disposed() && b.fully_contains(pa, size));
        if !alive {
            return false;
        }
        if let Some(ref buf) = self.bufs[0] {
            buf.touch_used_frame(cur_frame);
        }
        if self.cache_gen != cache_gen {
            self.refresh_live_way0(cache_gen);
        }
        true
    }

    /// Whether this slot's MRU cached buffer for `cache_gen` already covers
    /// the single physical range `[pa, pa + size)`.
    #[inline]
    fn covers_single_range(&self, cache_gen: u64, pa: u64, size: u64) -> bool {
        if self.cache_gen != cache_gen || self.bufs[0].is_none() {
            return false;
        }
        let (buf_start, buf_end) = self.buf_ranges[0];
        buf_start <= pa && pa.saturating_add(size) <= buf_end
    }

    /// Insert `buf` at MRU (`bufs[0]`), preserving existing ways for `cache_gen`.
    #[inline]
    fn insert_buf(&mut self, buf: Arc<Buffer>, cache_gen: u64) {
        if self.cache_gen == cache_gen {
            self.bufs.rotate_right(1);
            self.buf_ranges.rotate_right(1);
        } else {
            self.clear_bufs();
        }
        self.buf_ranges[0] = (buf.address(), buf.end_address());
        self.cached_buf_uid = buf.uid();
        self.bufs[0] = Some(buf);
        self.buf_clean_seq = i32::MIN;
        self.verified_page_seq = i32::MIN;
        self.verified_page_start_off = 0;
        self.verified_page_end_off = 0;
        self.verified_cpu_gen = 0;
        self.whole_clean_tried_seq = i32::MIN;
        self.synced_ubo_fdg = 0;
        self.last_touched_frame = TOUCHED_FRAME_NONE;
    }

    /// Whether `[addr, addr + sync_sz)` lies within the verified 4 KiB page
    /// span recorded in `bufs[0]`.
    #[inline]
    fn verified_page_covers(&self, addr: u64, sync_sz: u64) -> bool {
        if sync_sz == 0 {
            return true;
        }
        let s0 = self.buf_ranges[0].0;
        let start = s0.saturating_add(u64::from(self.verified_page_start_off));
        let end = s0.saturating_add(u64::from(self.verified_page_end_off));
        addr >= start && addr.saturating_add(sync_sz) <= end
    }

    /// Records that all 4 KiB pages overlapping `[addr, addr + sync_sz)` inside
    /// `bufs[0]` were synchronized with zero remaining inline dirties at
    /// `(cur_seq, cur_cpu_gen)`, coalescing overlapping or adjacent spans.
    ///
    /// `is_volatile_span` is `true` only when every covered 4 KiB page is
    /// confirmed volatile-only (zero clean non-volatile pages) and verified at
    /// `cur_cpu_gen`, allowing O(1) `page_verified` hits across GPU-internal
    /// `cur_seq` advances.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn record_verified_pages(
        &mut self,
        addr: u64,
        sync_sz: u64,
        cur_seq: i32,
        cur_cpu_gen: u32,
        inline_clean: bool,
        fdg_same_prev: bool,
        gfdg_same_prev: bool,
        is_granular: bool,
        is_volatile_span: bool,
    ) {
        if cur_seq == i32::MIN || !inline_clean {
            if !inline_clean || !gfdg_same_prev {
                self.verified_page_seq = i32::MIN;
                self.verified_cpu_gen = 0;
                self.set_verified_span_volatile(false);
            }
            return;
        }
        if sync_sz == 0 {
            if !gfdg_same_prev {
                self.verified_page_seq = i32::MIN;
                self.verified_cpu_gen = 0;
                self.set_verified_span_volatile(false);
            }
            return;
        }
        let (s0, e0) = self.buf_ranges[0];
        let Some(end) = addr.checked_add(sync_sz) else {
            self.verified_page_seq = i32::MIN;
            self.verified_cpu_gen = 0;
            self.set_verified_span_volatile(false);
            return;
        };
        if addr < s0 || end > e0 {
            self.verified_page_seq = i32::MIN;
            self.verified_cpu_gen = 0;
            self.set_verified_span_volatile(false);
            return;
        }
        let (page_start, page_end) = if is_granular {
            let rel_start = (addr - s0) & !CONTIGUOUS_PAGE_MASK;
            let rel_end = (end - s0).saturating_add(CONTIGUOUS_PAGE_MASK) & !CONTIGUOUS_PAGE_MASK;
            (s0 + rel_start, s0.saturating_add(rel_end).min(e0))
        } else {
            (s0, e0)
        };
        let (Ok(start_off), Ok(end_off)) =
            (u32::try_from(page_start - s0), u32::try_from(page_end - s0))
        else {
            self.verified_page_seq = i32::MIN;
            self.verified_cpu_gen = 0;
            self.set_verified_span_volatile(false);
            return;
        };
        let can_coalesce = fdg_same_prev
            && gfdg_same_prev
            && start_off <= self.verified_page_end_off
            && end_off >= self.verified_page_start_off;
        let span_vol = is_volatile_span && cur_cpu_gen != 0;
        if self.verified_page_seq == cur_seq && self.verified_cpu_gen == cur_cpu_gen && can_coalesce
        {
            self.verified_page_start_off = self.verified_page_start_off.min(start_off);
            self.verified_page_end_off = self.verified_page_end_off.max(end_off);
            if !span_vol {
                self.set_verified_span_volatile(false);
            }
        } else if cur_cpu_gen != 0
            && self.verified_cpu_gen == cur_cpu_gen
            && self.verified_page_end_off > self.verified_page_start_off
            && can_coalesce
            && self.verified_span_is_volatile()
            && span_vol
        {
            // Both existing and new spans are volatile-only at `cur_cpu_gen`:
            // coalesce across GPU-internal sequence advances while keeping
            // `verified_span_is_volatile` set.
            self.verified_page_start_off = self.verified_page_start_off.min(start_off);
            self.verified_page_end_off = self.verified_page_end_off.max(end_off);
        } else {
            self.verified_page_seq = cur_seq;
            self.verified_cpu_gen = cur_cpu_gen;
            self.verified_page_start_off = start_off;
            self.verified_page_end_off = end_off;
            self.set_verified_span_volatile(span_vol);
        }
    }

    /// Pre-warms this slot's MRU buffer cache with `buf` for `cache_gen` if no
    /// cached way already covers `[pa, pa + size)` at `cache_gen`.
    #[inline]
    fn seed_buf(&mut self, buf: &Arc<Buffer>, pa: u64, size: u64, cache_gen: u64, bound_kind: u8) {
        if self.cache_gen == cache_gen {
            if self.bufs[0].as_ref().is_some_and(|b| Arc::ptr_eq(b, buf)) {
                buf.mark_bound_kind(bound_kind);
                return;
            }
            if self.promote_matching(pa, size) {
                if let Some(ref b) = self.bufs[0] {
                    b.mark_bound_kind(bound_kind);
                }
                return;
            }
        }
        self.seed_buf_after_miss(buf, pa, size, cache_gen, bound_kind);
    }

    /// Pre-warms this slot's MRU buffer cache with `buf` for `cache_gen` after
    /// the caller has already checked that no cached way at `cache_gen` covers
    /// `[pa, pa + size)`, skipping the duplicate `promote_matching` scan.
    #[inline]
    fn seed_buf_after_miss(
        &mut self,
        buf: &Arc<Buffer>,
        pa: u64,
        size: u64,
        cache_gen: u64,
        bound_kind: u8,
    ) {
        let end = pa.saturating_add(size);
        if buf.address() > pa || end > buf.end_address() {
            return;
        }
        buf.mark_bound_kind(bound_kind);
        if self.cache_gen != cache_gen {
            self.last_multi = None;
            if self.bufs[0].as_ref().is_some_and(|b| Arc::ptr_eq(b, buf)) {
                self.bufs[1..].fill(None);
                self.buf_ranges[1..].fill(NO_BUF_RANGE);
                self.buf_clean_seq = i32::MIN;
                self.verified_page_seq = i32::MIN;
                self.verified_page_start_off = 0;
                self.verified_page_end_off = 0;
                self.verified_cpu_gen = 0;
                self.whole_clean_tried_seq = i32::MIN;
                self.last_touched_frame = TOUCHED_FRAME_NONE;
                self.cache_gen = cache_gen;
                self.invalidate_range();
                return;
            }
        }
        self.insert_buf(Arc::clone(buf), cache_gen);
        self.cache_gen = cache_gen;
        self.invalidate_range();
    }

    /// Keep the resolved buffer from being evicted as idle during `frame`.
    #[inline]
    fn touch_used_frame(&mut self, frame: u64) {
        let frame_tag = (frame & u64::from(TOUCHED_FRAME_MASK)) as u32;
        if (self.last_touched_frame & !VERIFIED_SPAN_VOLATILE_BIT) != frame_tag {
            if let Some(ref buf) = self.bufs[0] {
                self.last_touched_frame =
                    (self.last_touched_frame & VERIFIED_SPAN_VOLATILE_BIT) | frame_tag;
                buf.touch_used_frame(frame);
            }
        }
    }

    /// Resolve a contiguous range for a GPU write.
    ///
    /// Only the buffer lookup is cached: the write itself is reported on every
    /// call, just like [`BufferCache::get_buffer_range`] does.
    #[allow(clippy::too_many_arguments)]
    fn resolve_write(
        &mut self,
        addr: u64,
        sz: u64,
        buffer_cache: &BufferCache,
        phys_buf_cache: &mut PhysBufCache,
        stage: BufferStage,
        aligned: bool,
        bound_kind: u8,
        cache_gen: u64,
        cur_seq: i32,
    ) -> Option<BufferRange> {
        let same_backing = self.covers_single_range(cache_gen, addr, sz);
        let prev_fdg = self.force_dirty_gen;
        let prev_gfdg = self.granular_fdg;
        let stale_gen = self.cache_gen != cache_gen;
        if stale_gen {
            self.invalidate();
        }
        if !self.promote_matching(addr, sz) {
            let known = if stale_gen {
                None
            } else {
                phys_buf_cache.find(addr, sz).cloned()
            };
            let buf = if let Some(buf) = known {
                buf
            } else {
                let found = buffer_cache
                    .find_buffer_arc(addr, sz)
                    .filter(|b| b.fully_contains(addr, sz))?;
                phys_buf_cache.insert(addr, &found);
                found
            };
            self.insert_buf(buf, cache_gen);
        }
        self.cache_gen = cache_gen;
        // Reads of this slot have to look at the buffer state again.
        self.invalidate_range();
        self.verified_page_seq = i32::MIN;
        self.verified_cpu_gen = 0;
        self.set_verified_span_volatile(false);
        self.last_multi = None;

        let buf = self.bufs[0].as_ref()?;
        buf.mark_bound_kind(bound_kind);
        let no_vdeps = !buf.has_pending_virtual_writes_fast();
        let fast_whole_clean = no_vdeps && buf.is_whole_buffer_clean_fast();
        let clean = fast_whole_clean
            || (no_vdeps && buf.is_synced_for_seq_after_clean_check(addr, sz, cur_seq));
        if !clean {
            buf.copy_from_dependant_virtual_buffers();
            buf.synchronize_memory_exact(addr, sz);
        }
        buf.signal_modified(addr, sz, stage);
        let new_fdg = buf.force_dirty_gen();
        let new_gfdg = buf.granular_fdg();
        let tried_arm = no_vdeps
            && !fast_whole_clean
            && cur_seq != i32::MIN
            && (self.whole_clean_tried_seq != cur_seq
                || (!clean && buf.size() <= MAX_WHOLE_BUF_CLEAN_SCAN_BYTES));
        let armed_whole_clean = if tried_arm {
            buf.try_mark_whole_clean_for_seq(cur_seq, MAX_WHOLE_BUF_CLEAN_SCAN_BYTES)
        } else {
            false
        };
        let range = if aligned {
            buf.get_range_aligned(addr, sz, true)
        } else {
            buf.get_range_untouched(addr, sz, true)
        };
        if !same_backing || new_fdg != prev_fdg || new_gfdg != prev_gfdg {
            self.buf_clean_seq = i32::MIN;
        }
        if armed_whole_clean {
            self.buf_clean_seq = cur_seq;
        }
        if tried_arm {
            self.whole_clean_tried_seq = cur_seq;
        }
        self.force_dirty_gen = new_fdg;
        self.granular_fdg = new_gfdg;
        Some(range)
    }

    /// Index of the cached buffer that covers `[addr, addr + sz)`.
    #[inline]
    fn matching_way(&self, addr: u64, sz: u64) -> Option<usize> {
        let end = addr + sz;
        self.buf_ranges
            .iter()
            .position(|&(buf_start, buf_end)| addr >= buf_start && end <= buf_end)
    }

    /// What reading `range` through this slot is about to look for guest writes in, and
    /// likely finds some, as buffer, address and size.
    ///
    /// `None` as well if that takes more than synchronizing a single known buffer.
    /// `aligned` and `sync_limit` as in [`Self::resolve_with_multi_and_recent`], which still
    /// has to follow: this neither changes the slot nor `phys_buf_cache`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn pending_sync<'a>(
        &'a self,
        range: &MultiRange,
        phys_buf_cache: Option<&'a PhysBufCache>,
        aligned: bool,
        bound_kind: u8,
        cache_gen: u64,
        cur_seq: i32,
        cur_cpu_gen: u32,
        sync_limit: u64,
    ) -> Option<(&'a Buffer, u64, u64)> {
        if range.count() != 1 && !Self::can_collapse_sub0(range, false, aligned, sync_limit) {
            return None;
        }
        let sub = range.get_sub_range(0);
        let addr = sub.address();
        let sz = sub.size();
        if addr == PTE_UNMAPPED {
            return None;
        }
        let sync_sz = sz.min(sync_limit);
        let way = if self.cache_gen == cache_gen {
            self.matching_way(addr, sz)
        } else {
            None
        };
        let buf = if let Some(way) = way {
            let buf = self.bufs[way].as_deref()?;
            if way == 0 && self.granular_fdg == buf.granular_fdg() {
                let cpu_gen_ok = cur_cpu_gen == 0
                    || self.verified_cpu_gen == 0
                    || self.verified_cpu_gen == cur_cpu_gen;
                // The same as what makes resolving the slot skip the page tracking.
                let sync_covered = self.last_addr == addr
                    && self.last_size == sz
                    && self.sync_seq == cur_seq
                    && self.last_sync_size >= sync_sz
                    && cpu_gen_ok;
                let whole_buf_clean = cur_seq != i32::MIN && self.buf_clean_seq == cur_seq;
                let volatile_span_ok = bound_kind == BOUND_KIND_UBO
                    && cur_cpu_gen != 0
                    && self.verified_cpu_gen == cur_cpu_gen
                    && self.verified_span_is_volatile();
                let page_verified = cur_seq != i32::MIN
                    && (self.verified_page_seq == cur_seq || volatile_span_ok)
                    && cpu_gen_ok
                    && self.verified_page_covers(addr, sync_sz);
                if sync_covered || whole_buf_clean || page_verified {
                    return None;
                }
            }
            buf
        } else {
            phys_buf_cache?.peek(addr, sz)?
        };
        // Virtual buffer writes have to be copied back first.
        if buf.has_pending_virtual_writes_fast() {
            return None;
        }
        if bound_kind == BOUND_KIND_UBO
            && cur_cpu_gen != 0
            && sync_sz != 0
            && !buf.has_inline_dirty_overlapping(addr, sync_sz)
            && buf.is_range_volatile_verified_for_cpu_gen(addr, sync_sz, cur_cpu_gen)
        {
            return None;
        }
        let is_pending = buf.has_tracked_writes_for_seq(addr, sync_sz, cur_seq);
        is_pending.then_some((buf, addr, sync_sz))
    }

    /// Promote any matching cached buffer in `bufs[1..]` into `bufs[0]`,
    /// returning `true` if `bufs[0]` now covers `[addr, addr + sz)`.
    #[inline]
    fn promote_matching(&mut self, addr: u64, sz: u64) -> bool {
        let Some(way) = self.matching_way(addr, sz) else {
            return false;
        };
        if way != 0 {
            self.bufs[..=way].rotate_right(1);
            self.buf_ranges[..=way].rotate_right(1);
            self.cached_buf_uid = self.bufs[0].as_ref().map_or(0, |b| b.uid());
            self.invalidate_range();
            self.buf_clean_seq = i32::MIN;
            self.verified_page_seq = i32::MIN;
            self.verified_page_start_off = 0;
            self.verified_page_end_off = 0;
            self.verified_cpu_gen = 0;
            self.whole_clean_tried_seq = i32::MIN;
            self.last_touched_frame = TOUCHED_FRAME_NONE;
        }
        true
    }

    /// Fast single-pass resolution for clean read-only single-range (or
    /// sub-range-0-collapsible) bindings. Returns `Some(range)` when the slot
    /// resolves without needing `SyncBatch`, `resolve_write`, `resolve_multi`,
    /// or a `BufferCache` lookup; returns `None` to defer the slot to
    /// `SyncBatch` + full resolution.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn try_resolve_clean(
        &mut self,
        range: &MultiRange,
        phys_buf_cache: &mut PhysBufCache,
        is_write: bool,
        aligned: bool,
        bound_kind: u8,
        cache_gen: u64,
        cur_seq: i32,
        cur_cpu_gen: u32,
        sync_limit: u64,
    ) -> Option<BufferRange> {
        self.try_resolve_clean_with_flags(
            range,
            phys_buf_cache,
            is_write,
            aligned,
            bound_kind,
            cache_gen,
            cur_seq,
            cur_cpu_gen,
            sync_limit,
        )
        .ok()
        .map(|(r, _)| r)
    }

    /// Diagnostic deferral reason codes returned in `Err(why)` by
    /// [`Self::try_resolve_clean_with_flags`].
    const P2_WHY_WRITE: u8 = 0;
    const P2_WHY_MULTI: u8 = 1;
    const P2_WHY_SLOT_MISS: u8 = 2;
    const P2_WHY_VDEPS: u8 = 3;
    const P2_WHY_DIRTY_RANGE: u8 = 4;
    const P2_WHY_NON_GRAN: u8 = 5;

    /// Same as [`Self::try_resolve_clean`], returning `Ok((range, flags))`
    /// (bit 0 = matched via `Buffer::synced_fdg`, bit 1 = flushed an inline
    /// dirty span directly on Pass 1 via `sync_inline_dirty_with_fdg`, bit 2 =
    /// synchronized a volatile-only page directly on Pass 1 via
    /// `synchronize_memory_exact`) or `Err(reason)` explaining why the slot
    /// deferred to Pass 2.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn try_resolve_clean_with_flags(
        &mut self,
        range: &MultiRange,
        phys_buf_cache: &mut PhysBufCache,
        is_write: bool,
        aligned: bool,
        bound_kind: u8,
        cache_gen: u64,
        cur_seq: i32,
        cur_cpu_gen: u32,
        sync_limit: u64,
    ) -> Result<(BufferRange, u8), u8> {
        if is_write {
            return Err(Self::P2_WHY_WRITE);
        }
        if range.count() != 1 && !Self::can_collapse_sub0(range, false, aligned, sync_limit) {
            return Err(Self::P2_WHY_MULTI);
        }
        let sub = range.get_sub_range(0);
        let addr = sub.address();
        if addr == PTE_UNMAPPED {
            return Ok((BufferRange::EMPTY, 0));
        }
        let sz = sub.size();
        let sync_sz = sz.min(sync_limit);
        let way0_hit = self.cache_gen == cache_gen && {
            let (s0, e0) = self.buf_ranges[0];
            addr >= s0 && addr + sz <= e0
        };
        if way0_hit || (self.cache_gen == cache_gen && self.promote_matching(addr, sz)) {
            if let Some(ref buf) = self.bufs[0] {
                let fdg = buf.force_dirty_gen();
                let gfdg = buf.granular_fdg();
                let no_vdeps = !buf.has_pending_virtual_writes_fast();
                let gfdg_same = self.granular_fdg == gfdg;
                let cpu_gen_ok = cur_cpu_gen == 0
                    || self.verified_cpu_gen == 0
                    || self.verified_cpu_gen == cur_cpu_gen;
                let same_range = self.last_addr == addr
                    && self.last_size == sz
                    && self.sync_seq == cur_seq
                    && no_vdeps
                    && cpu_gen_ok;
                let sync_covered = same_range && self.last_sync_size >= sync_sz;
                let exact_fdg = self.force_dirty_gen == fdg && gfdg_same;
                let sfdg_matches = !exact_fdg && buf.synced_fdg() == fdg;
                let synced_fdg_same_gfdg = sfdg_matches && gfdg_same;
                let sync_fdg_ok = exact_fdg
                    || synced_fdg_same_gfdg
                    || (sfdg_matches
                        && sync_covered
                        && (sync_sz == 0
                            || buf.is_range_granular_clean_fast(addr, sync_sz)
                            || !buf.has_tracked_writes_for_seq(addr, sync_sz, cur_seq)));
                if sync_covered && sync_fdg_ok {
                    if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                        CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                    }
                    if !exact_fdg {
                        if !gfdg_same {
                            if self.buf_clean_seq == cur_seq {
                                self.buf_clean_seq = i32::MIN;
                            }
                            self.verified_page_seq = i32::MIN;
                            self.verified_cpu_gen = 0;
                            self.set_verified_span_volatile(false);
                        }
                        self.force_dirty_gen = fdg;
                        self.granular_fdg = gfdg;
                    }
                    return Ok((self.range, u8::from(!exact_fdg)));
                }
                let whole_buf_clean =
                    cur_seq != i32::MIN && self.buf_clean_seq == cur_seq && no_vdeps;
                let whole_fdg_ok = exact_fdg || synced_fdg_same_gfdg;
                let volatile_span_ok = bound_kind == BOUND_KIND_UBO
                    && cur_cpu_gen != 0
                    && self.verified_cpu_gen == cur_cpu_gen
                    && self.verified_span_is_volatile();
                let page_verified = cur_seq != i32::MIN
                    && (self.verified_page_seq == cur_seq || volatile_span_ok)
                    && no_vdeps
                    && cpu_gen_ok
                    && whole_fdg_ok
                    && self.verified_page_covers(addr, sync_sz);
                if (whole_buf_clean && whole_fdg_ok) || page_verified {
                    if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                        CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                    }
                    if self.last_addr != addr || self.last_size != sz {
                        self.range = if aligned {
                            buf.get_range_aligned(addr, sz, false)
                        } else {
                            buf.get_range_untouched(addr, sz, false)
                        };
                        self.last_addr = addr;
                        self.last_size = sz;
                    }
                    self.last_sync_size = if same_range {
                        self.last_sync_size.max(sync_sz)
                    } else {
                        sync_sz
                    };
                    self.sync_seq = cur_seq;
                    self.force_dirty_gen = fdg;
                    self.granular_fdg = gfdg;
                    return Ok((self.range, u8::from(synced_fdg_same_gfdg)));
                }
                if !no_vdeps {
                    return Err(Self::P2_WHY_VDEPS);
                }
                // Volatile-only UBO pages (granular or non-granular) already
                // verified on `Buffer` for `cur_cpu_gen` cannot contain new CPU
                // writes across GPU-internal sequence advances (`Compute`/
                // `EngineSwitch`/`WaitForIdle`/`CacheInvalidate`). When an
                // inline dirty span overlaps, flush ONLY that inline span via
                // `sync_inline_dirty_with_fdg` (zero `vh.lock()`, zero 4 KiB
                // re-upload). Non-volatile tracked-dirty pages always fail
                // `is_range_volatile_verified_ignoring_inline`.
                let is_granular = buf.is_granular();
                let (volatile_cpu_gen_verified, vol_span_all_volatile) =
                    if bound_kind == BOUND_KIND_UBO && cur_cpu_gen != 0 && sync_sz != 0 {
                        buf.volatile_verified_ignoring_inline_span(addr, sync_sz, cur_cpu_gen)
                    } else {
                        (false, false)
                    };
                if volatile_cpu_gen_verified {
                    let (did_inline_upload, inline_clean) =
                        if buf.has_inline_dirty_overlapping(addr, sync_sz) {
                            buf.sync_inline_dirty_with_fdg(addr, sync_sz, fdg)
                        } else {
                            (false, !buf.has_dirty())
                        };
                    if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                        if did_inline_upload {
                            CBUF_PROF_UBO_SYNC_HIT.fetch_add(1, Ordering::Relaxed);
                        } else {
                            CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    if self.last_addr != addr || self.last_size != sz {
                        self.range = if aligned {
                            buf.get_range_aligned(addr, sz, false)
                        } else {
                            buf.get_range_untouched(addr, sz, false)
                        };
                        self.last_addr = addr;
                        self.last_size = sz;
                    }
                    self.last_sync_size = if same_range {
                        self.last_sync_size.max(sync_sz)
                    } else {
                        sync_sz
                    };
                    let fdg_same_prev = self.force_dirty_gen == fdg;
                    self.sync_seq = cur_seq;
                    self.force_dirty_gen = fdg;
                    self.granular_fdg = gfdg;
                    if self.buf_clean_seq == cur_seq {
                        self.buf_clean_seq = i32::MIN;
                    }
                    if !did_inline_upload || inline_clean {
                        self.record_verified_pages(
                            addr,
                            sync_sz,
                            cur_seq,
                            cur_cpu_gen,
                            inline_clean,
                            fdg_same_prev,
                            gfdg_same,
                            is_granular,
                            vol_span_all_volatile,
                        );
                    } else {
                        self.verified_page_seq = i32::MIN;
                        self.verified_page_start_off = 0;
                        self.verified_page_end_off = 0;
                        self.verified_cpu_gen = cur_cpu_gen;
                        self.set_verified_span_volatile(false);
                    }
                    return Ok((
                        self.range,
                        if did_inline_upload {
                            2
                        } else {
                            u8::from(synced_fdg_same_gfdg)
                        },
                    ));
                }
                // Check cheap whole-buffer and 1-word granular clean flags
                // first (`is_range_granular_clean_fast` touches only 1 word of
                // `dirty_bitmap`, vs 3+ cache lines in `has_tracked_writes_for_seq`).
                // For non-granular buffers, avoid repeating `dirty_or_volatile()`
                // after `is_non_granular_clean_fast()` already checked it.
                // When every dirty page in the sub-range is already volatile,
                // synchronizing requires zero `mprotect` syscalls and runs
                // directly on Pass 1.
                let granular_clean = is_granular && buf.is_granular_bitmap_clean_fast();
                let non_gran_clean = !is_granular && buf.is_non_granular_clean_fast();
                let tracking_clean = granular_clean
                    || non_gran_clean
                    || ((sync_covered || whole_buf_clean) && gfdg_same)
                    || sync_sz == 0
                    || if is_granular {
                        buf.is_range_granular_clean_fast(addr, sync_sz)
                            || !buf.has_tracked_writes_for_seq(addr, sync_sz, cur_seq)
                    } else {
                        buf.is_non_granular_synced_for_seq(cur_seq)
                    };
                let volatile_only_sync = !tracking_clean
                    && sync_sz != 0
                    && if is_granular {
                        sync_sz <= 65536 && buf.is_range_volatile_only_fast(addr, sync_sz)
                    } else {
                        buf.is_non_granular_volatile_only()
                    };
                if !tracking_clean && !volatile_only_sync {
                    return Err(if is_granular {
                        Self::P2_WHY_DIRTY_RANGE
                    } else {
                        Self::P2_WHY_NON_GRAN
                    });
                }
                let (did_upload, inline_clean, vol_stamped, span_all_volatile) = if tracking_clean {
                    if sync_sz != 0 {
                        let (u, c) = buf.sync_inline_dirty_with_fdg(addr, sync_sz, fdg);
                        (u, c, false, false)
                    } else {
                        (false, !buf.has_dirty(), false, false)
                    }
                } else if bound_kind == BOUND_KIND_UBO && cur_cpu_gen != 0 {
                    let (u, all_vol) =
                        buf.synchronize_volatile_ubo_exact(addr, sync_sz, cur_cpu_gen);
                    (u, !buf.has_dirty(), true, all_vol)
                } else {
                    buf.synchronize_memory_exact(addr, sync_sz);
                    (true, !buf.has_dirty(), false, false)
                };
                if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                    if did_upload {
                        CBUF_PROF_UBO_SYNC_HIT.fetch_add(1, Ordering::Relaxed);
                    } else {
                        CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if self.last_addr != addr || self.last_size != sz {
                    self.range = if aligned {
                        buf.get_range_aligned(addr, sz, false)
                    } else {
                        buf.get_range_untouched(addr, sz, false)
                    };
                    self.last_addr = addr;
                    self.last_size = sz;
                }
                self.last_sync_size = if same_range {
                    self.last_sync_size.max(sync_sz)
                } else {
                    sync_sz
                };
                let fdg_same_prev = self.force_dirty_gen == fdg;
                self.sync_seq = cur_seq;
                self.force_dirty_gen = fdg;
                self.granular_fdg = gfdg;
                if cur_seq != i32::MIN {
                    if tracking_clean
                        && inline_clean
                        && (granular_clean || non_gran_clean || (whole_buf_clean && gfdg_same))
                    {
                        self.buf_clean_seq = cur_seq;
                    } else if self.buf_clean_seq == cur_seq {
                        self.buf_clean_seq = i32::MIN;
                    }
                }
                if bound_kind == BOUND_KIND_UBO {
                    if !tracking_clean
                        && !vol_stamped
                        && cur_cpu_gen != 0
                        && sync_sz != 0
                        && buf.force_dirty_gen() == fdg
                        && buf.granular_fdg() == gfdg
                        && !buf.has_inline_dirty_overlapping(addr, sync_sz)
                    {
                        buf.mark_range_volatile_verified_for_cpu_gen(addr, sync_sz, cur_cpu_gen);
                    }
                    self.record_verified_pages(
                        addr,
                        sync_sz,
                        cur_seq,
                        cur_cpu_gen,
                        inline_clean,
                        fdg_same_prev,
                        gfdg_same,
                        is_granular,
                        span_all_volatile,
                    );
                } else if bound_kind == BOUND_KIND_VB && tracking_clean {
                    self.record_verified_pages(
                        addr,
                        sync_sz,
                        cur_seq,
                        0,
                        inline_clean,
                        fdg_same_prev,
                        gfdg_same,
                        is_granular,
                        false,
                    );
                }
                return Ok((
                    self.range,
                    if did_upload {
                        if tracking_clean { 2 } else { 4 }
                    } else {
                        u8::from(sfdg_matches)
                    },
                ));
            }
        }
        if let Some(buf) = phys_buf_cache.find(addr, sz) {
            let fdg = buf.force_dirty_gen();
            let gfdg = buf.granular_fdg();
            if buf.has_pending_virtual_writes_fast() {
                return Err(Self::P2_WHY_VDEPS);
            }
            let is_granular = buf.is_granular();
            let (volatile_cpu_gen_verified, vol_span_all_volatile) =
                if bound_kind == BOUND_KIND_UBO && cur_cpu_gen != 0 && sync_sz != 0 {
                    buf.volatile_verified_ignoring_inline_span(addr, sync_sz, cur_cpu_gen)
                } else {
                    (false, false)
                };
            if volatile_cpu_gen_verified {
                buf.mark_bound_kind(bound_kind);
                let (did_inline_upload, inline_clean) =
                    if buf.has_inline_dirty_overlapping(addr, sync_sz) {
                        buf.sync_inline_dirty_with_fdg(addr, sync_sz, fdg)
                    } else {
                        (false, !buf.has_dirty())
                    };
                if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                    if did_inline_upload {
                        CBUF_PROF_UBO_SYNC_HIT.fetch_add(1, Ordering::Relaxed);
                    } else {
                        CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let resolved = if aligned {
                    buf.get_range_aligned(addr, sz, false)
                } else {
                    buf.get_range_untouched(addr, sz, false)
                };
                self.force_dirty_gen = fdg;
                self.granular_fdg = gfdg;
                self.insert_buf(Arc::clone(buf), cache_gen);
                if !did_inline_upload || inline_clean {
                    self.record_verified_pages(
                        addr,
                        sync_sz,
                        cur_seq,
                        cur_cpu_gen,
                        inline_clean,
                        false,
                        false,
                        is_granular,
                        vol_span_all_volatile,
                    );
                } else {
                    self.verified_cpu_gen = cur_cpu_gen;
                }
                self.whole_clean_tried_seq = cur_seq;
                self.range = resolved;
                self.last_addr = addr;
                self.last_size = sz;
                self.last_sync_size = sync_sz;
                self.cache_gen = cache_gen;
                self.sync_seq = cur_seq;
                return Ok((resolved, if did_inline_upload { 2 } else { 0 }));
            }
            let granular_clean = is_granular && buf.is_granular_bitmap_clean_fast();
            let non_gran_clean = !is_granular && buf.is_non_granular_clean_fast();
            let tracking_clean = granular_clean
                || non_gran_clean
                || sync_sz == 0
                || if is_granular {
                    buf.is_range_granular_clean_fast(addr, sync_sz)
                        || !buf.has_tracked_writes_for_seq(addr, sync_sz, cur_seq)
                } else {
                    buf.is_non_granular_synced_for_seq(cur_seq)
                };
            let volatile_only_sync = !tracking_clean
                && sync_sz != 0
                && if is_granular {
                    sync_sz <= 65536 && buf.is_range_volatile_only_fast(addr, sync_sz)
                } else {
                    buf.is_non_granular_volatile_only()
                };
            if !tracking_clean && !volatile_only_sync {
                // Keep `buf` resident in `self.bufs[0]` so Pass-2 `SyncBatch`
                // and `try_finish_batched_resident` find it even if >4 slots
                // rotate through the 4-entry `phys_buf_cache` during Pass 1.
                self.seed_buf_after_miss(buf, addr, sz, cache_gen, bound_kind);
                return Err(if is_granular {
                    Self::P2_WHY_DIRTY_RANGE
                } else {
                    Self::P2_WHY_NON_GRAN
                });
            }
            buf.mark_bound_kind(bound_kind);
            let (did_upload, inline_clean, vol_stamped, span_all_volatile) = if tracking_clean {
                if sync_sz != 0 {
                    let (u, c) = buf.sync_inline_dirty_with_fdg(addr, sync_sz, fdg);
                    (u, c, false, false)
                } else {
                    (false, !buf.has_dirty(), false, false)
                }
            } else if bound_kind == BOUND_KIND_UBO && cur_cpu_gen != 0 {
                let (u, all_vol) = buf.synchronize_volatile_ubo_exact(addr, sync_sz, cur_cpu_gen);
                (u, !buf.has_dirty(), true, all_vol)
            } else {
                buf.synchronize_memory_exact(addr, sync_sz);
                (true, !buf.has_dirty(), false, false)
            };
            if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                if did_upload {
                    CBUF_PROF_UBO_SYNC_HIT.fetch_add(1, Ordering::Relaxed);
                } else {
                    CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                }
            }
            let resolved = if aligned {
                buf.get_range_aligned(addr, sz, false)
            } else {
                buf.get_range_untouched(addr, sz, false)
            };
            let buf_clean = tracking_clean
                && cur_seq != i32::MIN
                && inline_clean
                && (granular_clean
                    || non_gran_clean
                    || (buf.size() <= MAX_WHOLE_BUF_CLEAN_SCAN_BYTES
                        && buf.try_mark_whole_clean_for_seq(
                            cur_seq,
                            MAX_WHOLE_BUF_CLEAN_SCAN_BYTES,
                        )));
            if bound_kind == BOUND_KIND_UBO
                && !tracking_clean
                && !vol_stamped
                && cur_cpu_gen != 0
                && sync_sz != 0
                && buf.force_dirty_gen() == fdg
                && buf.granular_fdg() == gfdg
                && !buf.has_inline_dirty_overlapping(addr, sync_sz)
            {
                buf.mark_range_volatile_verified_for_cpu_gen(addr, sync_sz, cur_cpu_gen);
            }
            self.force_dirty_gen = fdg;
            self.granular_fdg = gfdg;
            self.insert_buf(Arc::clone(buf), cache_gen);
            if buf_clean {
                self.buf_clean_seq = cur_seq;
            }
            if bound_kind == BOUND_KIND_UBO {
                self.record_verified_pages(
                    addr,
                    sync_sz,
                    cur_seq,
                    cur_cpu_gen,
                    inline_clean,
                    false,
                    false,
                    is_granular,
                    span_all_volatile,
                );
            } else if bound_kind == BOUND_KIND_VB && tracking_clean {
                self.record_verified_pages(
                    addr,
                    sync_sz,
                    cur_seq,
                    0,
                    inline_clean,
                    false,
                    false,
                    is_granular,
                    false,
                );
            }
            self.whole_clean_tried_seq = cur_seq;
            self.range = resolved;
            self.last_addr = addr;
            self.last_size = sz;
            self.last_sync_size = sync_sz;
            self.cache_gen = cache_gen;
            self.sync_seq = cur_seq;
            return Ok((
                resolved,
                if did_upload {
                    if tracking_clean { 2 } else { 4 }
                } else {
                    0
                },
            ));
        }
        Err(Self::P2_WHY_SLOT_MISS)
    }

    /// Fast Pass-2 synchronization for a deferred read-only UBO whose backing
    /// buffer is already resident in `self.bufs[0]`, covering both non-granular
    /// buffers and small (`sync_sz <= 65536`) granular ranges.
    ///
    /// Synchronizes `[addr, addr + sync_sz)` directly via
    /// [`Buffer::synchronize_memory_exact`] without re-running `is_synced_for_seq`
    /// or a `BufferCache` lookup. Returns `None` when the slot cannot be handled
    /// directly so the caller falls back to [`Self::resolve_with_multi_and_recent`].
    #[inline]
    fn try_sync_single_resident_ubo(
        &mut self,
        range: &MultiRange,
        cache_gen: u64,
        cur_seq: i32,
        cur_cpu_gen: u32,
        sync_limit: u64,
        allow_granular: bool,
    ) -> Option<BufferRange> {
        if range.count() != 1 && !Self::can_collapse_sub0(range, false, false, sync_limit) {
            return None;
        }
        let sub = range.get_sub_range(0);
        let addr = sub.address();
        if addr == PTE_UNMAPPED {
            return None;
        }
        let sz = sub.size();
        let sync_sz = sz.min(sync_limit);
        if self.cache_gen != cache_gen {
            return None;
        }
        let (s0, e0) = self.buf_ranges[0];
        if addr < s0 || addr.checked_add(sz)? > e0 {
            return None;
        }
        let buf = self.bufs[0].as_ref()?;
        if buf.has_pending_virtual_writes_fast() {
            return None;
        }
        if buf.is_granular() && (!allow_granular || sync_sz > 65536) {
            return None;
        }
        buf.mark_bound_kind(BOUND_KIND_UBO);
        // Sample generations BEFORE syncing so concurrent CPU writes arriving
        // after guest memory is read remain observable on the next bind.
        let fdg = buf.force_dirty_gen();
        let gfdg = buf.granular_fdg();
        let is_granular = buf.is_granular();
        if sync_sz != 0 {
            buf.synchronize_memory_exact(addr, sync_sz);
            if cur_cpu_gen != 0
                && buf.force_dirty_gen() == fdg
                && buf.granular_fdg() == gfdg
                && !buf.has_inline_dirty_overlapping(addr, sync_sz)
            {
                buf.mark_range_volatile_verified_for_cpu_gen(addr, sync_sz, cur_cpu_gen);
            }
        }
        let inline_clean = !buf.has_dirty();
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            CBUF_PROF_UBO_SYNC_HIT.fetch_add(1, Ordering::Relaxed);
        }
        let same_range = self.last_addr == addr && self.last_size == sz && self.sync_seq == cur_seq;
        if self.last_addr != addr || self.last_size != sz {
            self.range = buf.get_range_untouched(addr, sz, false);
            self.last_addr = addr;
            self.last_size = sz;
        }
        self.last_sync_size = if same_range {
            self.last_sync_size.max(sync_sz)
        } else {
            sync_sz
        };
        let fdg_same_prev = self.force_dirty_gen == fdg;
        let gfdg_same_prev = self.granular_fdg == gfdg;
        self.sync_seq = cur_seq;
        self.force_dirty_gen = fdg;
        self.granular_fdg = gfdg;
        if cur_seq != i32::MIN {
            if buf.size() <= MAX_WHOLE_BUF_CLEAN_SCAN_BYTES {
                self.whole_clean_tried_seq = cur_seq;
                if buf.try_mark_whole_clean_for_seq(cur_seq, MAX_WHOLE_BUF_CLEAN_SCAN_BYTES) {
                    self.buf_clean_seq = cur_seq;
                } else if self.buf_clean_seq == cur_seq {
                    self.buf_clean_seq = i32::MIN;
                }
            } else if self.buf_clean_seq == cur_seq {
                self.buf_clean_seq = i32::MIN;
            }
        }
        let span_vol =
            cur_cpu_gen != 0 && sync_sz != 0 && !is_granular && buf.is_non_granular_volatile_only();
        self.record_verified_pages(
            addr,
            sync_sz,
            cur_seq,
            cur_cpu_gen,
            inline_clean,
            fdg_same_prev,
            gfdg_same_prev,
            is_granular,
            span_vol,
        );
        Some(self.range)
    }

    /// Fast Pass-2 finalizer for a read-only resident slot whose backing buffer
    /// was just synchronized by [`SyncBatch::synchronize`] in this draw.
    ///
    /// Verifies that no concurrent tracked writes arrived after the batch,
    /// flushes any remaining overlapping inline dirty span, and updates the
    /// slot's cached generations and range without re-entering
    /// [`Self::resolve_with_multi_and_recent`].
    #[inline]
    fn try_finish_batched_resident(
        &mut self,
        range: &MultiRange,
        aligned: bool,
        cache_gen: u64,
        cur_seq: i32,
        cur_cpu_gen: u32,
        sync_limit: u64,
    ) -> Option<BufferRange> {
        if range.count() != 1 && !Self::can_collapse_sub0(range, false, aligned, sync_limit) {
            return None;
        }
        let sub = range.get_sub_range(0);
        let addr = sub.address();
        if addr == PTE_UNMAPPED {
            return None;
        }
        let sz = sub.size();
        let sync_sz = sz.min(sync_limit);
        if self.cache_gen != cache_gen {
            return None;
        }
        let (s0, e0) = self.buf_ranges[0];
        if addr < s0 || addr.checked_add(sz)? > e0 {
            return None;
        }
        let buf = self.bufs[0].as_ref()?;
        if buf.has_pending_virtual_writes_fast() {
            return None;
        }
        // Sample generations BEFORE verifying/flushing state so any concurrent
        // CPU write landing afterwards remains observable on the next bind.
        let fdg = buf.force_dirty_gen();
        let gfdg = buf.granular_fdg();
        let is_granular = buf.is_granular();
        if sync_sz != 0 && buf.has_tracked_writes_for_seq(addr, sync_sz, cur_seq) {
            return None;
        }
        let (_, inline_clean) = if sync_sz != 0 {
            buf.sync_inline_dirty_with_fdg(addr, sync_sz, fdg)
        } else {
            (false, !buf.has_dirty())
        };
        if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
            CBUF_PROF_UBO_SYNC_HIT.fetch_add(1, Ordering::Relaxed);
        }
        let same_range = self.last_addr == addr && self.last_size == sz && self.sync_seq == cur_seq;
        if self.last_addr != addr || self.last_size != sz {
            self.range = if aligned {
                buf.get_range_aligned(addr, sz, false)
            } else {
                buf.get_range_untouched(addr, sz, false)
            };
            self.last_addr = addr;
            self.last_size = sz;
        }
        self.last_sync_size = if same_range {
            self.last_sync_size.max(sync_sz)
        } else {
            sync_sz
        };
        let fdg_same_prev = self.force_dirty_gen == fdg;
        let gfdg_same_prev = self.granular_fdg == gfdg;
        self.sync_seq = cur_seq;
        self.force_dirty_gen = fdg;
        self.granular_fdg = gfdg;
        if cur_seq != i32::MIN {
            if inline_clean && buf.size() <= MAX_WHOLE_BUF_CLEAN_SCAN_BYTES {
                self.whole_clean_tried_seq = cur_seq;
                if buf.try_mark_whole_clean_for_seq(cur_seq, MAX_WHOLE_BUF_CLEAN_SCAN_BYTES) {
                    self.buf_clean_seq = cur_seq;
                } else if self.buf_clean_seq == cur_seq {
                    self.buf_clean_seq = i32::MIN;
                }
            } else if self.buf_clean_seq == cur_seq {
                self.buf_clean_seq = i32::MIN;
            }
        }
        if !aligned {
            if cur_cpu_gen != 0
                && sync_sz != 0
                && buf.force_dirty_gen() == fdg
                && buf.granular_fdg() == gfdg
                && !buf.has_inline_dirty_overlapping(addr, sync_sz)
            {
                buf.mark_range_volatile_verified_for_cpu_gen(addr, sync_sz, cur_cpu_gen);
            }
            let span_vol = cur_cpu_gen != 0
                && sync_sz != 0
                && !is_granular
                && buf.is_non_granular_volatile_only();
            self.record_verified_pages(
                addr,
                sync_sz,
                cur_seq,
                cur_cpu_gen,
                inline_clean,
                fdg_same_prev,
                gfdg_same_prev,
                is_granular,
                span_vol,
            );
        }
        Some(self.range)
    }

    /// Returns `true` when this slot still holds what was synchronized for
    /// `cur_seq`, and its buffer either did not receive a `force_dirty` since
    /// or has already finished uploading its inline dirty span (`synced_fdg`).
    ///
    /// The generation belongs to the buffer of the slot, so this stays an O(1)
    /// skip no matter how many other buffers were updated in the meantime.
    #[inline]
    fn is_unchanged(&self, cache_gen: u64, cur_seq: i32, sync_limit: u64) -> bool {
        self.unchanged_status(cache_gen, cur_seq, sync_limit) != 0
    }

    /// Same as [`Self::is_unchanged`], returning `0` if changed, `1` if exact
    /// `force_dirty_gen` match, or `2` if matched via `Buffer::synced_fdg`.
    #[inline]
    fn unchanged_status(&self, cache_gen: u64, cur_seq: i32, sync_limit: u64) -> u8 {
        if self.cache_gen != cache_gen
            || self.last_addr == u64::MAX
            || self.sync_seq != cur_seq
            || self.last_sync_size < self.last_size.min(sync_limit)
        {
            return 0;
        }
        let Some(ref buf) = self.bufs[0] else {
            return 0;
        };
        if buf.has_pending_virtual_writes_fast() {
            return 0;
        }
        let fdg = buf.force_dirty_gen();
        let gfdg = buf.granular_fdg();
        if fdg == self.force_dirty_gen && gfdg == self.granular_fdg {
            return 1;
        }
        let sync_sz = self.last_size.min(sync_limit);
        if buf.synced_fdg() == fdg
            && (gfdg == self.granular_fdg
                || buf.is_range_granular_clean_fast(self.last_addr, sync_sz)
                || !buf.has_tracked_writes_for_seq(self.last_addr, sync_sz, cur_seq))
        {
            return 2;
        }
        0
    }

    /// Returns `true` when a read-only multi-range UBO's static shader read
    /// bound (`sync_limit`) fits completely inside sub-range 0 so it can be
    /// resolved via the fast single-range physical buffer path.
    #[inline]
    fn can_collapse_sub0(
        range: &MultiRange,
        is_write: bool,
        aligned: bool,
        sync_limit: u64,
    ) -> bool {
        if is_write || aligned || range.count() <= 1 || sync_limit == 0 || sync_limit == u64::MAX {
            return false;
        }
        let sub0 = range.get_sub_range(0);
        sub0.address() != PTE_UNMAPPED && sync_limit <= sub0.size()
    }

    #[cfg(test)]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &mut self,
        range: &MultiRange,
        buffer_cache: &BufferCache,
        phys_buf_cache: &mut PhysBufCache,
        stage: BufferStage,
        is_write: bool,
        aligned: bool,
        bound_kind: u8,
        cache_gen: u64,
        cur_seq: i32,
        sync_limit: u64,
    ) -> BufferRange {
        self.resolve_with_multi_cache(
            range,
            buffer_cache,
            phys_buf_cache,
            None,
            stage,
            is_write,
            aligned,
            bound_kind,
            cache_gen,
            cur_seq,
            sync_limit,
        )
    }

    #[cfg(test)]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn resolve_with_multi_cache(
        &mut self,
        range: &MultiRange,
        buffer_cache: &BufferCache,
        phys_buf_cache: &mut PhysBufCache,
        multi_buf_cache: Option<&mut [Option<CachedMultiSlot>; MULTI_BUF_CACHE_LEN]>,
        stage: BufferStage,
        is_write: bool,
        aligned: bool,
        bound_kind: u8,
        cache_gen: u64,
        cur_seq: i32,
        sync_limit: u64,
    ) -> BufferRange {
        self.resolve_with_multi_and_recent(
            range,
            buffer_cache,
            phys_buf_cache,
            multi_buf_cache,
            None,
            None,
            stage,
            is_write,
            aligned,
            bound_kind,
            cache_gen,
            cur_seq,
            0,
            sync_limit,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn resolve_with_multi_and_recent(
        &mut self,
        range: &MultiRange,
        buffer_cache: &BufferCache,
        phys_buf_cache: &mut PhysBufCache,
        multi_buf_cache: Option<&mut [Option<CachedMultiSlot>; MULTI_BUF_CACHE_LEN]>,
        recent_multi_bufs: Option<&mut [Option<CachedMultiBuf>; RECENT_MULTI_BUFS]>,
        write_multi_buf_cache: Option<&mut WriteMultiBufCache>,
        stage: BufferStage,
        is_write: bool,
        aligned: bool,
        bound_kind: u8,
        cache_gen: u64,
        cur_seq: i32,
        cur_cpu_gen: u32,
        sync_limit: u64,
    ) -> BufferRange {
        if !is_write
            && (range.count() == 1 || Self::can_collapse_sub0(range, false, aligned, sync_limit))
        {
            let sub = range.get_sub_range(0);
            let addr = sub.address();
            if addr == PTE_UNMAPPED {
                return BufferRange::EMPTY;
            }
            let sz = sub.size();
            let sync_sz = sz.min(sync_limit);
            let way0_hit = self.cache_gen == cache_gen && {
                let (s0, e0) = self.buf_ranges[0];
                addr >= s0 && addr + sz <= e0
            };
            if way0_hit || (self.cache_gen == cache_gen && self.promote_matching(addr, sz)) {
                if let Some(ref buf) = self.bufs[0] {
                    // Generations are sampled before checking the dirty state
                    // they guard (see `Buffer::publish_force_dirty`).
                    let fdg = buf.force_dirty_gen();
                    let gfdg = buf.granular_fdg();
                    let no_vdeps = !buf.has_pending_virtual_writes_fast();
                    let gfdg_same = self.granular_fdg == gfdg;
                    let cpu_gen_ok = cur_cpu_gen == 0
                        || self.verified_cpu_gen == 0
                        || self.verified_cpu_gen == cur_cpu_gen;
                    let same_range = self.last_addr == addr
                        && self.last_size == sz
                        && self.sync_seq == cur_seq
                        && no_vdeps
                        && cpu_gen_ok;
                    let sync_covered = same_range && self.last_sync_size >= sync_sz;
                    let fdg_ok =
                        gfdg_same && (self.force_dirty_gen == fdg || buf.synced_fdg() == fdg);
                    if sync_covered && fdg_ok {
                        if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                            CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                        }
                        self.force_dirty_gen = fdg;
                        return self.range;
                    }
                    // When a ring-buffer offset moves inside the same `Buffer`
                    // whose whole dirty/volatile state was already confirmed
                    // clean for `(cur_seq, fdg)`, skip `is_synced_for_seq`.
                    let whole_buf_clean =
                        cur_seq != i32::MIN && self.buf_clean_seq == cur_seq && no_vdeps;
                    let volatile_span_ok = bound_kind == BOUND_KIND_UBO
                        && cur_cpu_gen != 0
                        && self.verified_cpu_gen == cur_cpu_gen
                        && self.verified_span_is_volatile();
                    let page_verified = cur_seq != i32::MIN
                        && (self.verified_page_seq == cur_seq || volatile_span_ok)
                        && no_vdeps
                        && cpu_gen_ok
                        && fdg_ok
                        && self.verified_page_covers(addr, sync_sz);
                    let volatile_cpu_gen_verified = bound_kind == BOUND_KIND_UBO
                        && !page_verified
                        && no_vdeps
                        && cur_cpu_gen != 0
                        && sync_sz != 0
                        && !buf.has_inline_dirty_overlapping(addr, sync_sz)
                        && buf.is_range_volatile_verified_for_cpu_gen(addr, sync_sz, cur_cpu_gen);
                    if (whole_buf_clean && fdg_ok) || page_verified || volatile_cpu_gen_verified {
                        if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                            CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                        }
                        if self.last_addr != addr || self.last_size != sz {
                            self.range = if aligned {
                                buf.get_range_aligned(addr, sz, false)
                            } else {
                                buf.get_range_untouched(addr, sz, false)
                            };
                            self.last_addr = addr;
                            self.last_size = sz;
                        }
                        self.last_sync_size = if same_range {
                            self.last_sync_size.max(sync_sz)
                        } else {
                            sync_sz
                        };
                        if volatile_cpu_gen_verified
                            && (!fdg_ok || self.verified_cpu_gen != cur_cpu_gen)
                        {
                            self.verified_page_seq = i32::MIN;
                            self.verified_page_start_off = 0;
                            self.verified_page_end_off = 0;
                            self.verified_cpu_gen = cur_cpu_gen;
                            self.set_verified_span_volatile(false);
                        }
                        self.sync_seq = cur_seq;
                        self.force_dirty_gen = fdg;
                        self.granular_fdg = gfdg;
                        if volatile_cpu_gen_verified && self.buf_clean_seq == cur_seq {
                            self.buf_clean_seq = i32::MIN;
                        }
                        return self.range;
                    }
                    // A slot that moved to another range of its buffer, or that
                    // a new sequence number or an unrelated inline update made
                    // look stale, usually still has nothing to upload.
                    let fast_whole_clean = no_vdeps && buf.is_whole_buffer_clean_fast();
                    let synced = fast_whole_clean
                        || if no_vdeps {
                            buf.is_synced_for_seq_after_clean_check(addr, sync_sz, cur_seq)
                        } else {
                            buf.is_synced_for_seq(addr, sync_sz, cur_seq)
                        };
                    if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                        if synced {
                            CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                        } else {
                            CBUF_PROF_UBO_SYNC_HIT.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    if !synced {
                        let granular_clean = no_vdeps && buf.is_granular_bitmap_clean_fast();
                        let range_granular_clean = granular_clean
                            || (no_vdeps
                                && sync_sz != 0
                                && buf.is_range_granular_clean_fast(addr, sync_sz));
                        if range_granular_clean || ((sync_covered || whole_buf_clean) && gfdg_same)
                        {
                            let (_, inline_clean) = if sync_sz == 0 {
                                (false, !buf.has_dirty())
                            } else {
                                buf.sync_inline_dirty_with_fdg(addr, sync_sz, fdg)
                            };
                            let is_granular = buf.is_granular();
                            if self.last_addr != addr || self.last_size != sz {
                                self.range = if aligned {
                                    buf.get_range_aligned(addr, sz, false)
                                } else {
                                    buf.get_range_untouched(addr, sz, false)
                                };
                                self.last_addr = addr;
                                self.last_size = sz;
                            }
                            self.last_sync_size = if same_range {
                                self.last_sync_size.max(sync_sz)
                            } else {
                                sync_sz
                            };
                            let fdg_same_prev = self.force_dirty_gen == fdg;
                            self.sync_seq = cur_seq;
                            self.force_dirty_gen = fdg;
                            self.granular_fdg = gfdg;
                            if cur_seq != i32::MIN {
                                if inline_clean
                                    && (granular_clean || (whole_buf_clean && gfdg_same))
                                {
                                    self.buf_clean_seq = cur_seq;
                                } else if self.buf_clean_seq == cur_seq {
                                    self.buf_clean_seq = i32::MIN;
                                }
                            }
                            if bound_kind == BOUND_KIND_UBO {
                                self.record_verified_pages(
                                    addr,
                                    sync_sz,
                                    cur_seq,
                                    cur_cpu_gen,
                                    inline_clean,
                                    fdg_same_prev,
                                    gfdg_same,
                                    is_granular,
                                    false,
                                );
                            }
                            return self.range;
                        }
                        buf.copy_from_dependant_virtual_buffers();
                        if sync_sz != 0 {
                            buf.synchronize_memory(addr, sync_sz);
                            if bound_kind == BOUND_KIND_UBO
                                && no_vdeps
                                && cur_cpu_gen != 0
                                && buf.force_dirty_gen() == fdg
                                && buf.granular_fdg() == gfdg
                                && !buf.has_inline_dirty_overlapping(addr, sync_sz)
                            {
                                buf.mark_range_volatile_verified_for_cpu_gen(
                                    addr,
                                    sync_sz,
                                    cur_cpu_gen,
                                );
                            }
                        }
                    }
                    if self.last_addr != addr || self.last_size != sz {
                        self.range = if aligned {
                            buf.get_range_aligned(addr, sz, false)
                        } else {
                            buf.get_range_untouched(addr, sz, false)
                        };
                        self.last_addr = addr;
                        self.last_size = sz;
                    }
                    self.last_sync_size = if same_range {
                        self.last_sync_size.max(sync_sz)
                    } else {
                        sync_sz
                    };
                    let is_granular = buf.is_granular();
                    let inline_clean = !buf.has_dirty();
                    let fdg_same_prev = self.force_dirty_gen == fdg;
                    self.sync_seq = cur_seq;
                    self.force_dirty_gen = fdg;
                    self.granular_fdg = gfdg;
                    if cur_seq != i32::MIN && no_vdeps {
                        if fast_whole_clean {
                            self.buf_clean_seq = cur_seq;
                        } else if self.whole_clean_tried_seq != cur_seq
                            || (!synced && buf.size() <= MAX_WHOLE_BUF_CLEAN_SCAN_BYTES)
                        {
                            self.whole_clean_tried_seq = cur_seq;
                            if buf.try_mark_whole_clean_for_seq(
                                cur_seq,
                                MAX_WHOLE_BUF_CLEAN_SCAN_BYTES,
                            ) {
                                self.buf_clean_seq = cur_seq;
                            } else if self.buf_clean_seq == cur_seq {
                                self.buf_clean_seq = i32::MIN;
                            }
                        } else if self.buf_clean_seq == cur_seq {
                            self.buf_clean_seq = i32::MIN;
                        }
                    } else if self.buf_clean_seq == cur_seq {
                        self.buf_clean_seq = i32::MIN;
                    }
                    if bound_kind == BOUND_KIND_UBO {
                        let span_vol = cur_cpu_gen != 0
                            && sync_sz != 0
                            && !is_granular
                            && buf.is_non_granular_volatile_only();
                        self.record_verified_pages(
                            addr,
                            sync_sz,
                            cur_seq,
                            cur_cpu_gen,
                            inline_clean && no_vdeps,
                            fdg_same_prev,
                            gfdg_same,
                            is_granular,
                            span_vol,
                        );
                    }
                    return self.range;
                }
            }
            if let Some(buf) = phys_buf_cache.find(addr, sz) {
                buf.mark_bound_kind(bound_kind);
                let fdg = buf.force_dirty_gen();
                let gfdg = buf.granular_fdg();
                let no_vdeps_pre = !buf.has_pending_virtual_writes_fast();
                let volatile_cpu_gen_verified = bound_kind == BOUND_KIND_UBO
                    && no_vdeps_pre
                    && cur_cpu_gen != 0
                    && sync_sz != 0
                    && !buf.has_inline_dirty_overlapping(addr, sync_sz)
                    && buf.is_range_volatile_verified_for_cpu_gen(addr, sync_sz, cur_cpu_gen);
                let synced =
                    volatile_cpu_gen_verified || buf.is_synced_for_seq(addr, sync_sz, cur_seq);
                if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                    if synced {
                        CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                    } else {
                        CBUF_PROF_UBO_SYNC_HIT.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if !synced {
                    buf.copy_from_dependant_virtual_buffers();
                    if sync_sz != 0 {
                        buf.synchronize_memory(addr, sync_sz);
                        if bound_kind == BOUND_KIND_UBO
                            && no_vdeps_pre
                            && cur_cpu_gen != 0
                            && buf.force_dirty_gen() == fdg
                            && buf.granular_fdg() == gfdg
                            && !buf.has_inline_dirty_overlapping(addr, sync_sz)
                        {
                            buf.mark_range_volatile_verified_for_cpu_gen(
                                addr,
                                sync_sz,
                                cur_cpu_gen,
                            );
                        }
                    }
                }
                let resolved = if aligned {
                    buf.get_range_aligned(addr, sz, false)
                } else {
                    buf.get_range_untouched(addr, sz, false)
                };
                let no_vdeps = !buf.has_pending_virtual_writes_fast();
                let is_granular = buf.is_granular();
                let inline_clean = !buf.has_dirty();
                let buf_clean = cur_seq != i32::MIN
                    && no_vdeps
                    && !volatile_cpu_gen_verified
                    && buf.try_mark_whole_clean_for_seq(cur_seq, MAX_WHOLE_BUF_CLEAN_SCAN_BYTES);
                self.force_dirty_gen = fdg;
                self.granular_fdg = gfdg;
                self.insert_buf(Arc::clone(buf), cache_gen);
                if buf_clean {
                    self.buf_clean_seq = cur_seq;
                }
                if volatile_cpu_gen_verified {
                    self.verified_cpu_gen = cur_cpu_gen;
                } else if bound_kind == BOUND_KIND_UBO {
                    let span_vol = cur_cpu_gen != 0
                        && sync_sz != 0
                        && !is_granular
                        && buf.is_non_granular_volatile_only();
                    self.record_verified_pages(
                        addr,
                        sync_sz,
                        cur_seq,
                        cur_cpu_gen,
                        inline_clean && no_vdeps,
                        false,
                        false,
                        is_granular,
                        span_vol,
                    );
                }
                self.range = resolved;
                self.last_addr = addr;
                self.last_size = sz;
                self.last_sync_size = sync_sz;
                self.cache_gen = cache_gen;
                self.sync_seq = cur_seq;
                return resolved;
            }
            if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                CBUF_PROF_UBO_CACHE_MISS.fetch_add(1, Ordering::Relaxed);
            }
            let (resolved, buf) = buffer_cache
                .get_buffer_range_with_arc_sync(addr, sz, sync_sz, stage, false, aligned);
            buf.mark_bound_kind(bound_kind);
            phys_buf_cache.insert(addr, &buf);
            let fdg = buf.force_dirty_gen();
            let gfdg = buf.granular_fdg();
            let no_vdeps = !buf.has_pending_virtual_writes_fast();
            let is_granular = buf.is_granular();
            let inline_clean = !buf.has_dirty();
            if bound_kind == BOUND_KIND_UBO
                && no_vdeps
                && cur_cpu_gen != 0
                && sync_sz != 0
                && !buf.has_inline_dirty_overlapping(addr, sync_sz)
            {
                buf.mark_range_volatile_verified_for_cpu_gen(addr, sync_sz, cur_cpu_gen);
            }
            let buf_clean = cur_seq != i32::MIN
                && no_vdeps
                && buf.try_mark_whole_clean_for_seq(cur_seq, MAX_WHOLE_BUF_CLEAN_SCAN_BYTES);
            let span_vol = bound_kind == BOUND_KIND_UBO
                && cur_cpu_gen != 0
                && sync_sz != 0
                && !is_granular
                && buf.is_non_granular_volatile_only();
            self.force_dirty_gen = fdg;
            self.granular_fdg = gfdg;
            self.insert_buf(buf, cache_gen);
            if buf_clean {
                self.buf_clean_seq = cur_seq;
            }
            if bound_kind == BOUND_KIND_UBO {
                self.record_verified_pages(
                    addr,
                    sync_sz,
                    cur_seq,
                    cur_cpu_gen,
                    inline_clean && no_vdeps,
                    false,
                    false,
                    is_granular,
                    span_vol,
                );
            }
            self.range = resolved;
            self.last_addr = addr;
            self.last_size = sz;
            self.last_sync_size = sync_sz;
            self.cache_gen = cache_gen;
            self.sync_seq = cur_seq;
            return resolved;
        }
        if range.count() == 1 {
            let sub = range.get_sub_range(0);
            if sub.address() != PTE_UNMAPPED && sub.size() != 0 {
                if let Some(resolved) = self.resolve_write(
                    sub.address(),
                    sub.size(),
                    buffer_cache,
                    phys_buf_cache,
                    stage,
                    aligned,
                    bound_kind,
                    cache_gen,
                    cur_seq,
                ) {
                    return resolved;
                }
            }
        }
        self.resolve_multi(
            range,
            buffer_cache,
            phys_buf_cache,
            multi_buf_cache,
            recent_multi_bufs,
            write_multi_buf_cache,
            stage,
            is_write,
            aligned,
            bound_kind,
            cache_gen,
            cur_seq,
        )
    }

    /// Resolve a genuine multi-range binding (or single-range write fallback)
    /// without wiping warm single-range physical [`Arc<Buffer>`]s in `self.bufs`.
    #[allow(clippy::too_many_arguments)]
    fn resolve_multi(
        &mut self,
        range: &MultiRange,
        buffer_cache: &BufferCache,
        phys_buf_cache: &mut PhysBufCache,
        multi_buf_cache: Option<&mut [Option<CachedMultiSlot>; MULTI_BUF_CACHE_LEN]>,
        mut recent_multi_bufs: Option<&mut [Option<CachedMultiBuf>; RECENT_MULTI_BUFS]>,
        write_multi_buf_cache: Option<&mut WriteMultiBufCache>,
        stage: BufferStage,
        is_write: bool,
        aligned: bool,
        bound_kind: u8,
        cache_gen: u64,
        cur_seq: i32,
    ) -> BufferRange {
        // Keep warm `self.bufs` entries for the current `cache_gen`; only clear
        // the active single-range descriptor (`last_addr/last_size/sync_seq`).
        if self.cache_gen != NO_CACHE_GEN && self.cache_gen != cache_gen {
            self.invalidate();
        } else {
            self.invalidate_range();
        }
        if range.count() > 1 {
            let sub0 = range.get_sub_range(0);
            let sub1 = range.get_sub_range(1);
            let sub0_pa = sub0.address();
            let sub0_sz = sub0.size();
            let sub1_pa = sub1.address();
            let total_size = range.total_size();
            let h = multi_buf_hash(sub0_pa, sub0_sz, sub1_pa, total_size);

            if !is_write {
                // Sample per-kind dirty/virtual-mod generations BEFORE checking
                // or syncing sub-ranges (see `Buffer::publish_force_dirty`), so
                // inline UBO writes do not invalidate multi-range IB/VB/SSBO caches.
                let kind_fdg = super::buffer::global_buffer_fdg_for_kind(bound_kind);
                let vmod = buffer_cache.virtual_modified_sequence();
                let cur_frame = buffer_cache.frame_number();
                if let Some(ref mut cached) = self.last_multi {
                    if cached.matches(cache_gen, sub0_pa, sub0_sz, sub1_pa, total_size, range) {
                        let cur_mod_seq = cached.multi_buf.modification_sequence_number();
                        if cached.sync_seq == cur_seq
                            && cached.bound_kind == bound_kind
                            && cached.kind_fdg == kind_fdg
                            && cached.mod_seq == cur_mod_seq
                            && cached.virtual_mod_seq == vmod
                        {
                            if !aligned && ryujinx_common::performance_counter::perf_prof::enabled()
                            {
                                CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                            }
                            if cached.last_touched_frame != cur_frame {
                                cached.last_touched_frame = cur_frame;
                                buffer_cache.touch_multi_range_buffer(&cached.multi_buf);
                            }
                            return cached.host_range;
                        }
                        let all_synced = buffer_cache
                            .synchronize_multi_range_for_seq(range, cur_seq, bound_kind);
                        if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                            if all_synced {
                                CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                            } else {
                                CBUF_PROF_UBO_SYNC_HIT.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        cached.sync_seq = cur_seq;
                        cached.bound_kind = bound_kind;
                        cached.kind_fdg = kind_fdg;
                        cached.mod_seq = cur_mod_seq;
                        cached.virtual_mod_seq = vmod;
                        if cached.last_touched_frame != cur_frame {
                            cached.last_touched_frame = cur_frame;
                            buffer_cache.touch_multi_range_buffer(&cached.multi_buf);
                        }
                        return cached.host_range;
                    }
                }
                if let Some(mc) = multi_buf_cache {
                    if let Some(ref mut cached) = mc[h] {
                        if cached.matches(cache_gen, sub0_pa, sub0_sz, sub1_pa, total_size, range) {
                            let cur_mod_seq = cached.multi_buf.modification_sequence_number();
                            if cached.sync_seq == cur_seq
                                && cached.bound_kind == bound_kind
                                && cached.kind_fdg == kind_fdg
                                && cached.mod_seq == cur_mod_seq
                                && cached.virtual_mod_seq == vmod
                            {
                                if !aligned
                                    && ryujinx_common::performance_counter::perf_prof::enabled()
                                {
                                    CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                                }
                                if cached.last_touched_frame != cur_frame {
                                    cached.last_touched_frame = cur_frame;
                                    buffer_cache.touch_multi_range_buffer(&cached.multi_buf);
                                }
                                return cached.host_range;
                            }
                            let all_synced = buffer_cache
                                .synchronize_multi_range_for_seq(range, cur_seq, bound_kind);
                            if !aligned && ryujinx_common::performance_counter::perf_prof::enabled()
                            {
                                if all_synced {
                                    CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                                } else {
                                    CBUF_PROF_UBO_SYNC_HIT.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            cached.sync_seq = cur_seq;
                            cached.bound_kind = bound_kind;
                            cached.kind_fdg = kind_fdg;
                            cached.mod_seq = cur_mod_seq;
                            cached.virtual_mod_seq = vmod;
                            if cached.last_touched_frame != cur_frame {
                                cached.last_touched_frame = cur_frame;
                                buffer_cache.touch_multi_range_buffer(&cached.multi_buf);
                            }
                            return cached.host_range;
                        }
                    }
                    if let Some(recent) = recent_multi_bufs.as_deref_mut() {
                        if let Some(way) = recent.iter().position(|slot| {
                            slot.as_ref().is_some_and(|e| {
                                e.cache_gen == cache_gen && e.multi_buf.range().contains(range)
                            })
                        }) {
                            if way != 0 {
                                recent[..=way].rotate_right(1);
                            }
                            if let Some(ref mut e) = recent[0] {
                                let cur_mod_seq = e.multi_buf.modification_sequence_number();
                                let clean_hit = e.sync_seq == cur_seq
                                    && e.bound_kind == bound_kind
                                    && e.kind_fdg == kind_fdg
                                    && e.mod_seq == cur_mod_seq
                                    && e.virtual_mod_seq == vmod;
                                let all_synced = if clean_hit {
                                    true
                                } else {
                                    let synced = buffer_cache.synchronize_multi_range_for_seq(
                                        e.multi_buf.range(),
                                        cur_seq,
                                        bound_kind,
                                    );
                                    e.sync_seq = cur_seq;
                                    e.bound_kind = bound_kind;
                                    e.kind_fdg = kind_fdg;
                                    e.mod_seq = cur_mod_seq;
                                    e.virtual_mod_seq = vmod;
                                    synced
                                };
                                if !aligned
                                    && ryujinx_common::performance_counter::perf_prof::enabled()
                                {
                                    if all_synced {
                                        CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                                    } else {
                                        CBUF_PROF_UBO_SYNC_HIT.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                let host_range = e.multi_buf.get_range(range, false);
                                if e.last_touched_frame != cur_frame {
                                    e.last_touched_frame = cur_frame;
                                    buffer_cache.touch_multi_range_buffer(&e.multi_buf);
                                }
                                let entry = CachedMultiSlot {
                                    sub0_pa,
                                    sub0_sz,
                                    sub1_pa,
                                    total_size,
                                    range: range.clone(),
                                    multi_buf: Arc::clone(&e.multi_buf),
                                    host_range,
                                    cache_gen,
                                    sync_seq: cur_seq,
                                    bound_kind,
                                    kind_fdg,
                                    mod_seq: cur_mod_seq,
                                    virtual_mod_seq: vmod,
                                    last_touched_frame: cur_frame,
                                };
                                mc[h] = Some(entry.clone());
                                self.last_multi = Some(Box::new(entry));
                                return host_range;
                            }
                        }
                    }
                    if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                        CBUF_PROF_UBO_MULTI.fetch_add(1, Ordering::Relaxed);
                    }
                    if let Some((host_range, multi_buf)) = buffer_cache
                        .get_buffer_range_multi_cached(range, stage, false, bound_kind, cur_seq)
                    {
                        let mod_seq = multi_buf.modification_sequence_number();
                        if let Some(recent) = recent_multi_bufs.as_deref_mut() {
                            if multi_buf.range().total_size() > total_size {
                                let _ = buffer_cache.synchronize_multi_range_for_seq(
                                    multi_buf.range(),
                                    cur_seq,
                                    bound_kind,
                                );
                            }
                            if let Some(way) = recent.iter().position(|slot| {
                                slot.as_ref()
                                    .is_some_and(|e| Arc::ptr_eq(&e.multi_buf, &multi_buf))
                            }) {
                                if way != 0 {
                                    recent[..=way].rotate_right(1);
                                }
                            } else {
                                recent.rotate_right(1);
                            }
                            recent[0] = Some(CachedMultiBuf {
                                multi_buf: Arc::clone(&multi_buf),
                                cache_gen,
                                sync_seq: cur_seq,
                                bound_kind,
                                kind_fdg,
                                mod_seq,
                                virtual_mod_seq: vmod,
                                last_touched_frame: cur_frame,
                            });
                        }
                        let entry = CachedMultiSlot {
                            sub0_pa,
                            sub0_sz,
                            sub1_pa,
                            total_size,
                            range: range.clone(),
                            multi_buf,
                            host_range,
                            cache_gen,
                            sync_seq: cur_seq,
                            bound_kind,
                            kind_fdg,
                            mod_seq,
                            virtual_mod_seq: vmod,
                            last_touched_frame: cur_frame,
                        };
                        mc[h] = Some(entry.clone());
                        self.last_multi = Some(Box::new(entry));
                        return host_range;
                    }
                    self.last_multi = None;
                    return BufferRange::EMPTY;
                }
                if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                    CBUF_PROF_UBO_MULTI.fetch_add(1, Ordering::Relaxed);
                }
                if let Some((host_range, multi_buf)) = buffer_cache
                    .get_buffer_range_multi_cached(range, stage, false, bound_kind, cur_seq)
                {
                    let mod_seq = multi_buf.modification_sequence_number();
                    self.last_multi = Some(Box::new(CachedMultiSlot {
                        sub0_pa,
                        sub0_sz,
                        sub1_pa,
                        total_size,
                        range: range.clone(),
                        multi_buf,
                        host_range,
                        cache_gen,
                        sync_seq: cur_seq,
                        bound_kind,
                        kind_fdg,
                        mod_seq,
                        virtual_mod_seq: vmod,
                        last_touched_frame: cur_frame,
                    }));
                    return host_range;
                }
                self.last_multi = None;
                return BufferRange::EMPTY;
            }
            if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                CBUF_PROF_UBO_MULTI.fetch_add(1, Ordering::Relaxed);
            }
            self.last_multi = None;
            if let Some(recent) = recent_multi_bufs {
                for slot in recent.iter_mut() {
                    if slot
                        .as_ref()
                        .is_some_and(|e| e.multi_buf.range().contains(range))
                    {
                        *slot = None;
                    }
                }
            }
            if let Some(mc) = multi_buf_cache {
                if mc[h].as_ref().is_some_and(|c| {
                    c.matches(cache_gen, sub0_pa, sub0_sz, sub1_pa, total_size, range)
                }) {
                    mc[h] = None;
                }
            }
            if let Some(wmc) = write_multi_buf_cache {
                let wh = write_multi_buf_hash(sub0_pa, sub0_sz, sub1_pa, total_size);
                let cur_frame = buffer_cache.frame_number();
                if let Some(mb) = wmc.lookup(
                    wh,
                    cache_gen,
                    sub0_pa,
                    sub0_sz,
                    sub1_pa,
                    total_size,
                    range,
                    cur_frame,
                    buffer_cache,
                ) {
                    let mut all_covered = true;
                    for i in 0..range.count() {
                        let sub = range.get_sub_range(i);
                        let addr = sub.address();
                        let sz = sub.size();
                        if addr == PTE_UNMAPPED || sz == 0 {
                            continue;
                        }
                        if let Some(sub_buf) = phys_buf_cache.find(addr, sz) {
                            if bound_kind != 0 {
                                sub_buf.mark_bound_kind(bound_kind);
                            }
                            if !sub_buf.is_synced_for_seq(addr, sz, cur_seq) {
                                sub_buf.synchronize_memory(addr, sz);
                            }
                            sub_buf.signal_modified(addr, sz, stage);
                        } else if let Some(sub_buf) = buffer_cache.find_buffer_arc(addr, sz) {
                            if bound_kind != 0 {
                                sub_buf.mark_bound_kind(bound_kind);
                            }
                            if !sub_buf.is_synced_for_seq(addr, sz, cur_seq) {
                                sub_buf.synchronize_memory(addr, sz);
                            }
                            sub_buf.signal_modified(addr, sz, stage);
                            phys_buf_cache.insert(addr, &sub_buf);
                        } else {
                            all_covered = false;
                            break;
                        }
                    }
                    if all_covered {
                        return mb.get_range(range, true);
                    }
                }
                if let Some((host_range, multi_buf)) = buffer_cache
                    .get_buffer_range_multi_cached(range, stage, true, bound_kind, cur_seq)
                {
                    if multi_buf.is_sparse() {
                        wmc.record(
                            wh, sub0_pa, sub0_sz, sub1_pa, total_size, range, multi_buf, cache_gen,
                            cur_frame,
                        );
                    }
                    return host_range;
                }
                return BufferRange::EMPTY;
            }
            return buffer_cache
                .get_buffer_range_multi_cached(range, stage, true, bound_kind, cur_seq)
                .map_or(BufferRange::EMPTY, |(host_range, _)| host_range);
        }
        if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
            CBUF_PROF_UBO_MULTI.fetch_add(1, Ordering::Relaxed);
        }
        if aligned {
            buffer_cache.get_buffer_range_aligned_from_multi(range, stage, is_write)
        } else {
            buffer_cache.get_buffer_range_from_multi(range, stage, is_write)
        }
    }

    #[cfg(test)]
    #[inline]
    fn sync_only(
        &mut self,
        range: &MultiRange,
        buffer_cache: &BufferCache,
        cache_gen: u64,
        cur_seq: i32,
        sync_limit: u64,
    ) {
        self.sync_only_with_multi_cache(
            range,
            buffer_cache,
            None,
            0,
            cache_gen,
            cur_seq,
            0,
            sync_limit,
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn sync_only_with_multi_cache(
        &mut self,
        range: &MultiRange,
        buffer_cache: &BufferCache,
        multi_buf_cache: Option<&mut [Option<CachedMultiSlot>; MULTI_BUF_CACHE_LEN]>,
        bound_kind: u8,
        cache_gen: u64,
        cur_seq: i32,
        cur_cpu_gen: u32,
        sync_limit: u64,
    ) {
        let collapse_sub0 = Self::can_collapse_sub0(range, false, false, sync_limit);
        if (range.count() == 1 || collapse_sub0) && self.cache_gen == cache_gen {
            let sub = range.get_sub_range(0);
            let addr = sub.address();
            let sz = sub.size();
            if addr == PTE_UNMAPPED {
                return;
            }
            let sync_sz = sz.min(sync_limit);
            if self.promote_matching(addr, sz) {
                if let Some(ref buf) = self.bufs[0] {
                    let fdg = buf.force_dirty_gen();
                    let gfdg = buf.granular_fdg();
                    let no_vdeps = !buf.has_pending_virtual_writes_fast();
                    let gfdg_same = self.granular_fdg == gfdg;
                    let cpu_gen_ok = cur_cpu_gen == 0
                        || self.verified_cpu_gen == 0
                        || self.verified_cpu_gen == cur_cpu_gen;
                    let same_range = self.last_addr == addr
                        && self.last_size == sz
                        && self.sync_seq == cur_seq
                        && no_vdeps
                        && cpu_gen_ok;
                    let sync_covered = same_range && self.last_sync_size >= sync_sz;
                    let whole_buf_clean =
                        cur_seq != i32::MIN && self.buf_clean_seq == cur_seq && no_vdeps;
                    let fdg_ok =
                        gfdg_same && (self.force_dirty_gen == fdg || buf.synced_fdg() == fdg);
                    let volatile_cpu_gen_verified = bound_kind == BOUND_KIND_UBO
                        && no_vdeps
                        && cur_cpu_gen != 0
                        && sync_sz != 0
                        && !buf.has_inline_dirty_overlapping(addr, sync_sz)
                        && buf.is_range_volatile_verified_for_cpu_gen(addr, sync_sz, cur_cpu_gen);
                    if ((sync_covered || whole_buf_clean) && fdg_ok) || volatile_cpu_gen_verified {
                        self.force_dirty_gen = fdg;
                        if volatile_cpu_gen_verified {
                            if !fdg_ok || self.verified_cpu_gen != cur_cpu_gen {
                                self.verified_page_seq = i32::MIN;
                                self.verified_page_start_off = 0;
                                self.verified_page_end_off = 0;
                                self.verified_cpu_gen = cur_cpu_gen;
                            }
                            self.sync_seq = cur_seq;
                            self.granular_fdg = gfdg;
                            if self.buf_clean_seq == cur_seq {
                                self.buf_clean_seq = i32::MIN;
                            }
                        }
                        return;
                    }
                    let synced = buf.is_synced_for_seq(addr, sync_sz, cur_seq);
                    if !synced {
                        let granular_clean = no_vdeps && buf.is_granular_bitmap_clean_fast();
                        let range_granular_clean = granular_clean
                            || (no_vdeps
                                && sync_sz != 0
                                && buf.is_range_granular_clean_fast(addr, sync_sz));
                        if range_granular_clean || ((sync_covered || whole_buf_clean) && gfdg_same)
                        {
                            let (_, inline_clean) = if sync_sz == 0 {
                                (false, !buf.has_dirty())
                            } else {
                                buf.sync_inline_dirty_with_fdg(addr, sync_sz, fdg)
                            };
                            let is_granular = buf.is_granular();
                            let fdg_same_prev = self.force_dirty_gen == fdg;
                            self.sync_seq = cur_seq;
                            self.force_dirty_gen = fdg;
                            self.granular_fdg = gfdg;
                            if cur_seq != i32::MIN {
                                if inline_clean
                                    && (granular_clean || (whole_buf_clean && gfdg_same))
                                {
                                    self.buf_clean_seq = cur_seq;
                                } else if self.buf_clean_seq == cur_seq {
                                    self.buf_clean_seq = i32::MIN;
                                }
                            }
                            if bound_kind == BOUND_KIND_UBO {
                                self.record_verified_pages(
                                    addr,
                                    sync_sz,
                                    cur_seq,
                                    cur_cpu_gen,
                                    inline_clean,
                                    fdg_same_prev,
                                    gfdg_same,
                                    is_granular,
                                    false,
                                );
                            }
                            return;
                        }
                        if sync_sz != 0 {
                            buf.copy_from_dependant_virtual_buffers();
                            buf.synchronize_memory(addr, sync_sz);
                            if bound_kind == BOUND_KIND_UBO
                                && no_vdeps
                                && cur_cpu_gen != 0
                                && buf.force_dirty_gen() == fdg
                                && buf.granular_fdg() == gfdg
                                && !buf.has_inline_dirty_overlapping(addr, sync_sz)
                            {
                                buf.mark_range_volatile_verified_for_cpu_gen(
                                    addr,
                                    sync_sz,
                                    cur_cpu_gen,
                                );
                            }
                        }
                    }
                    let is_granular = buf.is_granular();
                    let inline_clean = !buf.has_dirty();
                    let fdg_same_prev = self.force_dirty_gen == fdg;
                    self.last_sync_size = if same_range {
                        self.last_sync_size.max(sync_sz)
                    } else {
                        sync_sz
                    };
                    self.sync_seq = cur_seq;
                    self.force_dirty_gen = fdg;
                    self.granular_fdg = gfdg;
                    if cur_seq != i32::MIN
                        && no_vdeps
                        && buf.try_mark_whole_clean_for_seq(cur_seq, MAX_WHOLE_BUF_CLEAN_SCAN_BYTES)
                    {
                        self.buf_clean_seq = cur_seq;
                    } else if self.buf_clean_seq == cur_seq {
                        self.buf_clean_seq = i32::MIN;
                    }
                    if bound_kind == BOUND_KIND_UBO {
                        let span_vol = cur_cpu_gen != 0
                            && sync_sz != 0
                            && !is_granular
                            && buf.is_non_granular_volatile_only();
                        self.record_verified_pages(
                            addr,
                            sync_sz,
                            cur_seq,
                            cur_cpu_gen,
                            inline_clean && no_vdeps,
                            fdg_same_prev,
                            gfdg_same,
                            is_granular,
                            span_vol,
                        );
                    }
                    return;
                }
            }
        }
        if range.count() > 1 {
            let sub0 = range.get_sub_range(0);
            let sub1 = range.get_sub_range(1);
            let sub0_pa = sub0.address();
            let sub0_sz = sub0.size();
            let sub1_pa = sub1.address();
            let total_size = range.total_size();
            let kind_fdg = super::buffer::global_buffer_fdg_for_kind(bound_kind);
            let vmod = buffer_cache.virtual_modified_sequence();
            if let Some(ref mut cached) = self.last_multi {
                if cached.matches(cache_gen, sub0_pa, sub0_sz, sub1_pa, total_size, range) {
                    let cur_mod_seq = cached.multi_buf.modification_sequence_number();
                    if cached.sync_seq == cur_seq
                        && cached.bound_kind == bound_kind
                        && cached.kind_fdg == kind_fdg
                        && cached.mod_seq == cur_mod_seq
                        && cached.virtual_mod_seq == vmod
                    {
                        return;
                    }
                    let _ =
                        buffer_cache.synchronize_multi_range_for_seq(range, cur_seq, bound_kind);
                    cached.sync_seq = cur_seq;
                    cached.bound_kind = bound_kind;
                    cached.kind_fdg = kind_fdg;
                    cached.mod_seq = cur_mod_seq;
                    cached.virtual_mod_seq = vmod;
                    return;
                }
            }
            if let Some(mc) = multi_buf_cache {
                let h = multi_buf_hash(sub0_pa, sub0_sz, sub1_pa, total_size);
                if let Some(ref mut cached) = mc[h] {
                    if cached.matches(cache_gen, sub0_pa, sub0_sz, sub1_pa, total_size, range) {
                        let cur_mod_seq = cached.multi_buf.modification_sequence_number();
                        if cached.sync_seq == cur_seq
                            && cached.bound_kind == bound_kind
                            && cached.kind_fdg == kind_fdg
                            && cached.mod_seq == cur_mod_seq
                            && cached.virtual_mod_seq == vmod
                        {
                            return;
                        }
                        let _ = buffer_cache
                            .synchronize_multi_range_for_seq(range, cur_seq, bound_kind);
                        cached.sync_seq = cur_seq;
                        cached.bound_kind = bound_kind;
                        cached.kind_fdg = kind_fdg;
                        cached.mod_seq = cur_mod_seq;
                        cached.virtual_mod_seq = vmod;
                        return;
                    }
                }
            }
            let _ = buffer_cache.synchronize_multi_range_for_seq(range, cur_seq, bound_kind);
            return;
        }
        buffer_cache.synchronize_buffer_range_from_multi(range);
    }
}

// ---------------------------------------------------------------------------
// ContiguousRange
// ---------------------------------------------------------------------------

/// Size of the direct-mapped cache of [`ContiguousRange`]s by GPU virtual address.
const CONTIGUOUS_CACHE_LEN: usize = 2048;

#[inline]
const fn contiguous_cache_hash(gpu_va: u64) -> usize {
    (gpu_va.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize
}

/// A GPU virtual address range that is known to map to one contiguous run of
/// physical memory, all of it backed by one buffer of the [`BufferCache`].
///
/// Games keep their geometry in few big buffers and draw different parts of
/// them, so consecutive draws have the same address, but different sizes. One
/// verified range covers all of those that are not larger than itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ContiguousRange {
    gpu_va: u64,
    /// Bytes at `gpu_va` that were checked. `0` if this is [`Self::NONE`].
    verified_size: u64,
    pa: u64,
    /// [`MemoryManager::remap_generation`] from before the check.
    remap_gen: u64,
    /// [`BufferCache::removal_generation`] from after the buffer was created.
    cache_gen: u64,
}

impl ContiguousRange {
    const NONE: Self = Self {
        gpu_va: u64::MAX,
        verified_size: 0,
        pa: PTE_UNMAPPED,
        remap_gen: u64::MAX,
        cache_gen: u64::MAX,
    };

    /// Whether this is what is known about `gpu_va`, and still true.
    #[inline]
    const fn is_current(&self, gpu_va: u64, remap_gen: u64, cache_gen: u64) -> bool {
        self.gpu_va == gpu_va
            && self.verified_size != 0
            && self.remap_gen == remap_gen
            && self.cache_gen == cache_gen
    }

    /// Whether all `size` bytes at `gpu_va` are known to be contiguous.
    #[inline]
    const fn covers(&self, gpu_va: u64, size: u64, remap_gen: u64, cache_gen: u64) -> bool {
        size != 0 && size <= self.verified_size && self.is_current(gpu_va, remap_gen, cache_gen)
    }
}

// ---------------------------------------------------------------------------
// ContiguousRegionCache (generation-validated VA->PA covering region cache)
// ---------------------------------------------------------------------------

/// Number of entries in the contiguous UBO VA->PA covering cache.
const UBO_CONTIGUOUS_CACHE_LEN: usize = 512;
/// Number of entries in the contiguous IB VA->PA covering cache.
const IB_CONTIGUOUS_CACHE_LEN: usize = 2048;
/// Number of entries in the contiguous VB VA->PA covering cache.
const VB_CONTIGUOUS_CACHE_LEN: usize = 1024;
/// Number of entries in the contiguous compute SSBO VA->PA covering cache.
const CP_SB_CONTIGUOUS_CACHE_LEN: usize = 256;
/// Number of direct-mapped 64 KiB-granule VA-page hash slots fronted in front
/// of [`BufferManager::cp_sb_pool`] (`256 * 32 B = 8 KiB`, L1d-resident).
const CP_SB_REGION_HASH_LEN: usize = 256;
/// Number of direct-mapped non-contiguous compute SSBO `MultiRange`
/// translations cached per channel (`check_cache_generation` clears on buffer
/// cache removal).
const CP_SB_MULTI_VA_CACHE_LEN: usize = 256;

#[inline]
const fn cp_sb_region_hash_slot(gpu_va: u64) -> usize {
    const { assert!(CP_SB_REGION_HASH_LEN == 256) };
    (((gpu_va >> 16).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 56) as usize
}

#[inline]
const fn cp_sb_multi_va_slot(gpu_va: u64, size: u64) -> usize {
    const { assert!(CP_SB_MULTI_VA_CACHE_LEN == 256) };
    let h = (gpu_va >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (size >> 6).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h ^ (h >> 32)).wrapping_mul(0x94D0_49BB_1331_11EB) >> 56) as usize
}
/// Number of direct-mapped non-contiguous IB/VB `MultiRange` translations cached
/// per channel (`check_cache_generation` clears on buffer cache removal).
const MULTI_VA_CACHE_LEN: usize = 512;
/// Number of 4-way associative 256 KiB-granule compact sets kept for VB
/// lookups (`1024 * 4 = 4096` entries = `128 KiB`, heap-allocated, zero `Arc` churn).
const VB_REGION_HASH_SETS: usize = 1024;
/// Associativity of [`BufferManager::vb_region_hash`].
const VB_REGION_HASH_WAYS: usize = 4;
/// Log2 granule size (`256 KiB`) for [`BufferManager::vb_region_hash`].
const VB_REGION_HASH_SHIFT: u32 = 18;
/// Maximum 256 KiB granules pre-populated into [`BufferManager::vb_region_hash`]
/// on a `ContiguousRegionCache` hit, insert, or extend (`8 * 256 KiB = 2 MiB`).
const VB_REGION_HASH_MAX_FILL: u64 = 8;

#[inline]
const fn vb_region_hash_set(gpu_va: u64) -> usize {
    const { assert!(VB_REGION_HASH_SETS == 1024) };
    (((gpu_va >> VB_REGION_HASH_SHIFT).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 54) as usize
}

/// Number of 4-way associative 128 KiB-granule compact sets kept for IB
/// lookups (`1024 * 4 = 4096` entries = `128 KiB`, heap-allocated, zero `Arc` churn).
const IB_REGION_HASH_SETS: usize = 1024;
/// Associativity of [`BufferManager::ib_region_hash`].
const IB_REGION_HASH_WAYS: usize = 4;
/// Log2 granule size (`128 KiB`) for [`BufferManager::ib_region_hash`].
const IB_REGION_HASH_SHIFT: u32 = 17;
/// Maximum 128 KiB granules pre-populated into [`BufferManager::ib_region_hash`]
/// on a `ContiguousRegionCache` hit, insert, or extend (`8 * 128 KiB = 1 MiB`).
const IB_REGION_HASH_MAX_FILL: u64 = 8;

#[inline]
const fn ib_region_hash_set(gpu_va: u64) -> usize {
    const { assert!(IB_REGION_HASH_SETS == 1024) };
    (((gpu_va >> IB_REGION_HASH_SHIFT).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 54) as usize
}

/// Number of 2-way associative 2 MiB-granule coarse sets kept for multi-MiB
/// IB and VB geometry/vertex arenas (`256 * 2 * 32B = 16 KiB` each, heap-boxed).
const COARSE_REGION_HASH_SETS: usize = 256;
/// Associativity of [`BufferManager::ib_coarse_region_hash`] and
/// [`BufferManager::vb_coarse_region_hash`].
const COARSE_REGION_HASH_WAYS: usize = 2;
/// Log2 granule size (`2 MiB`) for the coarse IB/VB hash tier.
const COARSE_REGION_HASH_SHIFT: u32 = 21;
/// Minimum contiguous pool span (`1 MiB`) eligible for the 2 MiB coarse tier.
const COARSE_REGION_HASH_MIN_SPAN: u64 = 1024 * 1024;
/// Maximum 2 MiB granules populated into the coarse IB/VB hash tier (`16 * 2 MiB = 32 MiB`).
const COARSE_REGION_HASH_MAX_FILL: u64 = 16;

#[inline]
const fn coarse_region_hash_set(gpu_va: u64) -> usize {
    const { assert!(COARSE_REGION_HASH_SETS == 256) };
    (((gpu_va >> COARSE_REGION_HASH_SHIFT).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 56) as usize
}

/// Number of 4-way associative 128 KiB-granule sets kept for compact UBO
/// VA->PA lookups (`1024 * 4 = 4096` entries = `128 KiB`, 128-byte 2-cache-line
/// sets, heap-allocated, zero `Arc` refcount traffic).
const UBO_REGION_HASH_SETS: usize = 1024;
/// Associativity of [`BufferManager::ubo_region_hash`].
const UBO_REGION_HASH_WAYS: usize = 4;
/// Log2 granule size (`128 KiB`) for [`BufferManager::ubo_region_hash`].
const UBO_REGION_HASH_SHIFT: u32 = 17;
/// Maximum contiguous 128 KiB granules populated forward from `gpu_va` into
/// [`BufferManager::ubo_region_hash`] on a `ubo_contiguous_cache` hit (`1 * 128 KiB = 128 KiB`).
const UBO_REGION_HASH_FILL_GRANULES: u64 = 1;
/// Maximum 64 KiB granules pre-populated into the 256-slot direct-mapped
/// `cp_sb_region_hash` (`16 * 64 KiB = 1 MiB`).
const MAX_CP_SB_HASH_FILL_GRANULES: u64 = 16;
/// Sentinel `last_touch_frame` for an untouched [`UboHashEntry`].
const UBO_HASH_UNTOUCHED_FRAME: u32 = u32::MAX;
/// Sentinel `cache_slot` for a [`UboHashEntry`] without a `ContiguousRegionCache` slot.
const UBO_HASH_NO_SLOT: u16 = u16::MAX;

#[inline]
const fn ubo_region_hash_set(gpu_va: u64) -> usize {
    const { assert!(UBO_REGION_HASH_SETS == 1024) };
    (((gpu_va >> UBO_REGION_HASH_SHIFT).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 54) as usize
}

/// Compile-time L2 budget guard: `vb_region_hash` (`128 KiB`) + `ib_region_hash`
/// (`128 KiB`) + `ubo_region_hash` (`128 KiB`) = `384 KiB` total.
const _: () = {
    let entry_bytes = std::mem::size_of::<UboHashEntry>();
    assert!(VB_REGION_HASH_SETS * VB_REGION_HASH_WAYS * entry_bytes == 128 * 1024);
    assert!(IB_REGION_HASH_SETS * IB_REGION_HASH_WAYS * entry_bytes == 128 * 1024);
    assert!(UBO_REGION_HASH_SETS * UBO_REGION_HASH_WAYS * entry_bytes == 128 * 1024);
};

/// Compact 32-byte `Copy` entry in [`BufferManager::ubo_region_hash`].
///
/// Every entry in the table shares [`BufferManager::ubo_region_hash_gen`]
/// (`ubo_epoch`), eliminating per-entry generation comparisons and
/// `Arc<Buffer>` clones during UBO hash lookups and evictions.
#[derive(Clone, Copy)]
struct UboHashEntry {
    va_base: u64,
    va_end: u64,
    pa_base: u64,
    last_touch_frame: u32,
    cache_slot: u16,
}

impl UboHashEntry {
    const CHECK_SIZE: () = assert!(std::mem::size_of::<Self>() == 32);

    const EMPTY: Self = Self {
        va_base: u64::MAX,
        va_end: 0,
        pa_base: 0,
        last_touch_frame: UBO_HASH_UNTOUCHED_FRAME,
        cache_slot: UBO_HASH_NO_SLOT,
    };

    #[inline]
    const fn contains(self, gpu_va: u64, req_end: u64) -> bool {
        gpu_va >= self.va_base && req_end <= self.va_end
    }

    #[inline]
    const fn same_linear(self, va_base: u64, va_end: u64, pa_base: u64) -> bool {
        self.va_end != 0
            && self.va_base.wrapping_sub(va_base) == self.pa_base.wrapping_sub(pa_base)
            && self.va_base <= va_end
            && self.va_end >= va_base
    }
}

/// Inserts or promotes `(va_base, va_end, pa_base)` at MRU way 0 of a `W`-way
/// compact region hash set.
#[inline]
fn insert_ubo_hash_entry<const W: usize>(
    set: &mut [UboHashEntry; W],
    va_base: u64,
    va_end: u64,
    pa_base: u64,
    frame_tag: u32,
    cache_slot: u16,
) {
    let () = UboHashEntry::CHECK_SIZE;
    let entry = UboHashEntry {
        va_base,
        va_end,
        pa_base,
        last_touch_frame: frame_tag,
        cache_slot,
    };
    for (way, cur) in set.iter().enumerate() {
        if cur.same_linear(va_base, va_end, pa_base) {
            if way != 0 {
                set[..=way].rotate_right(1);
            }
            set[0] = entry;
            return;
        }
    }
    set.rotate_right(1);
    set[0] = entry;
}

/// Pre-populates up to `MAX_FILL` granules of width `1 << SHIFT` anchored
/// around `focus_va` into a compact `S`-set `W`-way hash table from a
/// `ContiguousRegionCache` entry.
#[inline]
fn fill_compact_hash_from_cache<
    const N: usize,
    const S: usize,
    const W: usize,
    const SHIFT: u32,
    const MAX_FILL: u64,
>(
    table: &mut [[UboHashEntry; W]; S],
    set_fn: fn(u64) -> usize,
    cache: &ContiguousRegionCache<N>,
    slot_idx: usize,
    focus_va: u64,
    frame_tag: u32,
) {
    let meta = cache.hot_meta[slot_idx];
    let (va_base, va_end, pa_base) = (meta.va_base, meta.va_end, meta.pa_base);
    if va_end <= va_base {
        return;
    }
    let slot_u16 = u16::try_from(slot_idx).unwrap_or(UBO_HASH_NO_SLOT);
    let first_granule = va_base >> SHIFT;
    let last_granule = (va_end - 1) >> SHIFT;
    let total = last_granule.saturating_sub(first_granule) + 1;
    let (start_granule, count) = if total <= MAX_FILL {
        (first_granule, total)
    } else {
        let focus_granule = (focus_va >> SHIFT).clamp(first_granule, last_granule);
        let max_start = last_granule + 1 - MAX_FILL;
        let start = focus_granule
            .saturating_sub(MAX_FILL / 4)
            .clamp(first_granule, max_start);
        (start, MAX_FILL)
    };
    for g in 0..count {
        let hset = set_fn((start_granule + g) << SHIFT);
        insert_ubo_hash_entry(
            &mut table[hset],
            va_base,
            va_end,
            pa_base,
            frame_tag,
            slot_u16,
        );
    }
}

/// Populates the 2 MiB coarse hash tier for large (`>= 1 MiB`) IB/VB arenas
/// (up to `16 * 2 MiB = 32 MiB`) so scattered draws across multi-MiB geometry
/// and vertex heaps resolve in O(1) without entering the cold miss tail.
#[inline]
fn fill_coarse_hash_from_cache<const N: usize>(
    table: &mut [[UboHashEntry; COARSE_REGION_HASH_WAYS]; COARSE_REGION_HASH_SETS],
    cache: &ContiguousRegionCache<N>,
    slot_idx: usize,
    focus_va: u64,
    frame_tag: u32,
) {
    let meta = cache.hot_meta[slot_idx];
    if meta.va_end.saturating_sub(meta.va_base) < COARSE_REGION_HASH_MIN_SPAN {
        return;
    }
    fill_compact_hash_from_cache::<
        N,
        COARSE_REGION_HASH_SETS,
        COARSE_REGION_HASH_WAYS,
        COARSE_REGION_HASH_SHIFT,
        COARSE_REGION_HASH_MAX_FILL,
    >(
        table,
        coarse_region_hash_set,
        cache,
        slot_idx,
        focus_va,
        frame_tag,
    );
}

/// Inserts up to [`UBO_REGION_HASH_FILL_GRANULES`] contiguous 128 KiB granules
/// starting at `gpu_va` (clamped to `[va_base, va_end)`) into `table`, keeping
/// streaming UBO rings hot without thrashing unrelated hash sets.
#[inline]
fn fill_ubo_hash_window(
    table: &mut [[UboHashEntry; UBO_REGION_HASH_WAYS]; UBO_REGION_HASH_SETS],
    va_base: u64,
    va_end: u64,
    pa_base: u64,
    gpu_va: u64,
    frame_tag: u32,
    slot_u16: u16,
) {
    if va_end <= va_base {
        return;
    }
    let first_granule = va_base >> UBO_REGION_HASH_SHIFT;
    let last_granule = (va_end - 1) >> UBO_REGION_HASH_SHIFT;
    let start_granule = (gpu_va >> UBO_REGION_HASH_SHIFT).clamp(first_granule, last_granule);
    let end_granule = start_granule
        .saturating_add(UBO_REGION_HASH_FILL_GRANULES - 1)
        .min(last_granule);
    for g in start_granule..=end_granule {
        let hset = ubo_region_hash_set(g << UBO_REGION_HASH_SHIFT);
        insert_ubo_hash_entry(
            &mut table[hset],
            va_base,
            va_end,
            pa_base,
            frame_tag,
            slot_u16,
        );
    }
}

/// Looks up `[gpu_va, req_end)` in a compact `W`-way hash set, promoting hits
/// to way 0 and returning `(pa, va_base, pa_base, va_end, cache_slot, need_touch)`.
#[inline]
fn lookup_compact_hash_set<const W: usize>(
    set: &mut [UboHashEntry; W],
    gpu_va: u64,
    req_end: u64,
    frame_tag: u32,
) -> Option<(u64, u64, u64, u64, usize, bool)> {
    let hit_way = set
        .iter()
        .position(|entry| entry.contains(gpu_va, req_end))?;
    if hit_way == 1 {
        set.swap(0, 1);
    } else if hit_way > 1 {
        set[..=hit_way].rotate_right(1);
    }
    let e = &mut set[0];
    let pa = e.pa_base + (gpu_va - e.va_base);
    let e_va = e.va_base;
    let e_pa = e.pa_base;
    let e_end = e.va_end;
    let cslot = usize::from(e.cache_slot);
    let need_touch = e.last_touch_frame != frame_tag;
    if need_touch {
        e.last_touch_frame = frame_tag;
    }
    Some((pa, e_va, e_pa, e_end, cslot, need_touch))
}

/// Internal payload for [`IbL0Binding`].
#[derive(Clone)]
enum IbL0Kind {
    Contiguous {
        pa: u64,
        bind_size: u64,
    },
    Multi {
        entry: Arc<MultiPoolEntry>,
        rel_off: u64,
        direct_take: u64,
        covered_size: u64,
    },
}

/// Resolved index-buffer binding cached in `StateUpdater`'s L0 IB cache,
/// covering both contiguous physical spans and non-contiguous virtual
/// `MultiPoolEntry` slabs.
#[derive(Clone)]
pub(crate) struct IbL0Binding(IbL0Kind);

impl IbL0Binding {
    /// Returns `true` when this cached binding covers a draw requesting
    /// `(size, max_limit)`.
    #[inline]
    #[must_use]
    pub(crate) const fn covers(&self, size: u64, max_limit: u64) -> bool {
        match self.0 {
            IbL0Kind::Contiguous { bind_size, .. } => {
                size != 0 && size <= bind_size && bind_size <= max_limit
            }
            IbL0Kind::Multi {
                rel_off,
                covered_size,
                ..
            } => {
                size != 0
                    && ((rel_off == 0 && size <= covered_size)
                        || (rel_off != 0 && size == covered_size))
            }
        }
    }

    /// Covered byte size reported back to `IndexBufferSource`.
    #[inline]
    #[must_use]
    pub(crate) const fn covered_size(&self) -> u64 {
        match self.0 {
            IbL0Kind::Contiguous { bind_size, .. } => bind_size,
            IbL0Kind::Multi { covered_size, .. } => covered_size,
        }
    }
}

const VB_HINT_SRC_SLOT_POOL: u8 = 0;
const VB_HINT_SRC_HASH: u8 = 1;
const VB_HINT_SRC_SHARED_POOL: u8 = 2;
const VB_HINT_SRC_COLD_CACHE: u8 = 3;
const VB_HINT_SRC_COVERING: u8 = 4;

/// Result of a single VB region-cache probe returned by
/// [`BufferManager::probe_vb_region_cached_slot`] and consumed by
/// [`BufferManager::set_vertex_buffer_fast_with_hint`] so large VB changes
/// probe the VB region pools/hash tables once instead of twice.
#[derive(Clone, Copy)]
pub(crate) struct VbCachedRegionHint {
    pa: u64,
    va_base: u64,
    va_end: u64,
    pa_base: u64,
    cache_slot: u16,
    src: u8,
    pool_cache_gen: u64,
    need_touch: bool,
}

/// Number of MRU enclosing non-contiguous `MultiRange` index-buffer pools
/// kept inline on [`BufferManager`] so sub-offset / varying-size slices inside
/// virtual IB pools resolve in O(1) without PTE walks or `BufferCache` locks.
const IB_MULTI_POOL_WAYS: usize = 32;
/// Number of direct-mapped 64 KiB-granule virtual IB pool entries kept behind
/// [`BufferManager::ib_multi_pools`] (64 MiB VA coverage) so >32 active virtual
/// IB pools stay hot.
const IB_MULTI_HASH_LEN: usize = 1024;

#[inline]
const fn ib_multi_hash_slot(gpu_va: u64) -> usize {
    const { assert!(IB_MULTI_HASH_LEN == 1024) };
    (((gpu_va >> 16).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 54) as usize
}
/// Alignment (`256 KiB`), default span (`512 KiB`), and exponential growth cap
/// (`32 MiB`) for caching non-contiguous virtual IB slabs so sub-mesh offsets
/// and growing `first_index` arenas hit `ib_multi_hash` in O(1) without
/// repeated PTE walks or `BufferCache` locks.
const IB_MULTI_SLAB_ALIGN: u64 = 256 * 1024;
const IB_MULTI_SLAB_MAX: u64 = 512 * 1024;
const IB_MULTI_GROW_MAX: u64 = 32 * 1024 * 1024;
/// Maximum number of 64 KiB granules populated into `ib_multi_hash` from a
/// single non-contiguous virtual IB slab (`64 * 64 KiB = 4 MiB`).
const MAX_MULTI_HASH_FILL_GRANULES: u64 = 64;
/// Number of direct-mapped negative-cache entries for unmapped GPU VA lookups
/// (keyed on `remap_gen`).
const UNMAPPED_VA_CACHE_LEN: usize = 64;
/// Number of MRU enclosing unmapped GPU VA spans `(va_base, va_end, remap_gen)`
/// for sub-range offset advances inside unmapped virtual pools.
const UNMAPPED_VA_SPAN_WAYS: usize = 4;

#[inline]
const fn unmapped_va_slot(gpu_va: u64, size: u64) -> usize {
    const { assert!(UNMAPPED_VA_CACHE_LEN == 64) };
    (((gpu_va >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (size >> 6).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        >> 58) as usize
}

/// Returns `true` when `range` is already the exact single contiguous range
/// `(pa, size)`, avoiding temporary [`MultiRange`] construction on hits.
#[inline]
fn is_single_range(range: &MultiRange, pa: u64, size: u64) -> bool {
    if range.count() != 1 {
        return false;
    }
    let sub = range.get_sub_range(0);
    sub.address() == pa && sub.size() == size
}

/// Allocates a fixed-size boxed array directly on the heap without placing a
/// large temporary array on the caller's stack.
fn boxed_array<T, const N: usize>(mut init: impl FnMut() -> T) -> Box<[T; N]> {
    let mut v = Vec::with_capacity(N);
    for _ in 0..N {
        v.push(init());
    }
    let Ok(boxed) = v.into_boxed_slice().try_into() else {
        unreachable!("Vec initialized with exact length N");
    };
    boxed
}

/// Trims trailing `PTE_UNMAPPED` sub-ranges from `range`, matching
/// `BufferCache::translate_and_create_multi_buffers`.
#[inline]
fn trim_trailing_unmapped(range: MultiRange, fallback_size: u64) -> MultiRange {
    if range.count() <= 1 {
        return range;
    }
    let mut mapped_len = range.count();
    while mapped_len > 0 && range.get_sub_range(mapped_len - 1).address() == PTE_UNMAPPED {
        mapped_len -= 1;
    }
    if mapped_len == 0 {
        return MultiRange::single(PTE_UNMAPPED, fallback_size);
    }
    if mapped_len == range.count() {
        return range;
    }
    if mapped_len == 1 {
        let sub = range.get_sub_range(0);
        MultiRange::single(sub.address(), sub.size())
    } else {
        let mut subs = Vec::with_capacity(mapped_len);
        for i in 0..mapped_len {
            subs.push(range.get_sub_range(i));
        }
        MultiRange::new(subs)
    }
}

/// Maximum internal sparse hole (`256 KiB`) spanned past `min_size` when
/// expanding a growing virtual IB arena after `get_mapped_size` stops early.
const IB_MULTI_SPARSE_HOLE_MAX: u64 = 256 * 1024;

/// Probes `[cand_start, cand_start + target)` after `get_mapped_size` hit an
/// unmapped page before `min_size`, returning `(win_size, trimmed_slab_range)`.
///
/// Always includes all of `[0, min_size)`. Beyond `min_size`, absorbs any
/// contiguous trailing unmapped tail (stopping before unrelated mapped pages so
/// zero extra buffers are created) and, when `allow_sparse_holes` is set and
/// `[0, min_size)` itself contains an internal sparse hole, extends through
/// growing sparse virtual IB tiles separated by holes up to
/// [`IB_MULTI_SPARSE_HOLE_MAX`].
fn probe_unmap_stopped_ib_slab(
    memory_manager: &MemoryManager,
    cand_start: u64,
    min_size: u64,
    target: u64,
    allow_sparse_holes: bool,
) -> (u64, MultiRange) {
    let raw = memory_manager.get_physical_regions(cand_start, target);
    let mut pos = 0u64;
    let mut seen_unmapped_in_min = false;
    let mut had_internal_hole_in_min = false;
    let mut in_hole = false;
    let mut pending_hole_bytes = 0u64;
    for r in raw.ranges() {
        let r_size = r.size();
        if pos < min_size {
            if r.is_unmapped() {
                seen_unmapped_in_min = true;
                in_hole = true;
                pending_hole_bytes = pending_hole_bytes.saturating_add(r_size);
            } else {
                if seen_unmapped_in_min {
                    had_internal_hole_in_min = true;
                }
                in_hole = false;
                pending_hole_bytes = 0;
            }
            pos += r_size;
            continue;
        }
        if r.is_unmapped() {
            in_hole = true;
            pending_hole_bytes = pending_hole_bytes.saturating_add(r_size);
            pos += r_size;
        } else if in_hole {
            if allow_sparse_holes
                && had_internal_hole_in_min
                && pending_hole_bytes <= IB_MULTI_SPARSE_HOLE_MAX
            {
                in_hole = false;
                pending_hole_bytes = 0;
                pos += r_size;
            } else {
                break;
            }
        } else {
            pos += r_size;
        }
    }
    let win_size = pos.clamp(min_size, target);
    let window_raw = if win_size < target {
        raw.slice(0, win_size)
    } else {
        raw
    };
    let trimmed = trim_trailing_unmapped(window_raw, win_size);
    (win_size, trimmed)
}

/// Enclosing non-contiguous GPU-VA -> [`MultiRange`] entry for virtual IB pools,
/// paired with a lazily cached enclosing host [`MultiRangeBuffer`] and atomic
/// clean-sync stamps so repeated sub-mesh slices resolve in O(1) without
/// `Vec<MemoryRange>` or `Box<CachedMultiSlot>` allocations.
struct MultiPoolEntry {
    gpu_va: u64,
    req_end: u64,
    mapped_size: u64,
    remap_gen: u64,
    cache_gen: u64,
    range: MultiRange,
    enclosing_mb: OnceLock<(Arc<MultiRangeBuffer>, u64)>,
    sync_seq: AtomicI32,
    kind_fdg: AtomicU64,
    mod_seq: AtomicI32,
    virtual_mod_seq: AtomicI32,
    last_touched_frame: AtomicU64,
}

impl MultiPoolEntry {
    /// Clones only the GPU-VA -> CPU-PA `MultiRange` metadata while dropping
    /// any cached host [`MultiRangeBuffer`] handle (`cache_gen = NO_CACHE_GEN`),
    /// allowing VA->PA translations to survive `BufferCache::removal_generation`.
    #[inline]
    fn without_host_buf(&self) -> Self {
        Self {
            gpu_va: self.gpu_va,
            req_end: self.req_end,
            mapped_size: self.mapped_size,
            remap_gen: self.remap_gen,
            cache_gen: NO_CACHE_GEN,
            range: self.range.clone(),
            enclosing_mb: OnceLock::new(),
            sync_seq: AtomicI32::new(i32::MIN),
            kind_fdg: AtomicU64::new(u64::MAX),
            mod_seq: AtomicI32::new(i32::MIN),
            virtual_mod_seq: AtomicI32::new(i32::MIN),
            last_touched_frame: AtomicU64::new(u64::MAX),
        }
    }
}

/// Classifies `[offset, offset + req_size)` inside a trailing-trimmed
/// [`MultiRange`] (`mapped_size == src.total_size()`) without allocating.
#[derive(Clone, Copy)]
enum MultiSliceKind {
    /// Completely outside `mapped_size` or inside a single unmapped hole.
    Unmapped,
    /// Completely contained inside a single contiguous mapped sub-range `(pa, len)`.
    SingleMapped(u64, u64),
    /// Spans 2+ sub-ranges within `[0, mapped_size)` with clamped length `take`.
    Multi(u64),
}

#[inline]
fn classify_multi_slice(
    src: &MultiRange,
    mapped_size: u64,
    offset: u64,
    req_size: u64,
) -> MultiSliceKind {
    if offset >= mapped_size {
        return MultiSliceKind::Unmapped;
    }
    let take = req_size.min(mapped_size - offset);
    if take == 0 {
        return MultiSliceKind::Unmapped;
    }
    let mut rem_off = offset;
    for r in src.ranges() {
        let r_size = r.size();
        if rem_off >= r_size {
            rem_off -= r_size;
            continue;
        }
        if rem_off + take <= r_size {
            return if r.is_unmapped() {
                MultiSliceKind::Unmapped
            } else {
                MultiSliceKind::SingleMapped(r.address() + rem_off, take)
            };
        }
        return MultiSliceKind::Multi(take);
    }
    MultiSliceKind::Unmapped
}

/// Slices `[offset, offset + req_size)` from a cached trailing-trimmed
/// [`MultiRange`] (`mapped_size == src.total_size()`), returning a single
/// contiguous [`MultiRange`] with zero heap allocation when the slice lies
/// within one sub-range, and trimming trailing `PTE_UNMAPPED` holes identically
/// to `BufferCache::translate_and_create_multi_buffers`.
#[inline]
fn slice_multi_range_trimmed(
    src: &MultiRange,
    mapped_size: u64,
    offset: u64,
    req_size: u64,
) -> MultiRange {
    if offset >= mapped_size {
        return MultiRange::single(PTE_UNMAPPED, req_size);
    }
    let take = req_size.min(mapped_size - offset);
    if offset == 0 && take == mapped_size {
        return src.clone();
    }
    let mut rem_off = offset;
    for r in src.ranges() {
        let r_size = r.size();
        if rem_off >= r_size {
            rem_off -= r_size;
            continue;
        }
        if rem_off + take <= r_size {
            return if r.is_unmapped() {
                MultiRange::single(PTE_UNMAPPED, req_size)
            } else {
                MultiRange::single(r.address() + rem_off, take)
            };
        }
        break;
    }
    let sliced = src.slice(offset, take);
    if sliced.count() > 1 {
        let mut mapped_len = sliced.count();
        while mapped_len > 0 && sliced.get_sub_range(mapped_len - 1).address() == PTE_UNMAPPED {
            mapped_len -= 1;
        }
        if mapped_len == 0 {
            return MultiRange::single(PTE_UNMAPPED, req_size);
        }
        if mapped_len < sliced.count() {
            return if mapped_len == 1 {
                let sub = sliced.get_sub_range(0);
                MultiRange::single(sub.address(), sub.size())
            } else {
                let mut subs = Vec::with_capacity(mapped_len);
                for i in 0..mapped_len {
                    subs.push(sliced.get_sub_range(i));
                }
                MultiRange::new(subs)
            };
        }
    }
    sliced
}
/// Number of MRU enclosing compute storage-buffer pool entries kept inline on
/// [`BufferManager`].
const CP_SB_ENCLOSING_POOL_WAYS: usize = 32;
/// Minimum physical [`Buffer`] size (`256 KiB`) eligible for speculative
/// forward/backward lookahead on initial `ubo_contiguous_cache` insertion
/// (leaves smaller streaming/test rings on adaptive tail extension).
const UBO_INSERT_LOOKAHEAD_MIN_BUF: u64 = 256 * 1024;
/// Maximum forward lookahead (`8 MiB`) performed on initial
/// `ubo_contiguous_cache` insertion for large uniform arenas.
const UBO_INSERT_LOOKAHEAD_MAX: u64 = 8 * 1024 * 1024;
/// Number of shared MRU enclosing graphics-UBO pool entries kept inline on
/// [`BufferManager`] behind the per-`(stage, slot)` 1-entry `gp_ubo_pools`
/// (`16 * 40 B = 640 B`).
const GP_UBO_SHARED_POOL_WAYS: usize = 16;
/// GPU / physical buffer alignment page size (`4 KiB`).
const CONTIGUOUS_PAGE_SIZE: u64 = 0x1000;
const CONTIGUOUS_PAGE_MASK: u64 = CONTIGUOUS_PAGE_SIZE - 1;
/// Upper bound of the 40-bit guest GPU virtual address space.
const CONTIGUOUS_GPU_VA_LIMIT: u64 = 1u64 << 40;
/// Cap on speculative forward page-table verification per tail extension
/// (`16 MiB`), further bounded by the backing [`Buffer::end_address`].
const CONTIGUOUS_MAX_LOOKAHEAD: u64 = 16 * 1024 * 1024;
/// Minimum physical [`Buffer`] size (`64 KiB`, one NVN memory-pool granule)
/// required before `ib_contiguous_cache` / `vb_contiguous_cache` speculatively
/// verifies enclosing pool pages on initial insertion.
const IB_INSERT_LOOKAHEAD_MIN_BUF: u64 = 64 * 1024;
/// Maximum forward lookahead (`8 MiB`) performed on initial
/// `ib_contiguous_cache` / `vb_contiguous_cache` insertion for large geometry pools.
const IB_INSERT_LOOKAHEAD_MAX: u64 = 8 * 1024 * 1024;
/// Reduced forward lookahead (`2 MiB`) when `ib_contiguous_cache` is actively
/// evicting so thrashing geometry workloads avoid unnecessary page-table walks.
const IB_INSERT_LOOKAHEAD_EVICTING_MAX: u64 = 2 * 1024 * 1024;
/// Minimum `ib_contiguous_cache.evictions` before shrinking IB forward lookahead
/// from `8 MiB` (`IB_INSERT_LOOKAHEAD_MAX`) to `2 MiB` (`IB_INSERT_LOOKAHEAD_EVICTING_MAX`).
const IB_LOOKAHEAD_EVICTION_THRESHOLD: u32 = 32;
/// Maximum sub-range `bind_size` expansion (`256 KiB`) for a granular IB arena
/// that is not whole-buffer-clean but whose `[pa, pa + cand)` pages are all
/// verified clean and non-volatile.
const IB_GRANULAR_CLEAN_EXPAND_MAX: u64 = 256 * 1024;

/// Computes the safe expanded index-buffer `bind_size` inside a verified
/// contiguous pool ending at `pool_va_end`, clamped to `clamped_limit` and
/// `buf.end_address()`.
///
/// - When `buf.is_whole_buffer_clean_fast()` is `true`, always expands up to
///   `min(pool_va_end - gpu_va, clamped_limit, buf.end_address() - pa)` in O(1)
///   so static clean IB arenas expand on their very first draw.
/// - Otherwise, when `(allow_granular_scan || !buf.has_volatile_pages()) && buf.is_granular()`
///   is `true`, expands up to `min(max_expand, IB_GRANULAR_CLEAN_EXPAND_MAX)`
///   iff `buf.is_range_granular_clean_fast(pa, cand)` confirms every 4 KiB
///   page overlapping `[pa, pa + cand)` is clean and non-volatile.
#[inline]
fn expand_clean_ib_bind_size(
    buf: Option<&Buffer>,
    gpu_va: u64,
    pa: u64,
    size: u64,
    pool_va_end: u64,
    clamped_limit: u64,
    allow_granular_scan: bool,
) -> u64 {
    if clamped_limit <= size {
        return size;
    }
    let Some(b) = buf else {
        return size;
    };
    let pool_avail = pool_va_end.saturating_sub(gpu_va);
    let buf_avail = b.end_address().saturating_sub(pa);
    let max_expand = pool_avail.min(clamped_limit).min(buf_avail);
    if max_expand <= size {
        return size;
    }
    if b.is_whole_buffer_clean_fast() {
        return max_expand;
    }
    if (allow_granular_scan || !b.has_volatile_pages()) && b.is_granular() {
        let cand = max_expand.min(IB_GRANULAR_CLEAN_EXPAND_MAX);
        if cand > size && b.is_range_granular_clean_fast(pa, cand) {
            return cand;
        }
    }
    size
}
/// Maximum single backward lookahead (`2 MiB`) performed on initial insertion
/// when the preceding page-table probe confirms linearity.
const INSERT_BACKWARD_LOOKAHEAD_MAX: u64 = 2 * 1024 * 1024;
/// Number of MRU enclosing index-buffer pool entries kept inline on
/// [`BufferManager`].
const IB_ENCLOSING_POOL_WAYS: usize = 16;
/// Number of shared MRU enclosing vertex-buffer pool entries kept inline on
/// [`BufferManager`] behind the per-slot 1-entry `vertex_buffers_pool`.
const VB_SHARED_POOL_WAYS: usize = 16;

/// Compact 40-byte zero-`Arc` `Copy` enclosing contiguous GPU-VA -> CPU-PA
/// pool span for IB, VB, and UBO pool arrays.
///
/// Every entry in an IB, VB, or UBO pool array shares its domain's
/// `*_region_hash_gen` (`ib_epoch` / `vb_epoch` / `ubo_epoch`), eliminating
/// per-entry `remap_gen` fields and `Option<Arc<Buffer>>` refcount churn.
#[derive(Clone, Copy)]
struct CompactPool {
    va_base: u64,
    va_end: u64,
    pa_base: u64,
    cache_gen: u64,
    last_touch_frame: u32,
    cache_slot: u16,
}

impl CompactPool {
    const CHECK_SIZE: () = assert!(std::mem::size_of::<Self>() == 40);

    const EMPTY: Self = Self {
        va_base: u64::MAX,
        va_end: 0,
        pa_base: 0,
        cache_gen: NO_CACHE_GEN,
        last_touch_frame: UBO_HASH_UNTOUCHED_FRAME,
        cache_slot: UBO_HASH_NO_SLOT,
    };

    #[inline]
    const fn clear(&mut self) {
        *self = Self::EMPTY;
    }

    /// Clears `cache_gen` unless already verified for `keep_cache_gen`,
    /// preserving VA->PA metadata across buffer-cache removals.
    #[inline]
    const fn drop_buf_except(&mut self, keep_cache_gen: u64) {
        if self.cache_gen != keep_cache_gen {
            self.cache_gen = NO_CACHE_GEN;
            self.last_touch_frame = UBO_HASH_UNTOUCHED_FRAME;
        }
    }

    /// Checks VA->PA containment (caller guarantees domain epoch matches).
    #[inline]
    const fn contains_va(&self, gpu_va: u64, req_end: u64) -> bool {
        gpu_va >= self.va_base && req_end <= self.va_end
    }

    /// Checks linear VA->PA equivalence (caller guarantees domain epoch matches).
    #[inline]
    const fn same_linear_va(&self, va_base: u64, va_end: u64, pa_base: u64) -> bool {
        self.va_end != 0
            && self.va_base.wrapping_sub(va_base) == self.pa_base.wrapping_sub(pa_base)
            && self.va_base <= va_end
            && self.va_end >= va_base
    }

    /// Refreshes this pool's backing buffer stamp for `cache_gen` when `buf`
    /// covers the full physical span `[pa_base, pa_base + (va_end - va_base))`.
    #[inline]
    fn refresh_buf(&mut self, buf: &Buffer, cache_gen: u64, frame_tag: u32) {
        let span_len = self.va_end.saturating_sub(self.va_base);
        if !buf.fully_contains(self.pa_base, span_len) {
            self.cache_gen = NO_CACHE_GEN;
            self.last_touch_frame = UBO_HASH_UNTOUCHED_FRAME;
            return;
        }
        self.cache_gen = cache_gen;
        self.last_touch_frame = frame_tag;
    }

    /// Updates span metadata from `cache[idx]` with zero `Arc` traffic.
    #[inline]
    fn set_meta_from_cache<const N: usize>(
        &mut self,
        cache: &ContiguousRegionCache<N>,
        idx: usize,
    ) {
        let () = Self::CHECK_SIZE;
        let meta = cache.hot_meta[idx];
        let frame = cache.last_touch_frame[idx];
        self.va_base = meta.va_base;
        self.va_end = meta.va_end;
        self.pa_base = meta.pa_base;
        self.cache_gen = meta.buf_gen;
        self.last_touch_frame = if frame == u64::MAX {
            UBO_HASH_UNTOUCHED_FRAME
        } else {
            (frame & 0x7FFF_FFFF) as u32
        };
        self.cache_slot = u16::try_from(idx).unwrap_or(UBO_HASH_NO_SLOT);
    }

    /// Updates span metadata directly with zero `Arc` traffic.
    #[inline]
    const fn set_meta_raw(
        &mut self,
        va_base: u64,
        va_end: u64,
        pa_base: u64,
        cache_gen: u64,
        last_touch_frame: u32,
    ) {
        self.set_meta_raw_with_slot(
            va_base,
            va_end,
            pa_base,
            cache_gen,
            last_touch_frame,
            UBO_HASH_NO_SLOT,
        );
    }

    /// Updates span metadata directly while preserving `cache_slot` without
    /// touching `ContiguousRegionCache::hot_meta[cache_slot]`.
    #[inline]
    const fn set_meta_raw_with_slot(
        &mut self,
        va_base: u64,
        va_end: u64,
        pa_base: u64,
        cache_gen: u64,
        last_touch_frame: u32,
        cache_slot: u16,
    ) {
        self.va_base = va_base;
        self.va_end = va_end;
        self.pa_base = pa_base;
        self.cache_gen = cache_gen;
        self.last_touch_frame = last_touch_frame;
        self.cache_slot = cache_slot;
    }

    /// Copies span metadata from `other` with zero `Arc` traffic.
    #[inline]
    const fn set_meta_from_pool(&mut self, other: &Self) {
        *self = *other;
    }
}

/// Cached enclosing contiguous GPU-VA -> CPU-PA pool span for compute storage
/// buffers, populated from [`ContiguousRegionCache`].
///
/// Owns its covering `Option<Arc<Buffer>>` directly so CLOCK evictions in
/// `cp_sb_contiguous_cache` never invalidate `seed_cp_sb_slot_from_last_hit`.
#[derive(Clone)]
struct EnclosingPool {
    va_base: u64,
    va_end: u64,
    pa_base: u64,
    remap_gen: u64,
    cache_gen: u64,
    last_touch_frame: u64,
    cache_slot: u16,
    buf: Option<Arc<Buffer>>,
}

impl EnclosingPool {
    const EMPTY: Self = Self {
        va_base: 0,
        va_end: 0,
        pa_base: 0,
        remap_gen: u64::MAX,
        cache_gen: NO_CACHE_GEN,
        last_touch_frame: u64::MAX,
        cache_slot: UBO_HASH_NO_SLOT,
        buf: None,
    };

    /// Drops the cached `Arc<Buffer>` unless verified for `keep_cache_gen`,
    /// preserving verified VA->PA region metadata across `removal_generation`.
    #[inline]
    fn drop_buf_except(&mut self, keep_cache_gen: u64) {
        if self.cache_gen != keep_cache_gen {
            self.cache_gen = NO_CACHE_GEN;
            self.last_touch_frame = u64::MAX;
            self.buf = None;
        }
    }

    #[inline]
    const fn contains(&self, gpu_va: u64, req_end: u64, remap_gen: u64, cache_gen: u64) -> bool {
        self.remap_gen == remap_gen
            && self.cache_gen == cache_gen
            && gpu_va >= self.va_base
            && req_end <= self.va_end
    }

    /// Checks VA->PA containment regardless of `cache_gen` (caller refreshes
    /// the backing buffer if `self.cache_gen != cache_gen`).
    #[inline]
    const fn contains_va(&self, gpu_va: u64, req_end: u64, remap_gen: u64) -> bool {
        self.remap_gen == remap_gen && gpu_va >= self.va_base && req_end <= self.va_end
    }

    #[inline]
    const fn same_linear_va(
        &self,
        va_base: u64,
        va_end: u64,
        pa_base: u64,
        remap_gen: u64,
    ) -> bool {
        self.remap_gen == remap_gen
            && self.va_end != 0
            && self.va_base.wrapping_sub(va_base) == self.pa_base.wrapping_sub(pa_base)
            && self.va_base <= va_end
            && self.va_end >= va_base
    }

    /// Refreshes this pool's backing [`Arc<Buffer>`] for `cache_gen` when `buf`
    /// covers the full physical span `[pa_base, pa_base + (va_end - va_base))`.
    /// Returns `false` if `buf` no longer covers the full coalesced span.
    #[inline]
    fn refresh_buf(&mut self, buf: &Arc<Buffer>, cache_gen: u64, cur_frame: u64) -> bool {
        let span_len = self.va_end.saturating_sub(self.va_base);
        if !buf.fully_contains(self.pa_base, span_len) {
            self.cache_gen = NO_CACHE_GEN;
            self.last_touch_frame = u64::MAX;
            self.buf = None;
            return false;
        }
        self.cache_gen = cache_gen;
        self.last_touch_frame = cur_frame;
        if !self.buf.as_ref().is_some_and(|b| Arc::ptr_eq(b, buf)) {
            self.buf = Some(Arc::clone(buf));
        }
        true
    }

    /// Returns the cached backing [`Arc<Buffer>`] only when verified for `cache_gen`.
    #[inline]
    fn buf_for_gen(&self, cache_gen: u64) -> Option<&Arc<Buffer>> {
        (self.cache_gen == cache_gen)
            .then_some(self.buf.as_ref())
            .flatten()
    }

    #[inline]
    fn translate(&mut self, gpu_va: u64, cur_frame: u64) -> u64 {
        if self.last_touch_frame != cur_frame {
            self.last_touch_frame = cur_frame;
            if let Some(ref buf) = self.buf {
                buf.touch_used_frame(cur_frame);
            }
        }
        self.pa_base + (gpu_va - self.va_base)
    }

    #[inline]
    fn set_from_cache<const N: usize>(&mut self, cache: &ContiguousRegionCache<N>, idx: usize) {
        let meta = cache.hot_meta[idx];
        self.va_base = meta.va_base;
        self.va_end = meta.va_end;
        self.pa_base = meta.pa_base;
        self.remap_gen = cache.remap_gen;
        self.cache_gen = meta.buf_gen;
        self.last_touch_frame = cache.last_touch_frame[idx];
        self.cache_slot = u16::try_from(idx).unwrap_or(UBO_HASH_NO_SLOT);
        let same_buf = match (&self.buf, &cache.buffers[idx]) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if !same_buf {
            self.buf = cache.buffers[idx].clone();
        }
    }
}

/// Number of 4-way associative 64 KiB-bucket VA -> slot hint sets kept on
/// [`ContiguousRegionCache`] (`1024 * 4 * 2 B = 8 KiB`, 8B/set, heap-allocated).
const VA_HINT_SETS: usize = 1024;
/// Associativity of [`ContiguousRegionCache::va_hint`].
const VA_HINT_WAYS: usize = 4;
/// Log2 bucket size (`64 KiB`) for [`ContiguousRegionCache::va_hint`].
const VA_HINT_SHIFT: u32 = 16;
/// Maximum 64 KiB buckets stamped into `va_hint` on a single insert/extend
/// (`start..start + 15` plus `last_bucket`, capping writes at 16;
/// spans `>= CONTIGUOUS_LARGE_SLOT_MIN_BYTES` are also tracked in `large_slots`).
const VA_HINT_MAX_BUCKETS: u64 = 16;
/// Minimum verified span size (`1 MiB`) tracked in [`ContiguousRegionCache::large_slots`],
/// closing the `1..2 MiB` linear-scan dead zone past the 16-bucket `va_hint` cap.
const CONTIGUOUS_LARGE_SLOT_MIN_BYTES: u64 = 1024 * 1024;
/// Capacity of [`ContiguousRegionCache::large_slots`].
const CONTIGUOUS_LARGE_SLOTS_LEN: usize = 32;

const _: () = assert!(VA_HINT_SETS * VA_HINT_WAYS * std::mem::size_of::<u16>() == 8 * 1024);

/// Hot VA->PA and buffer-generation metadata for one [`ContiguousRegionCache`]
/// slot, packed into one 32-byte `#[repr(C)]` entry so lookup, validation, and
/// extension touch 1 cache line instead of 3-4 disjoint heap allocations.
#[repr(C)]
#[derive(Clone, Copy)]
struct ContiguousHotMeta {
    /// Start of the verified contiguous page-aligned GPU VA span.
    va_base: u64,
    /// End of the verified contiguous page-aligned GPU VA span.
    va_end: u64,
    /// Physical address corresponding to `va_base`.
    pa_base: u64,
    /// [`BufferCache::removal_generation`] guarding `buffers[i]`,
    /// `buf_pa_starts[i]`, and `buf_pa_ends[i]`, or [`NO_CACHE_GEN`] when only
    /// VA->PA metadata is live.
    buf_gen: u64,
}

impl ContiguousHotMeta {
    const CHECK_SIZE: () = assert!(std::mem::size_of::<Self>() == 32);

    const EMPTY: Self = Self {
        va_base: 0,
        va_end: 0,
        pa_base: 0,
        buf_gen: NO_CACHE_GEN,
    };
}

/// Outcome of probing a single [`ContiguousRegionCache`] slot for head/tail extension.
enum ExtendOutcome {
    /// Entry did not cover or extend the requested span; keep checking other slots.
    Continue,
    /// Entry overlapped the request's base but hit a non-contiguous page boundary; stop scanning.
    Stop,
    /// Entry extended to cover the request, returning `(pa, slot_idx)`.
    Extended(u64, usize),
}

/// Compact, generation-validated cache of verified contiguous GPU-VA -> CPU-PA
/// mapped regions paired with lazily refreshed physical [`Buffer`] handles.
///
/// VA->PA entries depend solely on `remap_gen` (domain L0 epoch) and survive
/// [`BufferCache::removal_generation`] bumps without re-walking page tables;
/// each slot's cached `Option<Arc<Buffer>>` is independently guarded by
/// `hot_meta[i].buf_gen` and released on `drop_buffers_except` so stale buffer
/// handles can never be returned after a buffer removal or merge.
struct ContiguousRegionCache<const N: usize> {
    /// Packed 32-byte `(va_base, va_end, pa_base, buf_gen)` hot metadata.
    hot_meta: Box<[ContiguousHotMeta; N]>,
    /// Physical start address of `buffers[i]` (`buf.address()`), stored inline
    /// so backward head-extension bounds checks do not dereference `Arc<Buffer>`.
    buf_pa_starts: Box<[u64; N]>,
    /// Physical end address of `buffers[i]` (`buf.end_address()`), stored inline
    /// so tail-extension bounds checks do not dereference `Arc<Buffer>`.
    buf_pa_ends: Box<[u64; N]>,
    /// Last presented frame on which `buffers[i].touch_used_frame` ran.
    last_touch_frame: Box<[u64; N]>,
    /// Backing physical [`Buffer`] covering `[hot_meta[i].pa_base, buf_pa_ends[i])`.
    buffers: Box<[Option<Arc<Buffer>>; N]>,
    /// Domain-local [`MemoryManager::remap_generation`] epoch that all live
    /// VA->PA entries belong to.
    remap_gen: u64,
    /// CLOCK second-chance reference bits for eviction (supports `N <= 2048`).
    ref_mask: [u64; 32],
    /// 4-way associative 64 KiB-bucket VA -> slot index hints (`1024 * 4`) for
    /// O(1) lookup, extension, and coalescing when `N` is large.
    va_hint: Box<[[u16; VA_HINT_WAYS]; VA_HINT_SETS]>,
    /// Bounded list of slots whose verified span is `>= 1 MiB`
    /// (`CONTIGUOUS_LARGE_SLOT_MIN_BYTES`), so O(1) lookups and coalescing
    /// always find multi-MiB arenas even past `va_hint` pre-fill coverage.
    large_slots: [u16; CONTIGUOUS_LARGE_SLOTS_LEN],
    /// Bounding box across all live entries for O(1) out-of-range rejection.
    min_va: u64,
    max_va: u64,
    /// Number of CLOCK evictions since the last `clear()`.
    evictions: u32,
    /// Index of the most recent hit, checked first in O(1).
    last_hit: u16,
    /// Number of populated entries (`0..=N`).
    len: u16,
    /// Number of tombstoned `(0, 0)` holes inside `0..len` available for
    /// immediate O(1) reuse on insertion before growing `len` or evicting.
    tombstone_count: u16,
    /// Next CLOCK eviction hand position (`0..N`).
    cursor: u16,
    /// Number of live entries in `large_slots` (`0..=CONTIGUOUS_LARGE_SLOTS_LEN`).
    large_len: u8,
    #[cfg(test)]
    hits: u64,
    #[cfg(test)]
    extensions: u64,
    #[cfg(test)]
    misses: u64,
}

impl<const N: usize> ContiguousRegionCache<N> {
    const CHECK_N: () = assert!(N > 0 && N <= 2048);

    #[inline]
    const fn va_hint_bucket(va: u64) -> usize {
        const { assert!(VA_HINT_SETS == 1024) };
        (((va >> VA_HINT_SHIFT).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 54) as usize
    }

    fn new() -> Self {
        let () = Self::CHECK_N;
        let () = ContiguousHotMeta::CHECK_SIZE;
        Self {
            hot_meta: boxed_array(|| ContiguousHotMeta::EMPTY),
            buf_pa_starts: boxed_array(|| 0),
            buf_pa_ends: boxed_array(|| 0),
            last_touch_frame: boxed_array(|| u64::MAX),
            buffers: boxed_array(|| None),
            remap_gen: u64::MAX,
            ref_mask: [0; 32],
            va_hint: boxed_array(|| [UBO_HASH_NO_SLOT; VA_HINT_WAYS]),
            large_slots: [UBO_HASH_NO_SLOT; CONTIGUOUS_LARGE_SLOTS_LEN],
            min_va: u64::MAX,
            max_va: 0,
            evictions: 0,
            last_hit: 0,
            len: 0,
            tombstone_count: 0,
            cursor: 0,
            large_len: 0,
            #[cfg(test)]
            hits: 0,
            #[cfg(test)]
            extensions: 0,
            #[cfg(test)]
            misses: 0,
        }
    }

    #[inline]
    fn va_hint_for(&self, va: u64) -> [u16; VA_HINT_WAYS] {
        self.va_hint[Self::va_hint_bucket(va)]
    }

    #[inline]
    fn put_va_hint_bucket(&mut self, bucket: usize, slot_u16: u16) {
        let ways = &mut self.va_hint[bucket];
        if ways[0] == slot_u16 {
            return;
        }
        if ways[1] == slot_u16 {
            ways[1] = ways[0];
            ways[0] = slot_u16;
            return;
        }
        if ways[2] == slot_u16 {
            ways[2] = ways[1];
            ways[1] = ways[0];
            ways[0] = slot_u16;
            return;
        }
        ways[3] = ways[2];
        ways[2] = ways[1];
        ways[1] = ways[0];
        ways[0] = slot_u16;
    }

    #[inline]
    fn note_large_slot(&mut self, slot_u16: u16) {
        let len = usize::from(self.large_len);
        if self.large_slots[..len].contains(&slot_u16) {
            return;
        }
        if len < self.large_slots.len() {
            self.large_slots[len] = slot_u16;
            self.large_len = (len + 1) as u8;
        } else {
            self.large_slots[usize::from(slot_u16) & (self.large_slots.len() - 1)] = slot_u16;
        }
    }

    #[inline]
    fn record_va_hint(&mut self, slot: usize, va_base: u64, va_end: u64) {
        if va_end <= va_base {
            return;
        }
        let slot_u16 = slot as u16;
        let first_bucket = va_base >> VA_HINT_SHIFT;
        let last_bucket = (va_end - 1) >> VA_HINT_SHIFT;
        let total = last_bucket.saturating_sub(first_bucket) + 1;
        if total <= VA_HINT_MAX_BUCKETS {
            for b in 0..total {
                self.put_va_hint_bucket(
                    Self::va_hint_bucket((first_bucket + b) << VA_HINT_SHIFT),
                    slot_u16,
                );
            }
        } else {
            for b in 0..(VA_HINT_MAX_BUCKETS - 1) {
                self.put_va_hint_bucket(
                    Self::va_hint_bucket((first_bucket + b) << VA_HINT_SHIFT),
                    slot_u16,
                );
            }
            self.put_va_hint_bucket(Self::va_hint_bucket(last_bucket << VA_HINT_SHIFT), slot_u16);
        }
        if va_end.saturating_sub(va_base) >= CONTIGUOUS_LARGE_SLOT_MIN_BYTES {
            self.note_large_slot(slot_u16);
        }
    }

    #[inline]
    fn clear_va_hint_bucket(&mut self, bucket: usize, slot_u16: u16) {
        let ways = &mut self.va_hint[bucket];
        for way in ways {
            if *way == slot_u16 {
                *way = UBO_HASH_NO_SLOT;
            }
        }
    }

    #[inline]
    fn clear_va_hint_slot(&mut self, slot: usize, va_base: u64, va_end: u64) {
        if va_end <= va_base {
            return;
        }
        let slot_u16 = slot as u16;
        let first_bucket = va_base >> VA_HINT_SHIFT;
        let last_bucket = (va_end - 1) >> VA_HINT_SHIFT;
        let total = last_bucket.saturating_sub(first_bucket) + 1;
        if total <= VA_HINT_MAX_BUCKETS {
            for b in 0..total {
                self.clear_va_hint_bucket(
                    Self::va_hint_bucket((first_bucket + b) << VA_HINT_SHIFT),
                    slot_u16,
                );
            }
        } else {
            for b in 0..(VA_HINT_MAX_BUCKETS - 1) {
                self.clear_va_hint_bucket(
                    Self::va_hint_bucket((first_bucket + b) << VA_HINT_SHIFT),
                    slot_u16,
                );
            }
            self.clear_va_hint_bucket(Self::va_hint_bucket(last_bucket << VA_HINT_SHIFT), slot_u16);
        }
    }

    #[inline]
    fn set_ref(&mut self, idx: usize) {
        self.ref_mask[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    fn take_ref(&mut self, idx: usize) -> bool {
        let word = &mut self.ref_mask[idx >> 6];
        let bit = 1u64 << (idx & 63);
        let was_set = (*word & bit) != 0;
        *word &= !bit;
        was_set
    }

    /// Drops all cached entries and releases their [`Arc<Buffer>`] references.
    fn clear(&mut self) {
        let len = usize::from(self.len);
        for i in 0..len {
            self.buffers[i] = None;
            self.hot_meta[i].buf_gen = NO_CACHE_GEN;
        }
        self.len = 0;
        self.tombstone_count = 0;
        self.last_hit = 0;
        self.ref_mask = [0; 32];
        self.va_hint.fill([UBO_HASH_NO_SLOT; VA_HINT_WAYS]);
        self.large_slots = [UBO_HASH_NO_SLOT; CONTIGUOUS_LARGE_SLOTS_LEN];
        self.large_len = 0;
        self.min_va = u64::MAX;
        self.max_va = 0;
        self.evictions = 0;
        self.cursor = 0;
        self.remap_gen = u64::MAX;
    }

    /// Surgically tombstones every cached VA->PA slot whose span overlaps any
    /// 64 MiB L0 slot in `changed`, scrubbing its `va_hint` entries and
    /// trimming trailing tombstones so `len` stays compact while untouched
    /// slots keep their stable indices for `epoch`.
    #[cold]
    #[inline(never)]
    fn invalidate_l0_slots(&mut self, epoch: u64, changed: &[u16]) {
        if self.remap_gen != epoch || self.len == 0 {
            return;
        }
        let len = usize::from(self.len);
        let mut any_live = false;
        let mut any_cleared = false;
        for i in 0..len {
            let meta = self.hot_meta[i];
            if meta.va_end <= meta.va_base {
                continue;
            }
            if va_span_overlaps_l0s(meta.va_base, meta.va_end, changed) {
                self.clear_va_hint_slot(i, meta.va_base, meta.va_end);
                self.hot_meta[i] = ContiguousHotMeta::EMPTY;
                self.buf_pa_starts[i] = 0;
                self.buf_pa_ends[i] = 0;
                self.last_touch_frame[i] = u64::MAX;
                self.buffers[i] = None;
                self.ref_mask[i >> 6] &= !(1u64 << (i & 63));
                self.tombstone_count = self.tombstone_count.saturating_add(1);
                any_cleared = true;
            } else {
                any_live = true;
            }
        }
        if !any_cleared {
            return;
        }
        if !any_live {
            self.clear();
            self.remap_gen = epoch;
            return;
        }
        while self.len > 0 {
            let tail = usize::from(self.len) - 1;
            let meta = self.hot_meta[tail];
            if meta.va_end > meta.va_base {
                break;
            }
            self.len -= 1;
            self.tombstone_count = self.tombstone_count.saturating_sub(1);
        }
        let new_len = usize::from(self.len);
        if new_len == 0 {
            self.clear();
            self.remap_gen = epoch;
            return;
        }
        if usize::from(self.cursor) >= new_len {
            self.cursor = 0;
        }
        let last = usize::from(self.last_hit);
        if last >= new_len || self.hot_meta[last].va_end <= self.hot_meta[last].va_base {
            self.last_hit = 0;
        }
        let large_len = usize::from(self.large_len);
        let mut write = 0usize;
        for read in 0..large_len {
            let slot_u16 = self.large_slots[read];
            let idx = usize::from(slot_u16);
            if idx < new_len && self.hot_meta[idx].va_end > self.hot_meta[idx].va_base {
                self.large_slots[write] = slot_u16;
                write += 1;
            }
        }
        self.large_slots[write..large_len].fill(UBO_HASH_NO_SLOT);
        self.large_len = write as u8;
    }

    /// Drops cached [`Arc<Buffer>`] handles for every slot not already verified
    /// for `keep_cache_gen`, preserving verified VA->PA region mappings across
    /// `BufferCache::removal_generation` changes.
    fn drop_buffers_except(&mut self, keep_cache_gen: u64) {
        let len = usize::from(self.len);
        for i in 0..len {
            if self.hot_meta[i].buf_gen != keep_cache_gen {
                self.buffers[i] = None;
                self.hot_meta[i].buf_gen = NO_CACHE_GEN;
                self.last_touch_frame[i] = u64::MAX;
            }
        }
    }

    /// Returns the cached backing [`Arc<Buffer>`] for `idx` only when verified
    /// for `cache_gen`.
    #[inline]
    fn buf_for_gen(&self, idx: usize, cache_gen: u64) -> Option<&Arc<Buffer>> {
        (idx < usize::from(self.len) && self.hot_meta[idx].buf_gen == cache_gen)
            .then(|| self.buffers[idx].as_ref())
            .flatten()
    }

    /// Refreshes slot `idx`'s backing [`Arc<Buffer>`] for `cache_gen` if `buf`
    /// covers the slot's entire verified physical span.
    #[inline]
    fn refresh_slot_buf(
        &mut self,
        idx: usize,
        buf: &Arc<Buffer>,
        cache_gen: u64,
        cur_frame: u64,
    ) -> bool {
        if idx >= usize::from(self.len) {
            return false;
        }
        let meta = self.hot_meta[idx];
        let span_len = meta.va_end.saturating_sub(meta.va_base);
        if !buf.fully_contains(meta.pa_base, span_len) {
            return false;
        }
        self.buf_pa_starts[idx] = buf.address();
        self.buf_pa_ends[idx] = buf.end_address();
        self.hot_meta[idx].buf_gen = cache_gen;
        self.last_touch_frame[idx] = cur_frame;
        let same = self.buffers[idx]
            .as_ref()
            .is_some_and(|existing| Arc::ptr_eq(existing, buf));
        if !same {
            self.buffers[idx] = Some(Arc::clone(buf));
        }
        true
    }

    /// Shrinks slot `idx` in place to `[va_base, va_end)` ->
    /// `[pa_base, pa_base + (va_end - va_base))` when a split/smaller live
    /// [`Arc<Buffer>`] no longer covers the previous coalesced span, refreshing
    /// `va_hint` and `buf_gen` cleanly.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn shrink_slot_buf(
        &mut self,
        idx: usize,
        va_base: u64,
        va_end: u64,
        pa_base: u64,
        buf: &Arc<Buffer>,
        cache_gen: u64,
        cur_frame: u64,
    ) -> bool {
        if idx >= usize::from(self.len) || va_end <= va_base {
            return false;
        }
        let span_len = va_end - va_base;
        if !buf.fully_contains(pa_base, span_len) {
            return false;
        }
        let old = self.hot_meta[idx];
        if old.va_end > old.va_base {
            self.clear_va_hint_slot(idx, old.va_base, old.va_end);
        }
        self.hot_meta[idx] = ContiguousHotMeta {
            va_base,
            va_end,
            pa_base,
            buf_gen: cache_gen,
        };
        self.buf_pa_starts[idx] = buf.address();
        self.buf_pa_ends[idx] = buf.end_address();
        self.last_touch_frame[idx] = cur_frame;
        let same = self.buffers[idx]
            .as_ref()
            .is_some_and(|existing| Arc::ptr_eq(existing, buf));
        if !same {
            self.buffers[idx] = Some(Arc::clone(buf));
        }
        self.record_va_hint(idx, va_base, va_end);
        true
    }

    #[inline]
    fn touch_entry(&mut self, idx: usize, cache_gen: u64, cur_frame: u64) {
        if self.hot_meta[idx].buf_gen == cache_gen && self.last_touch_frame[idx] != cur_frame {
            self.last_touch_frame[idx] = cur_frame;
            if let Some(ref buf) = self.buffers[idx] {
                buf.touch_used_frame(cur_frame);
            }
        }
    }

    /// Checks a single candidate slot `idx` for VA->PA containment of
    /// `[gpu_va, req_end)` at `remap_gen`.
    #[inline]
    fn lookup_slot(
        &mut self,
        idx: usize,
        gpu_va: u64,
        req_end: u64,
        remap_gen: u64,
        cache_gen: u64,
        cur_frame: u64,
    ) -> Option<(u64, usize)> {
        if idx >= usize::from(self.len) || self.remap_gen != remap_gen {
            return None;
        }
        let meta = self.hot_meta[idx];
        if gpu_va >= meta.va_base && req_end <= meta.va_end {
            self.last_hit = idx as u16;
            self.set_ref(idx);
            self.touch_entry(idx, cache_gen, cur_frame);
            #[cfg(test)]
            {
                self.hits += 1;
            }
            return Some((meta.pa_base + (gpu_va - meta.va_base), idx));
        }
        None
    }

    /// O(1) read-only check for whether `[gpu_va, req_end)` lies completely
    /// inside a cached contiguous region for `remap_gen` (probing only
    /// `last_hit`, `va_hint`, and `large_slots` — zero linear scans).
    #[inline]
    fn contains(&self, gpu_va: u64, req_end: u64, remap_gen: u64) -> bool {
        let len = usize::from(self.len);
        if len == 0 || self.remap_gen != remap_gen {
            return false;
        }
        let last = usize::from(self.last_hit);
        let m_last = self.hot_meta[last];
        if gpu_va >= m_last.va_base && req_end <= m_last.va_end {
            return true;
        }
        if gpu_va < self.min_va || req_end > self.max_va {
            return false;
        }
        for slot_u16 in self
            .va_hint_for(gpu_va)
            .into_iter()
            .chain(self.va_hint_for(req_end.saturating_sub(1)))
        {
            let i = usize::from(slot_u16);
            if i < len {
                let meta = self.hot_meta[i];
                if gpu_va >= meta.va_base && req_end <= meta.va_end {
                    return true;
                }
            }
        }
        let large_len = usize::from(self.large_len);
        for k in 0..large_len {
            let i = usize::from(self.large_slots[k]);
            if i < len {
                let meta = self.hot_meta[i];
                if gpu_va >= meta.va_base && req_end <= meta.va_end {
                    return true;
                }
            }
        }
        false
    }

    /// Resolves `gpu_va` in O(1) when `[gpu_va, req_end)` lies inside a cached
    /// contiguous region for `remap_gen`, returning `(pa, slot_idx)`.
    #[inline]
    fn lookup_with_index(
        &mut self,
        gpu_va: u64,
        req_end: u64,
        remap_gen: u64,
        cache_gen: u64,
        cur_frame: u64,
    ) -> Option<(u64, usize)> {
        let len = usize::from(self.len);
        if len == 0 || self.remap_gen != remap_gen {
            return None;
        }
        let last = usize::from(self.last_hit);
        let m_last = self.hot_meta[last];
        if gpu_va >= m_last.va_base && req_end <= m_last.va_end {
            self.set_ref(last);
            self.touch_entry(last, cache_gen, cur_frame);
            #[cfg(test)]
            {
                self.hits += 1;
            }
            return Some((m_last.pa_base + (gpu_va - m_last.va_base), last));
        }
        if gpu_va < self.min_va || req_end > self.max_va {
            return None;
        }
        for slot_u16 in self
            .va_hint_for(gpu_va)
            .into_iter()
            .chain(self.va_hint_for(req_end.saturating_sub(1)))
        {
            let i = usize::from(slot_u16);
            if i < len {
                let meta = self.hot_meta[i];
                if gpu_va >= meta.va_base && req_end <= meta.va_end {
                    self.last_hit = slot_u16;
                    self.set_ref(i);
                    self.touch_entry(i, cache_gen, cur_frame);
                    #[cfg(test)]
                    {
                        self.hits += 1;
                    }
                    return Some((meta.pa_base + (gpu_va - meta.va_base), i));
                }
            }
        }
        let large_len = usize::from(self.large_len);
        for k in 0..large_len {
            let slot_u16 = self.large_slots[k];
            let i = usize::from(slot_u16);
            if i < len {
                let meta = self.hot_meta[i];
                if gpu_va >= meta.va_base && req_end <= meta.va_end {
                    self.last_hit = slot_u16;
                    self.set_ref(i);
                    self.put_va_hint_bucket(Self::va_hint_bucket(gpu_va), slot_u16);
                    self.touch_entry(i, cache_gen, cur_frame);
                    #[cfg(test)]
                    {
                        self.hits += 1;
                    }
                    return Some((meta.pa_base + (gpu_va - meta.va_base), i));
                }
            }
        }
        for i in 0..len {
            let meta = self.hot_meta[i];
            if gpu_va >= meta.va_base && req_end <= meta.va_end {
                let slot_u16 = i as u16;
                self.last_hit = slot_u16;
                self.set_ref(i);
                self.put_va_hint_bucket(Self::va_hint_bucket(gpu_va), slot_u16);
                self.touch_entry(i, cache_gen, cur_frame);
                #[cfg(test)]
                {
                    self.hits += 1;
                }
                return Some((meta.pa_base + (gpu_va - meta.va_base), i));
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_extend_entry(
        &mut self,
        i: usize,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        req_end: u64,
        needed_base: u64,
        needed_end: u64,
        cache_gen: u64,
        cur_frame: u64,
    ) -> ExtendOutcome {
        let meta = self.hot_meta[i];
        if meta.buf_gen != cache_gen {
            return ExtendOutcome::Continue;
        }
        let (base, end, pa_base) = (meta.va_base, meta.va_end, meta.pa_base);
        if end <= base {
            return ExtendOutcome::Continue;
        }
        if gpu_va >= base && req_end > end {
            if (end & CONTIGUOUS_PAGE_MASK) != 0 {
                return ExtendOutcome::Continue;
            }
            let needed_tail = needed_end - end;
            if gpu_va > end && needed_tail > CONTIGUOUS_MAX_LOOKAHEAD {
                return ExtendOutcome::Continue;
            }
            let Some(expected_pa_end) = pa_base.checked_add(needed_end - base) else {
                return ExtendOutcome::Continue;
            };
            if expected_pa_end > self.buf_pa_ends[i] {
                return ExtendOutcome::Continue;
            }
            let cur_span = end - base;
            let expected_tail_pa = pa_base + cur_span;
            let buf_remaining_tail = self.buf_pa_ends[i] - expected_tail_pa;
            let va_remaining = CONTIGUOUS_GPU_VA_LIMIT.saturating_sub(end);
            let desired_tail = cur_span
                .max(needed_tail)
                .min(CONTIGUOUS_MAX_LOOKAHEAD)
                .max(needed_tail);
            let max_probe = desired_tail.min(buf_remaining_tail).min(va_remaining);
            if max_probe < needed_tail {
                return ExtendOutcome::Continue;
            }
            if memory_manager.translate(end) != expected_tail_pa {
                return ExtendOutcome::Continue;
            }
            let verified_tail = memory_manager.get_contiguous_mapped_size(end, max_probe);
            let verified_tail_aligned = verified_tail & !CONTIGUOUS_PAGE_MASK;
            if verified_tail_aligned != 0 {
                let new_end = end + verified_tail_aligned;
                self.hot_meta[i].va_end = new_end;
                self.max_va = self.max_va.max(new_end);
                self.record_va_hint(i, base, new_end);
            }
            if verified_tail_aligned >= needed_tail {
                self.last_hit = i as u16;
                self.set_ref(i);
                self.touch_entry(i, cache_gen, cur_frame);
                #[cfg(test)]
                {
                    self.extensions += 1;
                }
                return ExtendOutcome::Extended(pa_base + (gpu_va - base), i);
            }
            if gpu_va <= end {
                return ExtendOutcome::Stop;
            }
        } else if gpu_va < base && req_end <= end {
            if (base & CONTIGUOUS_PAGE_MASK) != 0 {
                return ExtendOutcome::Continue;
            }
            let needed_head = base - needed_base;
            if needed_head > CONTIGUOUS_MAX_LOOKAHEAD {
                return ExtendOutcome::Continue;
            }
            let Some(expected_head_pa) = pa_base.checked_sub(needed_head) else {
                return ExtendOutcome::Continue;
            };
            if expected_head_pa < self.buf_pa_starts[i] {
                return ExtendOutcome::Continue;
            }
            if memory_manager.translate(needed_base) != expected_head_pa {
                return ExtendOutcome::Continue;
            }
            let verified_head = memory_manager.get_contiguous_mapped_size(needed_base, needed_head);
            if (verified_head & !CONTIGUOUS_PAGE_MASK) >= needed_head {
                self.hot_meta[i].va_base = needed_base;
                self.hot_meta[i].pa_base = expected_head_pa;
                self.min_va = self.min_va.min(needed_base);
                self.record_va_hint(i, needed_base, end);
                self.last_hit = i as u16;
                self.set_ref(i);
                self.touch_entry(i, cache_gen, cur_frame);
                #[cfg(test)]
                {
                    self.extensions += 1;
                }
                return ExtendOutcome::Extended(expected_head_pa + (gpu_va - needed_base), i);
            }
        }
        ExtendOutcome::Continue
    }

    /// Extends an existing cached region forward or backward (including short
    /// gaps up to [`CONTIGUOUS_MAX_LOOKAHEAD`] within the same backing physical
    /// [`Buffer`]) so sub-meshes drawn out of order inside a large geometry pool
    /// coalesce into one span. Returns `(pa, slot_idx)` so callers can borrow
    /// `self.buffers[slot_idx]` directly.
    #[allow(clippy::too_many_arguments)]
    fn try_extend_with_index(
        &mut self,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        req_end: u64,
        remap_gen: u64,
        cache_gen: u64,
        cur_frame: u64,
    ) -> Option<(u64, usize)> {
        let len = usize::from(self.len);
        if len == 0 || self.remap_gen != remap_gen || req_end > CONTIGUOUS_GPU_VA_LIMIT {
            return None;
        }
        let needed_base = gpu_va & !CONTIGUOUS_PAGE_MASK;
        let needed_end = (req_end + CONTIGUOUS_PAGE_MASK) & !CONTIGUOUS_PAGE_MASK;
        if needed_end <= self.min_va.saturating_sub(CONTIGUOUS_MAX_LOOKAHEAD)
            || needed_base >= self.max_va.saturating_add(CONTIGUOUS_MAX_LOOKAHEAD)
        {
            return None;
        }
        for i in 0..len {
            match self.try_extend_entry(
                i,
                memory_manager,
                gpu_va,
                req_end,
                needed_base,
                needed_end,
                cache_gen,
                cur_frame,
            ) {
                ExtendOutcome::Continue => {}
                ExtendOutcome::Stop => return None,
                ExtendOutcome::Extended(pa, slot_idx) => return Some((pa, slot_idx)),
            }
        }
        None
    }

    /// Inserts a newly verified contiguous `[gpu_va, gpu_va + size)` region
    /// backed by `buf`, rounding out to its verified 4 KiB page boundaries.
    /// Returns the entry index in `0..N` if inserted or updated.
    #[allow(clippy::too_many_arguments)]
    fn insert_with_lookahead(
        &mut self,
        gpu_va: u64,
        size: u64,
        pa: u64,
        buf: Arc<Buffer>,
        remap_gen: u64,
        cache_gen: u64,
        cur_frame: u64,
        memory_manager: Option<&MemoryManager>,
        min_buf_size: u64,
        lookahead_bytes: u64,
    ) -> Option<usize> {
        let req_end = gpu_va.checked_add(size)?;
        if size == 0 || req_end > CONTIGUOUS_GPU_VA_LIMIT {
            return None;
        }
        let req_pa_end = pa.checked_add(size)?;
        let buf_pa_start = buf.address();
        let buf_pa_end = buf.end_address();
        if pa < buf_pa_start || req_pa_end > buf_pa_end {
            return None;
        }
        let raw_va_base = gpu_va & !CONTIGUOUS_PAGE_MASK;
        let raw_va_end = (req_end + CONTIGUOUS_PAGE_MASK) & !CONTIGUOUS_PAGE_MASK;
        let raw_pa_base = pa & !CONTIGUOUS_PAGE_MASK;
        let raw_pa_end = raw_pa_base.checked_add(raw_va_end - raw_va_base)?;
        // Clamp verified 4 KiB page boundaries to `[buf_pa_start, buf_pa_end)`
        // so non-4K-aligned buffers are still cached instead of rejected.
        let head_clip = buf_pa_start.saturating_sub(raw_pa_base);
        let tail_clip = raw_pa_end.saturating_sub(buf_pa_end);
        let mut va_base = raw_va_base + head_clip;
        let mut pa_base = raw_pa_base + head_clip;
        let mut va_end = raw_va_end - tail_clip;
        let pa_end = raw_pa_end - tail_clip;
        if lookahead_bytes != 0 && buf.size() >= min_buf_size {
            if let Some(mm) = memory_manager {
                if (va_end & CONTIGUOUS_PAGE_MASK) == 0 {
                    let buf_remaining_tail = buf_pa_end.saturating_sub(pa_end);
                    let va_remaining = CONTIGUOUS_GPU_VA_LIMIT.saturating_sub(va_end);
                    let max_probe = lookahead_bytes.min(buf_remaining_tail).min(va_remaining);
                    if max_probe >= CONTIGUOUS_PAGE_SIZE && mm.translate(va_end) == pa_end {
                        let verified_tail = mm.get_contiguous_mapped_size(va_end, max_probe);
                        va_end += verified_tail & !CONTIGUOUS_PAGE_MASK;
                    }
                }
                if (va_base & CONTIGUOUS_PAGE_MASK) == 0 {
                    let buf_remaining_head = pa_base.saturating_sub(buf_pa_start);
                    let try_back = lookahead_bytes
                        .min(INSERT_BACKWARD_LOOKAHEAD_MAX)
                        .min(buf_remaining_head)
                        .min(va_base)
                        & !CONTIGUOUS_PAGE_MASK;
                    if try_back >= CONTIGUOUS_PAGE_SIZE {
                        let probe_va = va_base - try_back;
                        let expected_pa = pa_base - try_back;
                        if mm.translate(probe_va) == expected_pa {
                            let verified_head = mm.get_contiguous_mapped_size(probe_va, try_back);
                            if (verified_head & !CONTIGUOUS_PAGE_MASK) >= try_back {
                                va_base = probe_va;
                                pa_base = expected_pa;
                            }
                        }
                    }
                }
            }
        }

        if self.remap_gen != remap_gen {
            self.clear();
            self.remap_gen = remap_gen;
        }

        let len = usize::from(self.len);
        if len <= 64 {
            for i in 0..len {
                let meta = self.hot_meta[i];
                if meta.va_end <= meta.va_base {
                    continue;
                }
                let same_linear = (meta.buf_gen != cache_gen
                    || (self.buf_pa_starts[i] == buf_pa_start
                        && self.buf_pa_ends[i] == buf_pa_end))
                    && va_base.wrapping_sub(meta.va_base) == pa_base.wrapping_sub(meta.pa_base)
                    && va_base <= meta.va_end
                    && va_end >= meta.va_base;
                if same_linear {
                    let new_base = meta.va_base.min(va_base);
                    let new_end = meta.va_end.max(va_end);
                    let new_pa = meta.pa_base.min(pa_base);
                    if buf.fully_contains(new_pa, new_end.saturating_sub(new_base)) {
                        self.hot_meta[i] = ContiguousHotMeta {
                            va_base: new_base,
                            va_end: new_end,
                            pa_base: new_pa,
                            buf_gen: cache_gen,
                        };
                        self.buf_pa_starts[i] = buf_pa_start;
                        self.buf_pa_ends[i] = buf_pa_end;
                        self.last_touch_frame[i] = cur_frame;
                        self.buffers[i] = Some(buf);
                        self.min_va = self.min_va.min(new_base);
                        self.max_va = self.max_va.max(new_end);
                        self.last_hit = i as u16;
                        self.set_ref(i);
                        self.record_va_hint(i, new_base, new_end);
                        return Some(i);
                    }
                }
            }
        } else if va_end >= self.min_va && va_base <= self.max_va {
            let mut coalesce_idx: Option<usize> = None;
            let h_b = self.va_hint_for(va_base);
            let h_p = self.va_hint_for(va_base.saturating_sub(1u64 << VA_HINT_SHIFT));
            let h_e = self.va_hint_for(va_end.saturating_sub(1));
            let h_n = self.va_hint_for(va_end);
            let large_len = usize::from(self.large_len);
            for slot_u16 in std::iter::once(self.last_hit)
                .chain(h_b)
                .chain(h_p)
                .chain(h_e)
                .chain(h_n)
                .chain(self.large_slots[..large_len].iter().copied())
            {
                let i = usize::from(slot_u16);
                if i >= len {
                    continue;
                }
                let meta = self.hot_meta[i];
                if meta.va_end <= meta.va_base {
                    continue;
                }
                if (meta.buf_gen != cache_gen
                    || (self.buf_pa_starts[i] == buf_pa_start && self.buf_pa_ends[i] == buf_pa_end))
                    && va_base.wrapping_sub(meta.va_base) == pa_base.wrapping_sub(meta.pa_base)
                    && va_base <= meta.va_end
                    && va_end >= meta.va_base
                {
                    let new_base = meta.va_base.min(va_base);
                    let new_end = meta.va_end.max(va_end);
                    let new_pa = meta.pa_base.min(pa_base);
                    if buf.fully_contains(new_pa, new_end.saturating_sub(new_base)) {
                        coalesce_idx = Some(i);
                        break;
                    }
                }
            }
            if let Some(i) = coalesce_idx {
                let meta = self.hot_meta[i];
                let new_base = meta.va_base.min(va_base);
                let new_end = meta.va_end.max(va_end);
                let new_pa = meta.pa_base.min(pa_base);
                self.hot_meta[i] = ContiguousHotMeta {
                    va_base: new_base,
                    va_end: new_end,
                    pa_base: new_pa,
                    buf_gen: cache_gen,
                };
                self.buf_pa_starts[i] = buf_pa_start;
                self.buf_pa_ends[i] = buf_pa_end;
                self.last_touch_frame[i] = cur_frame;
                self.buffers[i] = Some(buf);
                self.min_va = self.min_va.min(new_base);
                self.max_va = self.max_va.max(new_end);
                self.last_hit = i as u16;
                self.set_ref(i);
                self.record_va_hint(i, new_base, new_end);
                return Some(i);
            }
        }

        let slot = if self.tombstone_count != 0 && len != 0 {
            let mut found = None;
            let start = usize::from(self.cursor) % len;
            for step in 0..len {
                let idx = (start + step) % len;
                let meta = self.hot_meta[idx];
                if meta.va_end <= meta.va_base {
                    found = Some(idx);
                    self.cursor = ((idx + 1) % len) as u16;
                    self.tombstone_count = self.tombstone_count.saturating_sub(1);
                    break;
                }
            }
            if let Some(idx) = found {
                idx
            } else {
                self.tombstone_count = 0;
                if len < N {
                    self.len = (len + 1) as u16;
                    len
                } else {
                    let mut cur = usize::from(self.cursor);
                    while self.take_ref(cur) {
                        cur = (cur + 1) % N;
                    }
                    self.cursor = ((cur + 1) % N) as u16;
                    self.evictions = self.evictions.saturating_add(1);
                    cur
                }
            }
        } else if len < N {
            self.len = (len + 1) as u16;
            len
        } else {
            let mut cur = usize::from(self.cursor);
            while self.take_ref(cur) {
                cur = (cur + 1) % N;
            }
            self.cursor = ((cur + 1) % N) as u16;
            self.evictions = self.evictions.saturating_add(1);
            cur
        };

        self.hot_meta[slot] = ContiguousHotMeta {
            va_base,
            va_end,
            pa_base,
            buf_gen: cache_gen,
        };
        self.buf_pa_starts[slot] = buf_pa_start;
        self.buf_pa_ends[slot] = buf_pa_end;
        self.last_touch_frame[slot] = cur_frame;
        self.buffers[slot] = Some(buf);
        self.min_va = self.min_va.min(va_base);
        self.max_va = self.max_va.max(va_end);
        self.last_hit = slot as u16;
        self.set_ref(slot);
        self.record_va_hint(slot, va_base, va_end);
        Some(slot)
    }
}

/// Maps a host binding index to a single bit in a `u64` live-binding mask
/// (exact bits `0..63`, saturating `>= 63` onto bit 63; `< 0` returns `0`).
#[inline]
const fn binding_mask_bit(binding: i32) -> u64 {
    if binding < 0 {
        0
    } else if binding < 63 {
        1u64 << (binding as u32)
    } else {
        1u64 << 63
    }
}

/// Computes the union of [`binding_mask_bit`] across `assignments`.
#[inline]
fn assignments_binding_mask(assignments: &[BufferAssignment]) -> u64 {
    let mut mask = 0u64;
    for assignment in assignments {
        mask |= binding_mask_bit(assignment.binding);
    }
    mask
}

// ---------------------------------------------------------------------------
// HostBindingSet
// ---------------------------------------------------------------------------

/// Set of host binding numbers that one pipeline just assigned.
///
/// The backend keeps a single table of uniform and one of storage buffers for
/// graphics and compute, so an assignment made for one of them replaces what
/// the other had bound under the same number.
#[derive(Clone, Copy, Default)]
struct HostBindingSet {
    bits: [u64; 4],
    /// Whether a binding too large for `bits` was inserted.
    overflowed: bool,
}

impl HostBindingSet {
    fn from_assignments(assignments: &[BufferAssignment]) -> Self {
        Self::from_bindings(assignments.iter().map(|assignment| assignment.binding))
    }

    /// Unused bindings (`-1`) are skipped.
    fn from_bindings(bindings: impl IntoIterator<Item = i32>) -> Self {
        let mut set = Self::default();
        for binding in bindings {
            let Ok(binding) = usize::try_from(binding) else {
                continue;
            };
            if let Some(word) = set.bits.get_mut(binding / 64) {
                *word |= 1u64 << (binding % 64);
            } else {
                set.overflowed = true;
            }
        }
        set
    }

    /// Whether `binding` may be part of the set. Unbound slots (`-1`) never are.
    fn contains(&self, binding: i32) -> bool {
        let Ok(binding) = usize::try_from(binding) else {
            return false;
        };
        self.bits
            .get(binding / 64)
            .map_or(self.overflowed, |word| word & (1u64 << (binding % 64)) != 0)
    }

    /// Inserts all binding indices from `assignments` directly into `self`.
    #[inline]
    fn insert_assignments(&mut self, assignments: &[BufferAssignment]) {
        for assignment in assignments {
            let Ok(binding) = usize::try_from(assignment.binding) else {
                continue;
            };
            if let Some(word) = self.bits.get_mut(binding / 64) {
                *word |= 1u64 << (binding % 64);
            } else {
                self.overflowed = true;
            }
        }
    }

    /// Resets the binding set to empty.
    #[inline]
    fn clear(&mut self) {
        *self = Self::default();
    }
}

// ---------------------------------------------------------------------------
// BuffersPerStage
// ---------------------------------------------------------------------------

/// Bitmasks of the graphics stages that have any buffer binding descriptors.
#[derive(Clone, Copy)]
struct NonemptyStages {
    storage: u8,
    uniform: u8,
}

impl NonemptyStages {
    fn of(bindings: &CachedShaderBindings) -> Self {
        let mask = |stages: &[Vec<BufferDescriptor>]| {
            (0..crate::SHADER_STAGES)
                .filter(|&stage| !stages[stage].is_empty())
                .fold(0u8, |mask, stage| mask | (1u8 << stage))
        };
        Self {
            storage: mask(&bindings.storage_buffer_bindings),
            uniform: mask(&bindings.constant_buffer_bindings),
        }
    }
}

/// Sentinel [`BuffersPerStage::stage_layout_hash`] value indicating that the
/// stage's currently installed bindings were set outside the precomputed hash
/// path (or cleared by `rebind`) and must be re-compared on the next switch.
const STAGE_LAYOUT_HASH_UNKNOWN: u64 = u64::MAX;

/// Per-shader-stage buffer binding info.
struct BuffersPerStage {
    /// Shader buffer descriptors.
    bindings: Vec<BufferDescriptor>,
    /// Per-binding tight static synchronization byte limit (`u64::MAX` = full).
    sync_limits: Vec<u64>,
    /// Buffer bounds for each slot.
    buffers: Vec<BufferBounds>,
    /// Per-slot resolved host buffer cache.
    cached: Vec<CachedSlot>,
    /// Per-slot last bound `(gpu_va, size, remap_gen, cache_gen)` for fast-skip
    /// of redundant `set_graphics_uniform_buffer` translations.
    last_ubo_va: Vec<(u64, u64, u64, u64)>,
    /// Per-slot last bound host `(binding, BufferRange)` sent to the pipeline so
    /// `bind_buffers_multi` emits only genuinely changed UBO/SSBO assignments.
    last_bound_host: Vec<(i32, BufferRange)>,
    /// Bitmask of mapped (non-unmapped) slots for O(1) use-mask queries.
    use_mask: u32,
    /// Bitmask of slots whose bounds or flags changed since the last graphics bind.
    dirty_slots: u32,
    /// Bitmask of slots that depend on work done between two binds: written ones
    /// have to report the write again, and stitched ones may have been replaced.
    volatile_slots: u32,
    /// Bitmask of buffer slots referenced by the currently installed shader's
    /// `bindings[..count]` descriptors.
    active_slot_mask: u32,
    /// Precomputed 64-bit hash of this stage's currently installed bindings
    /// (`0` = empty, [`STAGE_LAYOUT_HASH_UNKNOWN`] = unhashed / reset).
    stage_layout_hash: u64,
    /// Sequence number at which every active mapped UBO slot in this stage was
    /// confirmed single-range, cached, and synced (enabling O(1) stage-level
    /// bloom skips in `bind_buffers_multi` and `update_buffers`).
    all_active_synced_seq: i32,
    /// `cache_gen` paired with `all_active_synced_seq`.
    all_active_synced_cache_gen: u64,
    /// Global `fdg_ubo` paired with `all_active_synced_seq`.
    all_active_synced_fdg_ubo: u64,
    /// 64-bit bloom mask (`1u64 << (uid & 63)`) across all active mapped UBO
    /// slots' backing `Buffer::uid`s at `all_active_synced_seq`.
    bound_ubo_uid_mask: u64,
    /// Whether each binding is unaligned.
    unaligned: Vec<bool>,
    /// Number of active bindings.
    count: usize,
}

impl BuffersPerStage {
    fn new(count: usize) -> Self {
        Self {
            bindings: vec![BufferDescriptor::new(0, 0, 0); count],
            sync_limits: vec![u64::MAX; count],
            buffers: vec![
                BufferBounds::new(
                    MultiRange::single(PTE_UNMAPPED, 0),
                    BufferUsageFlags::empty(),
                );
                count
            ],
            cached: vec![CachedSlot::default(); count],
            last_ubo_va: vec![(u64::MAX, 0, u64::MAX, u64::MAX); count],
            last_bound_host: vec![(-1, BufferRange::EMPTY); count],
            use_mask: 0,
            dirty_slots: u32::MAX,
            volatile_slots: 0,
            active_slot_mask: 0,
            stage_layout_hash: 0,
            all_active_synced_seq: i32::MIN,
            all_active_synced_cache_gen: NO_CACHE_GEN,
            all_active_synced_fdg_ubo: 0,
            bound_ubo_uid_mask: 0,
            unaligned: vec![false; count],
            count: 0,
        }
    }

    /// Fast single-range UBO update (empty flags, non-volatile, `index < 32`),
    /// unconditionally invalidating the cached sub-range so offset shifts avoid
    /// `Arc<Buffer>` derefs and atomic loads on the set path.
    #[inline]
    fn set_bounds_single_ubo(&mut self, index: usize, pa: u64, size: u64) -> bool {
        let cur = &mut self.buffers[index];
        if cur.flags.is_empty() && is_single_range(&cur.range, pa, size) {
            return false;
        }
        cur.range.set_single(pa, size);
        cur.flags = BufferUsageFlags::empty();
        let bit = 1u32 << index;
        if pa == PTE_UNMAPPED {
            self.use_mask &= !bit;
        } else {
            self.use_mask |= bit;
        }
        self.dirty_slots |= bit;
        self.volatile_slots &= !bit;
        self.all_active_synced_seq = i32::MIN;
        self.cached[index].invalidate_range();
        true
    }

    /// Fast single-range SSBO update avoiding `MultiRange::single` construction
    /// when the slot's range and usage flags are unchanged.
    #[inline]
    fn set_bounds_single_ssbo(
        &mut self,
        index: usize,
        pa: u64,
        size: u64,
        flags: BufferUsageFlags,
    ) -> bool {
        let cur = &mut self.buffers[index];
        if cur.flags == flags && is_single_range(&cur.range, pa, size) {
            return false;
        }
        cur.range.set_single(pa, size);
        cur.flags = flags;
        let mapped = pa != PTE_UNMAPPED;
        if index < 32 {
            let bit = 1u32 << index;
            if mapped {
                self.use_mask |= bit;
            } else {
                self.use_mask &= !bit;
            }
            self.dirty_slots |= bit;
            if mapped && flags.contains(BufferUsageFlags::WRITE) {
                self.volatile_slots |= bit;
            } else {
                self.volatile_slots &= !bit;
            }
        } else {
            self.dirty_slots = u32::MAX;
            if mapped && flags.contains(BufferUsageFlags::WRITE) {
                self.volatile_slots = u32::MAX;
            }
        }
        self.all_active_synced_seq = i32::MIN;
        self.cached[index].invalidate_range();
        true
    }

    fn set_bounds(&mut self, index: usize, range: MultiRange, flags: BufferUsageFlags) -> bool {
        let cur = &self.buffers[index];
        if cur.range == range && cur.flags == flags {
            return false;
        }
        let mapped = !range.is_unmapped();
        self.buffers[index] = BufferBounds::new(range, flags);
        if index < 32 {
            if mapped {
                self.use_mask |= 1u32 << index;
            } else {
                self.use_mask &= !(1u32 << index);
            }
        }
        self.mark_slot_dirty(index);
        self.update_volatile_slot(index);
        self.cached[index].invalidate_range();
        true
    }

    /// Change only the usage flags of a slot. Returns whether they differed.
    fn set_flags(&mut self, index: usize, flags: BufferUsageFlags) -> bool {
        let bounds = &mut self.buffers[index];
        if bounds.flags == flags {
            return false;
        }
        bounds.flags = flags;
        self.mark_slot_dirty(index);
        self.update_volatile_slot(index);
        true
    }

    fn mark_slot_dirty(&mut self, index: usize) {
        if index < 32 {
            self.dirty_slots |= 1u32 << index;
        } else {
            self.dirty_slots = u32::MAX;
        }
        self.all_active_synced_seq = i32::MIN;
    }

    fn update_volatile_slot(&mut self, index: usize) {
        let bounds = &self.buffers[index];
        let volatile = !bounds.is_unmapped()
            && (bounds.range.count() > 1 || bounds.flags.contains(BufferUsageFlags::WRITE));
        if index < 32 {
            if volatile {
                self.volatile_slots |= 1u32 << index;
            } else {
                self.volatile_slots &= !(1u32 << index);
            }
        } else if volatile {
            self.volatile_slots = u32::MAX;
        }
    }

    /// Resolve all volatile slots again on the next bind. Returns whether there
    /// are any.
    fn dirty_volatile_slots(&mut self) -> bool {
        self.dirty_slots |= self.volatile_slots;
        if self.volatile_slots != 0 {
            self.all_active_synced_seq = i32::MIN;
        }
        self.volatile_slots != 0
    }

    /// Bind the slots again whose host binding is part of `overwritten`. Returns
    /// the bitmask of all remaining live host bindings in `last_bound_host[..count]`.
    fn forget_host_bindings_and_live_mask(&mut self, overwritten: &HostBindingSet) -> u64 {
        let mut live_mask = 0u64;
        for i in 0..self.count {
            let bound = self.last_bound_host[i].0;
            if bound < 0 {
                continue;
            }
            if overwritten.contains(bound) {
                self.last_bound_host[i] = (-1, BufferRange::EMPTY);
                self.mark_slot_dirty(self.bindings[i].slot as usize);
            } else {
                live_mask |= binding_mask_bit(bound);
            }
        }
        live_mask
    }

    /// Bind the slots again whose host binding is part of `overwritten`. Returns
    /// whether there are any.
    fn forget_host_bindings(&mut self, overwritten: &HostBindingSet) -> bool {
        let mut any = false;
        for i in 0..self.count {
            if overwritten.contains(self.last_bound_host[i].0) {
                self.last_bound_host[i] = (-1, BufferRange::EMPTY);
                self.mark_slot_dirty(self.bindings[i].slot as usize);
                any = true;
            }
        }
        any
    }

    fn invalidate_cache_except(&mut self, keep_cache_gen: u64) {
        for slot in &mut self.cached {
            slot.invalidate_except(keep_cache_gen);
        }
        self.last_bound_host.fill((-1, BufferRange::EMPTY));
        self.dirty_slots = u32::MAX;
        self.all_active_synced_seq = i32::MIN;
    }

    fn invalidate_cache_preserving_host(&mut self, keep_cache_gen: u64) {
        for slot in &mut self.cached {
            slot.invalidate_except(keep_cache_gen);
        }
        self.dirty_slots = u32::MAX;
        self.all_active_synced_seq = i32::MIN;
    }

    fn clear_last_bound_host(&mut self) {
        self.last_bound_host.fill((-1, BufferRange::EMPTY));
        self.dirty_slots = u32::MAX;
        self.all_active_synced_seq = i32::MIN;
    }

    /// Call `f` with the bounds of every slot that the current bindings use.
    fn for_each_used(&self, mut f: impl FnMut(&BufferBounds)) {
        for binding in &self.bindings[..self.count] {
            if let Some(bounds) = self.buffers.get(binding.slot as usize) {
                f(bounds);
            }
        }
    }

    fn set_bindings(&mut self, descriptors: &[BufferDescriptor]) -> bool {
        self.set_bindings_with_sizes(descriptors, None)
    }

    /// Installs precomputed graphics storage-buffer descriptors for one stage,
    /// skipping unchanged stages in a single `u64` hash compare.
    #[inline]
    fn set_storage_bindings_precomputed(
        &mut self,
        descriptors: &[BufferDescriptor],
        active_mask: u32,
        stage_hash: u64,
    ) -> bool {
        if self.stage_layout_hash == stage_hash {
            return false;
        }
        let new_count = descriptors.len();
        let old_count = self.count;
        let common = old_count.min(new_count);
        let mut any_dirty = false;
        for (i, &desc) in descriptors.iter().enumerate() {
            if i < common
                && self.bindings[i].binding == desc.binding
                && self.bindings[i].slot == desc.slot
            {
                continue;
            }
            self.bindings[i] = desc;
            self.sync_limits[i] = u64::MAX;
            self.last_bound_host[i] = (-1, BufferRange::EMPTY);
            self.mark_slot_dirty(usize::from(desc.slot));
            any_dirty = true;
        }
        if new_count < old_count {
            for i in new_count..old_count {
                self.last_bound_host[i] = (-1, BufferRange::EMPTY);
                self.sync_limits[i] = u64::MAX;
            }
            self.all_active_synced_seq = i32::MIN;
        }
        self.active_slot_mask = active_mask;
        self.count = new_count;
        self.stage_layout_hash = stage_hash;
        any_dirty
    }

    /// Installs precomputed `(BufferDescriptor, sync_limit)` uniform-buffer
    /// slices for one stage, skipping unchanged stages in a single `u64` hash
    /// compare and avoiding per-switch `ubo_used_sizes` lookups.
    #[inline]
    fn set_uniform_bindings_precomputed(
        &mut self,
        resolved: &[(BufferDescriptor, u64)],
        active_mask: u32,
        stage_hash: u64,
    ) -> bool {
        if self.stage_layout_hash == stage_hash {
            return false;
        }
        let new_count = resolved.len();
        let old_count = self.count;
        let common = old_count.min(new_count);
        let mut any_dirty = false;
        for (i, &(desc, new_limit)) in resolved.iter().enumerate() {
            if i < common
                && self.bindings[i].binding == desc.binding
                && self.bindings[i].slot == desc.slot
            {
                let old_limit = self.sync_limits[i];
                if new_limit != old_limit {
                    self.sync_limits[i] = new_limit;
                    if new_limit > old_limit {
                        self.mark_slot_dirty(usize::from(desc.slot));
                        any_dirty = true;
                    }
                }
                continue;
            }
            self.bindings[i] = desc;
            self.sync_limits[i] = new_limit;
            self.last_bound_host[i] = (-1, BufferRange::EMPTY);
            self.mark_slot_dirty(usize::from(desc.slot));
            any_dirty = true;
        }
        if new_count < old_count {
            for i in new_count..old_count {
                self.last_bound_host[i] = (-1, BufferRange::EMPTY);
                self.sync_limits[i] = u64::MAX;
            }
            self.all_active_synced_seq = i32::MIN;
        }
        self.active_slot_mask = active_mask;
        self.count = new_count;
        self.stage_layout_hash = stage_hash;
        any_dirty
    }

    fn set_bindings_with_sizes(
        &mut self,
        descriptors: &[BufferDescriptor],
        ubo_used_sizes: Option<&[u32]>,
    ) -> bool {
        self.stage_layout_hash = STAGE_LAYOUT_HASH_UNKNOWN;
        let new_count = descriptors.len();
        let old_count = self.count;
        if new_count == 0 && old_count == 0 {
            return false;
        }
        let common = old_count.min(new_count);
        let mut any_dirty = false;
        let mut active_mask = 0u32;
        if let Some(sizes) = ubo_used_sizes {
            for (i, &desc) in descriptors.iter().enumerate() {
                let slot_idx = desc.slot as usize;
                if slot_idx < 32 {
                    active_mask |= 1u32 << slot_idx;
                } else {
                    active_mask = u32::MAX;
                }
                let new_limit = usize::try_from(desc.binding)
                    .ok()
                    .and_then(|b| sizes.get(b).copied())
                    .filter(|&sz| sz > 0 && sz < 65536)
                    .map_or(u64::MAX, u64::from);
                if i < common
                    && self.bindings[i].binding == desc.binding
                    && self.bindings[i].slot == desc.slot
                {
                    let old_limit = self.sync_limits[i];
                    if new_limit != old_limit {
                        self.sync_limits[i] = new_limit;
                        if new_limit > old_limit {
                            self.mark_slot_dirty(slot_idx);
                            any_dirty = true;
                        }
                    }
                    continue;
                }
                self.bindings[i] = desc;
                self.sync_limits[i] = new_limit;
                self.last_bound_host[i] = (-1, BufferRange::EMPTY);
                self.mark_slot_dirty(slot_idx);
                any_dirty = true;
            }
        } else {
            for (i, &desc) in descriptors.iter().enumerate() {
                let slot_idx = desc.slot as usize;
                if slot_idx < 32 {
                    active_mask |= 1u32 << slot_idx;
                } else {
                    active_mask = u32::MAX;
                }
                if i < common
                    && self.bindings[i].binding == desc.binding
                    && self.bindings[i].slot == desc.slot
                {
                    let old_limit = self.sync_limits[i];
                    if old_limit != u64::MAX {
                        self.sync_limits[i] = u64::MAX;
                        self.mark_slot_dirty(slot_idx);
                        any_dirty = true;
                    }
                    continue;
                }
                self.bindings[i] = desc;
                self.sync_limits[i] = u64::MAX;
                self.last_bound_host[i] = (-1, BufferRange::EMPTY);
                self.mark_slot_dirty(slot_idx);
                any_dirty = true;
            }
        }
        if new_count < old_count {
            for i in new_count..old_count {
                self.last_bound_host[i] = (-1, BufferRange::EMPTY);
                self.sync_limits[i] = u64::MAX;
            }
            self.all_active_synced_seq = i32::MIN;
        }
        self.active_slot_mask = active_mask;
        self.count = new_count;
        any_dirty
    }

    /// Returns `Some(uid_bit)` when active UBO binding `i` (`slot_idx`) is
    /// single-range, cached, and synchronized at `(cache_gen, cur_seq, cur_fdg_ubo)`
    /// (returning `Some(0)` when unmapped), or `None` when this slot disqualifies
    /// stage-level bloom stamping.
    #[inline]
    fn ubo_slot_bloom_bit(
        &self,
        i: usize,
        slot_idx: usize,
        cache_gen: u64,
        cur_seq: i32,
        cur_fdg_ubo: u64,
    ) -> Option<u64> {
        let bounds = self.buffers.get(slot_idx)?;
        if bounds.is_unmapped() {
            return Some(0);
        }
        if bounds.range.count() != 1 {
            return None;
        }
        let slot = &self.cached[slot_idx];
        if slot.cache_gen != cache_gen
            || slot.last_addr == u64::MAX
            || slot.sync_seq != cur_seq
            || slot.synced_ubo_fdg != cur_fdg_ubo
            || slot.last_sync_size < slot.last_size.min(self.sync_limits[i])
            || slot.cached_buf_uid == 0
            || slot.bufs[0]
                .as_ref()
                .is_none_or(|b| b.has_pending_virtual_writes_fast())
        {
            return None;
        }
        Some(1u64 << (slot.cached_buf_uid & 63))
    }

    /// Recomputes `bound_ubo_uid_mask` and stamps `all_active_synced_*` when
    /// every active mapped UBO slot in this stage is single-range, cached, and
    /// synchronized at `(cache_gen, cur_seq, cur_fdg_ubo)`.
    #[inline]
    fn refresh_ubo_bloom_stamp(&mut self, cache_gen: u64, cur_seq: i32, cur_fdg_ubo: u64) {
        if self.count == 0 || self.volatile_slots != 0 || cur_seq == i32::MIN {
            self.all_active_synced_seq = i32::MIN;
            return;
        }
        let mut uid_mask = 0u64;
        for i in 0..self.count {
            let slot_idx = self.bindings[i].slot as usize;
            let Some(bit) = self.ubo_slot_bloom_bit(i, slot_idx, cache_gen, cur_seq, cur_fdg_ubo)
            else {
                self.all_active_synced_seq = i32::MIN;
                return;
            };
            uid_mask |= bit;
        }
        self.bound_ubo_uid_mask = uid_mask;
        self.all_active_synced_seq = cur_seq;
        self.all_active_synced_cache_gen = cache_gen;
        self.all_active_synced_fdg_ubo = cur_fdg_ubo;
    }
}

// ---------------------------------------------------------------------------
// RecentComputeProgram
// ---------------------------------------------------------------------------

/// Number of direct-mapped compute programs in
/// [`BufferManager::recent_compute_programs`].
const RECENT_COMPUTE_PROGRAMS: usize = 64;

/// A compute program whose buffer layout hash was computed recently.
struct RecentComputeProgram {
    program: Weak<CachedShaderProgram>,
    sizes_key: (usize, usize),
    layout_hash: (u64, u64),
}

/// Mixes a 64-bit word into a 128-bit content hash.
#[inline]
const fn mix_layout_hash128(h: &mut (u64, u64), v: u64) {
    h.0 = (h.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h.0 ^= h.0 >> 32;
    h.1 =
        h.1.wrapping_add(v ^ 0xBF58_476D_1CE4_E5B9)
            .wrapping_mul(0x94D0_49BB_1331_11EB);
    h.1 ^= h.1 >> 29;
}

/// Computes a non-zero 128-bit content hash of a compute shader's storage and
/// constant buffer `(binding, slot, sync_limit)` layout descriptors.
fn compute_cp_buf_layout_hash(
    bindings: &CachedShaderBindings,
    ubo_used_sizes: Option<&[u32]>,
) -> (u64, u64) {
    let mut h = (0x243F_6A88_85A3_08D3u64, 0x1319_8A2E_0370_7344u64);
    let sb = &bindings.storage_buffer_bindings[0];
    mix_layout_hash128(&mut h, sb.len() as u64);
    for desc in sb {
        mix_layout_hash128(
            &mut h,
            u64::from(desc.binding as u32) | (u64::from(desc.slot) << 32),
        );
    }
    let cb = &bindings.constant_buffer_bindings[0];
    mix_layout_hash128(&mut h, 0x8000_0000_0000_0000u64 | (cb.len() as u64));
    for desc in cb {
        mix_layout_hash128(
            &mut h,
            u64::from(desc.binding as u32) | (u64::from(desc.slot) << 32),
        );
        let limit = ubo_used_sizes
            .and_then(|sizes| {
                usize::try_from(desc.binding)
                    .ok()
                    .and_then(|b| sizes.get(b).copied())
                    .filter(|&sz| sz > 0 && sz < 65536)
                    .map(u64::from)
            })
            .unwrap_or(u64::MAX);
        mix_layout_hash128(&mut h, limit);
    }
    if h == (0, 0) { (1, 0) } else { h }
}

/// Cached non-contiguous GPU-VA -> [`MultiRange`] translation for IB/VB binds
/// that span multiple non-adjacent physical regions.
struct MultiVaCacheEntry {
    gpu_va: u64,
    size: u64,
    remap_gen: u64,
    cache_gen: u64,
    range: MultiRange,
}

#[inline]
const fn multi_va_cache_slot(gpu_va: u64, size: u64) -> usize {
    const { assert!(MULTI_VA_CACHE_LEN == 512) };
    (((gpu_va >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (size >> 6).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        >> 55) as usize
}

// ---------------------------------------------------------------------------
// Free helpers
// ---------------------------------------------------------------------------

/// Track whether a storage buffer offset is unaligned with respect to the
/// required storage-buffer-offset alignment.
fn record_storage_alignment(
    unaligned_count: &mut i32,
    buffers: &mut BuffersPerStage,
    index: usize,
    gpu_va: u64,
    alignment: u64,
) {
    let unaligned = (gpu_va & (alignment - 1)) != 0;

    if unaligned || *unaligned_count > 0 {
        let current = &mut buffers.unaligned[index];
        if *current != unaligned {
            *current = unaligned;
            *unaligned_count += if unaligned { 1 } else { -1 };
        }
    }
}

// ---------------------------------------------------------------------------
// BufferManager
// ---------------------------------------------------------------------------

/// Descriptor of a vertex buffer that is not bound.
const NO_VERTEX_BUFFER: VertexBufferDescriptor = VertexBufferDescriptor {
    buffer: BufferRange::EMPTY,
    stride: 0,
    divisor: 0,
};

// `BufferManager::vertex_buffers_dirty_mask` has a bit for each of them.
const _: () = assert!(constants::TOTAL_VERTEX_BUFFERS <= u16::BITS as usize);

/// Type-erased callback invoked at commit time to attach a resolved
/// [`BufferRange`] to its target buffer texture (or texture/image array slot).
pub type BufferStorageSetter = Box<dyn FnOnce(BufferRange) + Send + Sync>;

/// Maximum unique 64 MiB L0 page-table slots tracked per cache domain before
/// falling back to global `remap_generation` invalidation.
const TRACKED_L0_MAX: usize = 128;
/// Maximum changed tracked L0 slots eligible for surgical per-L0 cache
/// invalidation without advancing the domain epoch.
const SURGICAL_L0_MAX_CHANGED: usize = 4;
/// Maximum consecutive surgical L0 purges per domain before falling back to a
/// clean `FullReset` so churning streaming L0 domains never cause repeated
/// 128 KiB hash-table sweeps.
const SURGICAL_L0_MAX_PURGES: u8 = 8;
/// Maximum `ContiguousRegionCache::len` eligible for surgical L0 invalidation;
/// larger caches fall back to a clean `FullReset`.
const SURGICAL_L0_MAX_CACHE_LEN: u16 = 512;
/// Log2 size of a Maxwell L0 GPU page-table slot (`64 MiB`).
const GPU_VA_L0_SHIFT: u32 = 26;
/// Bitmask for valid Maxwell L0 indices (`0..16384`).
const GPU_VA_L0_MASK: u64 = (1u64 << 14) - 1;
/// Total number of Maxwell L0 slots (`16,384`).
const GPU_VA_L0_COUNT: usize = 1 << 14;

#[inline]
const fn gpu_va_to_l0(gpu_va: u64) -> usize {
    ((gpu_va >> GPU_VA_L0_SHIFT) & GPU_VA_L0_MASK) as usize
}

/// Returns `true` if `[va_base, va_end)` overlaps any 64 MiB L0 slot listed in
/// `changed`.
#[inline]
fn va_span_overlaps_l0s(va_base: u64, va_end: u64, changed: &[u16]) -> bool {
    if va_end <= va_base {
        return false;
    }
    let start_l0 = gpu_va_to_l0(va_base) as u16;
    let end_l0 = gpu_va_to_l0(va_end - 1) as u16;
    if end_l0 < start_l0 {
        return true;
    }
    changed.iter().any(|&l0| (start_l0..=end_l0).contains(&l0))
}

/// Result of resolving a raw [`MemoryManager::remap_generation`] against a
/// [`TrackedL0Domain`].
enum L0ResolveOutcome {
    /// Every tracked L0 slot is unchanged; `epoch` is preserved with zero
    /// invalidation.
    Unchanged(u64),
    /// Only `1..=SURGICAL_L0_MAX_CHANGED` tracked L0 slots changed; those
    /// entries were removed from the tracker while preserving `epoch` so
    /// callers can surgically purge only overlapping cache entries.
    Surgical {
        epoch: u64,
        changed: [u16; SURGICAL_L0_MAX_CHANGED],
        count: u8,
    },
    /// More than [`SURGICAL_L0_MAX_CHANGED`] tracked L0 slots changed (or the
    /// domain overflowed / was uninitialized); `epoch` advanced to
    /// `raw_remap_gen` so all domain caches reset lazily.
    FullReset(u64),
}

/// Per-domain 64 MiB L0 page-table generation tracker.
///
/// Maps raw [`MemoryManager::remap_generation`] values to a domain-local
/// `epoch` that only advances when too many tracked L0 slots change (or more
/// than [`TRACKED_L0_MAX`] unique L0 slots are live), avoiding full IB, VB, or
/// UBO VA->PA cache wipes on unrelated texture/staging remaps or narrow 1-4 L0
/// remaps. The cold slot table is boxed to keep [`BufferManager`] compact.
struct TrackedL0Domain {
    epoch: u64,
    verified_remap_gen: u64,
    slots: Box<[(u16, u64); TRACKED_L0_MAX]>,
    len: u8,
    overflow: bool,
    surgical_purges: u8,
}

impl TrackedL0Domain {
    fn new() -> Self {
        Self {
            epoch: u64::MAX,
            verified_remap_gen: u64::MAX,
            slots: boxed_array(|| (0, 0)),
            len: 0,
            overflow: false,
            surgical_purges: 0,
        }
    }

    /// Returns the domain epoch if `raw_remap_gen` was already verified
    /// without consulting `MemoryManager`.
    #[inline]
    const fn peek_verified_epoch(&self, raw_remap_gen: u64) -> Option<u64> {
        if self.verified_remap_gen == raw_remap_gen {
            Some(self.epoch)
        } else {
            None
        }
    }

    /// Returns the verified domain epoch for `raw_remap_gen`, falling back to
    /// `raw_remap_gen` when unverified.
    #[inline]
    const fn verified_epoch_or(&self, raw_remap_gen: u64) -> u64 {
        if self.verified_remap_gen == raw_remap_gen {
            self.epoch
        } else {
            raw_remap_gen
        }
    }

    /// Read-only epoch probe that preserves `self.epoch` across unrelated L0
    /// remaps when every tracked L0 generation still matches `memory_manager`.
    #[inline]
    fn peek_epoch(&self, memory_manager: &MemoryManager, raw_remap_gen: u64) -> Option<u64> {
        if self.verified_remap_gen == raw_remap_gen {
            return Some(self.epoch);
        }
        if self.verified_remap_gen == u64::MAX || self.len == 0 || self.overflow {
            return None;
        }
        let len = usize::from(self.len);
        for &(l0, expected_gen) in &self.slots[..len] {
            if memory_manager.l0_generation(usize::from(l0)) != expected_gen {
                return None;
            }
        }
        Some(self.epoch)
    }

    /// Resolves `raw_remap_gen`, returning [`L0ResolveOutcome::Surgical`] when
    /// `allow_surgical` holds, `surgical_purges < SURGICAL_L0_MAX_PURGES`, and
    /// only `1..=SURGICAL_L0_MAX_CHANGED` tracked L0 slots changed so callers
    /// can evict only overlapping cache entries without bumping `self.epoch`.
    /// Unrelated remaps (`0` tracked L0 slots changed) always return
    /// [`L0ResolveOutcome::Unchanged`] regardless of `allow_surgical`.
    #[inline]
    fn resolve_epoch_surgical(
        &mut self,
        memory_manager: &MemoryManager,
        raw_remap_gen: u64,
        allow_surgical: bool,
    ) -> L0ResolveOutcome {
        if self.verified_remap_gen == raw_remap_gen {
            return L0ResolveOutcome::Unchanged(self.epoch);
        }
        self.resolve_epoch_surgical_slow(memory_manager, raw_remap_gen, allow_surgical)
    }

    #[cold]
    #[inline(never)]
    fn resolve_epoch_surgical_slow(
        &mut self,
        memory_manager: &MemoryManager,
        raw_remap_gen: u64,
        allow_surgical: bool,
    ) -> L0ResolveOutcome {
        if self.verified_remap_gen == u64::MAX {
            self.epoch = raw_remap_gen;
            self.verified_remap_gen = raw_remap_gen;
            self.len = 0;
            self.overflow = false;
            self.surgical_purges = 0;
            return L0ResolveOutcome::FullReset(self.epoch);
        }
        if self.len != 0 && !self.overflow {
            let len = usize::from(self.len);
            let mut changed = [0u16; SURGICAL_L0_MAX_CHANGED];
            let mut changed_count = 0usize;
            let mut too_many = false;
            for &(l0, expected_gen) in &self.slots[..len] {
                if memory_manager.l0_generation(usize::from(l0)) != expected_gen {
                    if changed_count < SURGICAL_L0_MAX_CHANGED {
                        changed[changed_count] = l0;
                        changed_count += 1;
                    } else {
                        too_many = true;
                        break;
                    }
                }
            }
            if !too_many {
                if changed_count == 0 {
                    self.verified_remap_gen = raw_remap_gen;
                    return L0ResolveOutcome::Unchanged(self.epoch);
                }
                if allow_surgical && self.surgical_purges < SURGICAL_L0_MAX_PURGES {
                    let changed_slice = &changed[..changed_count];
                    let mut write = 0usize;
                    for read in 0..len {
                        let entry = self.slots[read];
                        if !changed_slice.contains(&entry.0) {
                            self.slots[write] = entry;
                            write += 1;
                        }
                    }
                    self.len = write as u8;
                    self.verified_remap_gen = raw_remap_gen;
                    self.surgical_purges = self.surgical_purges.saturating_add(1);
                    return L0ResolveOutcome::Surgical {
                        epoch: self.epoch,
                        changed,
                        count: changed_count as u8,
                    };
                }
            }
        }
        self.epoch = raw_remap_gen;
        self.verified_remap_gen = raw_remap_gen;
        self.len = 0;
        self.overflow = false;
        self.surgical_purges = 0;
        L0ResolveOutcome::FullReset(self.epoch)
    }

    /// Snapshots `(l0, l0_generation)` for `[gpu_va, gpu_va + size)` and its
    /// immediate `+-1` neighbor L0 slots before reading PTEs so lookahead
    /// (`<= 16 MiB < 64 MiB`) across a 64 MiB boundary records pre-read
    /// generations without racing `map`/`unmap`.
    #[inline]
    fn snapshot_va_with_neighbors(
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
    ) -> [(u16, u64); 4] {
        let end_va = gpu_va.saturating_add(size.max(1).saturating_sub(1));
        let start_l0 = gpu_va_to_l0(gpu_va);
        let end_l0 = gpu_va_to_l0(end_va);
        let prev_l0 = start_l0.saturating_sub(1);
        let next_l0 = (end_l0 + 1).min(GPU_VA_L0_COUNT - 1);
        let g_start = memory_manager.l0_generation(start_l0);
        let g_end = if end_l0 == start_l0 {
            g_start
        } else {
            memory_manager.l0_generation(end_l0)
        };
        let g_prev = if prev_l0 == start_l0 {
            g_start
        } else {
            memory_manager.l0_generation(prev_l0)
        };
        let g_next = if next_l0 == end_l0 {
            g_end
        } else {
            memory_manager.l0_generation(next_l0)
        };
        [
            (start_l0 as u16, g_start),
            (end_l0 as u16, g_end),
            (prev_l0 as u16, g_prev),
            (next_l0 as u16, g_next),
        ]
    }

    #[inline]
    fn track_l0(&mut self, l0: u16, l0_gen: u64) {
        if self.overflow {
            return;
        }
        let len = usize::from(self.len);
        for &(existing, _) in &self.slots[..len] {
            if existing == l0 {
                // Keep the earliest recorded generation so any concurrent bump
                // forces invalidation on the next remap.
                return;
            }
        }
        if len < TRACKED_L0_MAX {
            self.slots[len] = (l0, l0_gen);
            self.len = (len + 1) as u8;
        } else {
            self.overflow = true;
        }
    }

    /// Records every L0 slot spanned by `[va_base, va_end)` using pre-read
    /// generations from `snap` when available, falling back to `memory_manager`
    /// and marking `overflow` if `remap_generation` raced past `raw_remap_gen`.
    #[inline]
    fn track_va_span_with_snapshot(
        &mut self,
        memory_manager: &MemoryManager,
        va_base: u64,
        va_end: u64,
        raw_remap_gen: u64,
        snap: &[(u16, u64); 4],
    ) {
        if self.overflow || va_end <= va_base {
            return;
        }
        let start_l0 = gpu_va_to_l0(va_base);
        let end_l0 = gpu_va_to_l0(va_end - 1);
        if end_l0 < start_l0 || end_l0 - start_l0 >= TRACKED_L0_MAX {
            self.overflow = true;
            return;
        }
        for l0 in start_l0..=end_l0 {
            let l0_u16 = l0 as u16;
            let l0_gen = if snap[0].0 == l0_u16 {
                snap[0].1
            } else if snap[1].0 == l0_u16 {
                snap[1].1
            } else if snap[2].0 == l0_u16 {
                snap[2].1
            } else if snap[3].0 == l0_u16 {
                snap[3].1
            } else {
                let g = memory_manager.l0_generation(l0);
                if memory_manager.remap_generation() != raw_remap_gen {
                    self.overflow = true;
                    return;
                }
                g
            };
            self.track_l0(l0_u16, l0_gen);
        }
    }

    /// Records every L0 slot spanned by `[va_base, va_end)` for a mapping
    /// already verified at `raw_remap_gen`.
    #[inline]
    fn track_verified_va_span(
        &mut self,
        memory_manager: &MemoryManager,
        va_base: u64,
        va_end: u64,
        raw_remap_gen: u64,
    ) {
        if self.overflow || va_end <= va_base {
            return;
        }
        let start_l0 = gpu_va_to_l0(va_base);
        let end_l0 = gpu_va_to_l0(va_end - 1);
        if end_l0 < start_l0 || end_l0 - start_l0 >= TRACKED_L0_MAX {
            self.overflow = true;
            return;
        }
        for l0 in start_l0..=end_l0 {
            let l0_gen = memory_manager.l0_generation(l0);
            if memory_manager.remap_generation() != raw_remap_gen {
                self.overflow = true;
                return;
            }
            self.track_l0(l0 as u16, l0_gen);
        }
    }
}

/// Orchestrates buffer creation, binding, and synchronization for one GPU
/// channel's compute and graphics pipelines.
pub struct BufferManager {
    // -- Unaligned storage tracking --
    unaligned_storage_buffers: i32,

    /// Whether transform feedback outputs are active.
    pub has_transform_feedback_outputs: bool,

    // -- Bound state --
    /// The index buffer to bind on the host. Its range contains the one that was
    /// asked for, but is larger if `index_buffer_covering` is.
    index_buffer: IndexBuffer,
    index_buffer_covering: ContiguousRange,
    /// Bound multi-range IB span `(gpu_va, covered_size, remap_gen, cache_gen)`
    /// so `index_buffer_covered_size` skips repeat binds inside the same
    /// virtual IB pool.
    index_buffer_multi_covering: (u64, u64, u64, u64),
    index_buffer_pools: [CompactPool; IB_ENCLOSING_POOL_WAYS],
    /// 32-way MRU enclosing non-contiguous `MultiRange` index-buffer pools.
    ib_multi_pools: Box<[Option<Arc<MultiPoolEntry>>; IB_MULTI_POOL_WAYS]>,
    /// Number of populated MRU slots in `ib_multi_pools`
    /// (`0..=IB_MULTI_POOL_WAYS`), letting contiguous-IB titles skip the
    /// 32-way multi-pool scan in a single byte check.
    ib_multi_pool_count: u8,
    /// 1024-entry direct-mapped 64 KiB-granule table of enclosing non-contiguous
    /// `MultiRange` index-buffer pools behind `ib_multi_pools`.
    ib_multi_hash: Box<[Option<Arc<MultiPoolEntry>>; IB_MULTI_HASH_LEN]>,
    /// Active multi-range IB slice `(enclosing_entry, rel_offset, slice_len)`
    /// for O(1) host `BufferRange` computation in `commit_graphics_bindings`
    /// without per-draw `MultiRange` / `Box<CachedMultiSlot>` allocations.
    ib_direct_multi: Option<(Arc<MultiPoolEntry>, u64, u64)>,
    index_buffer_cached: CachedSlotImpl<IB_CACHED_SLOT_WAYS>,
    last_ib_va: (u64, u64, u64, u64),
    last_bound_ib: Option<(BufferRange, IndexType)>,
    /// Bumped whenever [`Self::set_index_buffer_range`] overrides the host index
    /// buffer outside the normal register path so `StateUpdater::require_index_range`
    /// never skips re-binding after an inline index draw.
    ib_override_gen: u64,
    /// The vertex buffers to bind on the host, like `index_buffer`.
    vertex_buffers: Vec<VertexBuffer>,
    vertex_buffers_covering: [ContiguousRange; constants::TOTAL_VERTEX_BUFFERS],
    vertex_buffers_pool: [CompactPool; constants::TOTAL_VERTEX_BUFFERS],
    vb_shared_pools: [CompactPool; VB_SHARED_POOL_WAYS],
    vertex_buffers_cached: Vec<CachedSlot>,
    last_vb_va: [(u64, u64, u64, u64); constants::TOTAL_VERTEX_BUFFERS],
    /// Descriptors of `vertex_buffers` as of the last commit.
    last_bound_vbs: [VertexBufferDescriptor; constants::TOTAL_VERTEX_BUFFERS],
    last_bound_vbs_valid: bool,
    /// How many of `last_bound_vbs` the host may still have bound. The others are
    /// empty. Covers those that were enabled as of the last time any were sent, so
    /// that the ones disabled since then are unbound with the next change.
    last_bound_vbs_len: usize,
    /// Contiguous ranges that index and vertex buffers were bound to recently, by
    /// GPU virtual address.
    contiguous_cache: Box<[ContiguousRange; CONTIGUOUS_CACHE_LEN]>,
    /// Direct-mapped cache of non-contiguous IB/VB `MultiRange` translations so
    /// page-straddling sparse/virtual sub-meshes skip repeated page-table walks
    /// and `BufferCache::create_buffer` probes.
    multi_va_cache: Box<[Option<MultiVaCacheEntry>; MULTI_VA_CACHE_LEN]>,
    /// 512-entry generation-validated contiguous GPU-VA -> CPU-PA cache for
    /// streaming UBO (and general contiguous buffer) bindings.
    ubo_contiguous_cache: Box<ContiguousRegionCache<UBO_CONTIGUOUS_CACHE_LEN>>,
    /// 1024-set 4-way compact 32-byte `Copy` table (`128 KiB`, 128 KiB granules)
    /// for UBO lookups, probed first in `resolve_gp_ubo_slot_inner` and
    /// `set_compute_uniform_buffer`.
    ubo_region_hash: Box<[[UboHashEntry; UBO_REGION_HASH_WAYS]; UBO_REGION_HASH_SETS]>,
    /// Shared `ubo_epoch` guarding every VA->PA entry in `ubo_region_hash`.
    ubo_region_hash_gen: u64,
    /// Per-L0 remap preservation domains for IB, VB, and UBO VA->PA caches.
    ib_l0: TrackedL0Domain,
    /// Monotonic generation bumped whenever `ib_l0` invalidates one or more
    /// tracked IB L0 slots (surgical or full reset), letting `StateUpdater`
    /// validate its 16-entry L0 IB cache in O(1).
    ib_l0_invalidation_gen: u64,
    vb_l0: TrackedL0Domain,
    /// Monotonic generation bumped whenever `vb_l0` invalidates one or more
    /// tracked VB L0 slots (surgical or full reset), letting `StateUpdater`
    /// validate `vb_slot_cache` in O(1) without scanning `vb_l0_slots`.
    vb_l0_invalidation_gen: u64,
    ubo_l0: TrackedL0Domain,
    /// 64-entry direct-mapped negative cache `(gpu_va, size, remap_gen)` of
    /// unmapped IB/VB GPU VAs.
    unmapped_va_cache: [(u64, u64, u64); UNMAPPED_VA_CACHE_LEN],
    /// 4-way MRU enclosing unmapped GPU VA spans `(va_base, va_end, remap_gen)`.
    unmapped_va_spans: [(u64, u64, u64); UNMAPPED_VA_SPAN_WAYS],
    /// 2048-entry generation-validated contiguous GPU-VA -> CPU-PA covering cache
    /// for index buffer offset advances within the same physical pool.
    ib_contiguous_cache: Box<ContiguousRegionCache<IB_CONTIGUOUS_CACHE_LEN>>,
    /// 1024-set 4-way compact 32-byte `Copy` table (`128 KiB`, 128 KiB granules)
    /// for index buffers, avoiding linear scans and `Arc` refcount traffic across
    /// active mesh pools.
    ib_region_hash: Box<[[UboHashEntry; IB_REGION_HASH_WAYS]; IB_REGION_HASH_SETS]>,
    /// 256-set 2-way coarse 2 MiB-granule hash (`16 KiB`) backing multi-MiB IB
    /// geometry heaps (shares `ib_region_hash_gen`).
    ib_coarse_region_hash: Box<[[UboHashEntry; COARSE_REGION_HASH_WAYS]; COARSE_REGION_HASH_SETS]>,
    /// Shared `ib_epoch` guarding every VA->PA entry in `ib_region_hash`.
    ib_region_hash_gen: u64,
    /// 1024-entry generation-validated contiguous GPU-VA -> CPU-PA covering cache
    /// for vertex buffer offset advances within the same physical pool.
    vb_contiguous_cache: Box<ContiguousRegionCache<VB_CONTIGUOUS_CACHE_LEN>>,
    /// 1024-set 4-way compact 32-byte `Copy` table (`128 KiB`, 256 KiB granules)
    /// for vertex buffers, avoiding linear scans and `Arc` refcount traffic across
    /// active mesh pools.
    vb_region_hash: Box<[[UboHashEntry; VB_REGION_HASH_WAYS]; VB_REGION_HASH_SETS]>,
    /// 256-set 2-way coarse 2 MiB-granule hash (`16 KiB`) backing multi-MiB VB
    /// vertex heaps (shares `vb_region_hash_gen`).
    vb_coarse_region_hash: Box<[[UboHashEntry; COARSE_REGION_HASH_WAYS]; COARSE_REGION_HASH_SETS]>,
    /// Shared `vb_epoch` guarding every VA->PA entry in `vb_region_hash`.
    vb_region_hash_gen: u64,
    /// 256-entry generation-validated contiguous GPU-VA -> CPU-PA covering cache
    /// for compute storage-buffer bindings.
    cp_sb_contiguous_cache: Box<ContiguousRegionCache<CP_SB_CONTIGUOUS_CACHE_LEN>>,
    /// 256-entry direct-mapped 64 KiB-granule compact 32-byte `Copy` hash table
    /// fronted in front of `cp_sb_pool` so hot compute SSBO pool lookups resolve
    /// in O(1) without scanning or rotating `cp_sb_pool`.
    cp_sb_region_hash: Box<[UboHashEntry; CP_SB_REGION_HASH_LEN]>,
    /// Shared `remap_gen` guarding every VA->PA entry in `cp_sb_region_hash`
    /// (preserved across `BufferCache::removal_generation` bumps).
    cp_sb_region_hash_gen: u64,
    /// `cp_sb_contiguous_cache` slot from the latest `cp_sb_region_hash` hit (or
    /// `UBO_HASH_NO_SLOT` when the latest hit came from `cp_sb_pool`).
    cp_sb_last_hit_cache_slot: u16,
    /// 32-way MRU enclosing contiguous pool cache for compute storage buffers.
    cp_sb_pool: [EnclosingPool; CP_SB_ENCLOSING_POOL_WAYS],
    /// 256-entry direct-mapped cache of non-contiguous compute SSBO `MultiRange`
    /// translations so sparse/multi-range SSBOs skip repeated page-table walks.
    cp_sb_multi_va_cache: Box<[Option<MultiVaCacheEntry>; CP_SB_MULTI_VA_CACHE_LEN]>,
    /// Per-slot 1-entry enclosing contiguous pool cache for compute UBOs.
    cp_ubo_pool: [CompactPool; constants::TOTAL_CP_UNIFORM_BUFFERS],
    /// Per-`(stage, slot)` 1-entry enclosing contiguous pool cache for streaming
    /// graphics UBOs.
    gp_ubo_pools: [[CompactPool; constants::TOTAL_GP_UNIFORM_BUFFERS]; constants::SHADER_STAGES],
    /// 16-way MRU shared enclosing contiguous pool cache for graphics UBOs
    /// behind `gp_ubo_pools` (`640 B`).
    gp_ubo_shared_pools: [CompactPool; GP_UBO_SHARED_POOL_WAYS],
    /// Whether [`Self::set_graphics_uniform_buffer`] defers GPU-VA -> CPU-PA
    /// translation until draw/reader resolution (`resolve_*_pending_gp_ubos`).
    /// Defaults to `false` so standalone unit tests exercising `&self` UBO
    /// getters observe eager resolution; enabled by `StateUpdater::commit_bindings`.
    lazy_gp_ubos: bool,
    /// Bitmask of graphics stages with at least one unresolved lazy UBO slot
    /// in [`Self::gp_ubo_pending_mask`], enabling a 1-instruction early exit in
    /// [`Self::resolve_active_pending_gp_ubos`] when 0 UBOs are pending.
    gp_ubo_pending_stages: u8,
    /// Latest `(gpu_va, size)` recorded for each graphics `(stage, slot)`.
    gp_ubo_pending_va:
        [[(u64, u64); constants::TOTAL_GP_UNIFORM_BUFFERS]; constants::SHADER_STAGES],
    /// Per-stage bitmask of graphics UBO slots with an unresolved lazy
    /// `(gpu_va, size)` entry in `gp_ubo_pending_va`.
    gp_ubo_pending_mask: [u32; constants::SHADER_STAGES],
    transform_feedback_buffers: Vec<BufferBounds>,

    buffer_textures: Vec<BufferTextureBinding<BufferStorageSetter>>,
    buffer_texture_arrays: Vec<BufferTextureArrayBinding<(), BufferStorageSetter>>,
    buffer_image_arrays: Vec<BufferTextureArrayBinding<(), BufferStorageSetter>>,

    ranges: Vec<BufferAssignment>,
    /// Dedicated scratch buffer for graphics storage-buffer assignments so
    /// storage and uniform assignments can be committed together in a single
    /// [`Pipeline::commit_graphics_draw_buffers`] call.
    storage_ranges: Vec<BufferAssignment>,

    // -- Per-stage bindings --
    cp_storage_buffers: BuffersPerStage,
    cp_uniform_buffers: BuffersPerStage,
    gp_storage_buffers: Vec<BuffersPerStage>,
    gp_uniform_buffers: Vec<BuffersPerStage>,
    /// Bitmask of graphics stages with at least one active storage binding.
    gp_storage_nonempty_stages: u8,
    /// Bitmask of graphics stages with at least one active uniform binding.
    gp_uniform_nonempty_stages: u8,
    /// Bumped whenever a graphics uniform buffer is bound to another range.
    gp_uniform_generation: u64,
    /// Bumped only when a graphics uniform buffer slot changes between unmapped
    /// and mapped (altering any stage's `use_mask`).
    gp_uniform_enable_mask_gen: u64,
    /// Per-`(stage, slot)` generation bumped when a graphics uniform buffer slot changes range.
    graphics_ubo_slot_gen: [[u64; constants::TOTAL_GP_UNIFORM_BUFFERS]; constants::SHADER_STAGES],
    /// The same for compute uniform buffers.
    cp_uniform_generation: u64,
    /// Per-slot generation bumped when a compute uniform buffer slot changes range
    /// (or on channel rebind).
    cp_uniform_slot_gen: [u64; constants::TOTAL_CP_UNIFORM_BUFFERS],
    /// Last graphics program applied through the non-precomputed
    /// [`Self::set_graphics_program_buffer_bindings`] fallback (ABA-safe via [`Weak`]).
    last_graphics_program: Option<Weak<CachedShaderProgram>>,
    /// Address and length of the uniform buffer sizes that came with
    /// `last_graphics_program`, or `None` if descriptors have to be set again.
    set_graphics_sizes: Option<(usize, usize)>,
    /// 128-bit content hash of the currently installed graphics buffer layout
    /// (`(0, 0)` when unset), skipping per-descriptor scans across distinct
    /// shaders that share identical buffer bindings and `ubo_used_sizes`.
    last_gp_buf_layout_hash: (u64, u64),
    /// Direct-mapped cache of recent compute programs' buffer layout hashes.
    recent_compute_programs: Box<[Option<RecentComputeProgram>; RECENT_COMPUTE_PROGRAMS]>,
    /// Last compute program whose buffer descriptors were applied via
    /// [`Self::set_compute_program_buffer_bindings_with_sizes`] (ABA-safe via
    /// [`Weak`]).
    last_compute_program: Option<Weak<CachedShaderProgram>>,
    /// Address and length of the `ubo_used_sizes` slice applied alongside
    /// `last_compute_program`, or `None` when unset or caller-ephemeral.
    last_compute_sizes: Option<(usize, usize)>,
    /// 128-bit content hash of the currently installed compute buffer layout
    /// (`(0, 0)` when unset), skipping `BuffersPerStage::set_bindings` across
    /// distinct compute shaders with identical buffer descriptors and UBO sizes.
    last_cp_buf_layout_hash: (u64, u64),

    // -- Dirty flags --
    gp_storage_buffers_dirty: bool,
    gp_uniform_buffers_dirty: bool,
    gp_storage_dirty_stages: u8,
    gp_uniform_dirty_stages: u8,
    index_buffer_dirty: bool,
    /// Bitmask of vertex buffers that changed since the last graphics commit.
    vertex_buffers_dirty_mask: u16,
    /// Bitmask of vertex buffers whose range is mapped.
    vertex_buffers_enable_mask: u32,
    transform_feedback_buffers_dirty: bool,
    rebind: bool,
    /// Like `rebind`, for the host bindings remembered by the compute stage.
    rebind_compute: bool,
    /// Monotonic generation bumped on [`Self::rebind`] and [`Self::rebind_compute`]
    /// so external channel caches (e.g. `ComputeClass`) can detect channel resets.
    rebind_gen: u64,
    /// Monotonic generation bumped only on full channel [`Self::rebind`]
    /// (not [`Self::rebind_compute`] or host-only [`Self::rebind_host_buffers`]).
    channel_rebind_gen: u64,
    /// Accumulated host storage/uniform binding indices clobbered by compute
    /// dispatches since the last graphics commit, applied lazily once at
    /// [`Self::commit_graphics_bindings`].
    pending_cp_clobber_storage: HostBindingSet,
    pending_cp_clobber_uniform: HostBindingSet,
    pending_cp_restore_gfx: bool,
    /// O(1) bitmasks of live host binding indices currently remembered in
    /// `cp_storage_buffers.last_bound_host` / `cp_uniform_buffers.last_bound_host`,
    /// letting graphics draws skip `HostBindingSet` construction and compute
    /// scans whenever `(gfx_binding_mask & cp_live_mask) == 0`.
    cp_storage_live_binding_mask: u64,
    cp_uniform_live_binding_mask: u64,
    /// Last `(sequence_number, removal_generation, virtual_modified_sequence)`
    /// synchronized for compute SSBOs/UBOs, paired with the global
    /// `force_dirty_gen` so unrelated graphics inline UBO updates do not force
    /// full compute `SyncBatch` + `resolve_write` passes on unchanged slots.
    last_cp_ssbo_sync_key: (i32, u64, i32),
    last_cp_ubo_sync_key: (i32, u64, i32),
    last_cp_ssbo_fdg: u64,
    last_cp_ubo_fdg: u64,
    /// Last presented frame on which compute SSBO/UBO buffers were touched.
    last_cp_ssbo_touch_frame: u64,
    last_cp_ubo_touch_frame: u64,
    /// Whether a compute dispatch ran since the last graphics commit, so that
    /// all bound buffers have to be checked for data to synchronize again.
    dispatched: bool,
    /// Whether transform feedback writes have to be reported again, because a
    /// compute dispatch ran since they last were.
    transform_feedback_written: bool,
    /// Last observed [`BufferCache::removal_generation`] so buffer merges/replacements
    /// automatically force a full rebind across all stages.
    last_cache_generation: u64,
    /// Last [`BufferCache::removal_generation`] verified by
    /// [`Self::commit_compute_bindings`] (allowing O(1) skip of
    /// `restore_evicted_compute_buffers` + `check_cache_generation`).
    last_cp_cache_gen: u64,
    /// [`BufferCache::eviction_generation`] that the graphics buffers were created again
    /// for, see [`Self::restore_evicted_graphics_buffers`].
    graphics_eviction_generation: u64,
    /// Same as `graphics_eviction_generation`, for the compute buffers.
    compute_eviction_generation: u64,
    /// Channel-wide cache of live physical `Arc<Buffer>`s for the current
    /// `last_cache_generation`, avoiding `BufferCache` locks and
    /// `NonOverlappingRangeList` binary searches when a slot cycles through more
    /// than [`CACHED_SLOT_WAYS`] buffers.
    phys_buf_cache: PhysBufCache,
    /// Channel-wide direct-mapped cache of resolved read-only multi-range
    /// buffers (`range.count() > 1`) for the current `last_cache_generation`.
    multi_buf_cache: Box<[Option<CachedMultiSlot>; MULTI_BUF_CACHE_LEN]>,
    /// 8-way MRU enclosing read-only [`MultiRangeBuffer`] arenas so sub-slices
    /// inside virtual IB/VB pools resolve without `BufferCache` lookups.
    recent_multi_bufs: [Option<CachedMultiBuf>; RECENT_MULTI_BUFS],
    /// Channel-wide cache of enclosing sparse [`MultiRangeBuffer`]s for
    /// writable multi-range storage buffers (`check_cache_generation` clears).
    write_multi_buf_cache: WriteMultiBufCache,
    /// Last sequence numbers and per-kind force-dirty generations synchronized,
    /// enabling O(1) skip of unaffected buffer kinds on inline UBO updates.
    last_synced_seq: i32,
    last_synced_seq_ib: i32,
    last_synced_fdg_ib: u64,
    last_synced_fdg_vb: u64,
    last_synced_fdg_ssbo: u64,
    last_synced_fdg_ubo: u64,
    last_synced_fdg_tf: u64,
    /// Compact `guest_cpu_write_gen` tag last synchronized for graphics UBOs.
    last_synced_cpu_gen: u32,
    /// Compact `guest_cpu_write_gen` tag last synchronized for compute UBOs.
    last_cp_ubo_cpu_gen: u32,
    /// Per-channel IB / VB / lazy-UBO hit-rate counters (`RYUJINX_DIAG_STATS=1`).
    diag_ib_vb: IbVbUboDiag,
}

impl BufferManager {
    /// Create a new buffer manager.
    #[must_use]
    pub fn new() -> Self {
        let mut gp_storage = Vec::with_capacity(constants::SHADER_STAGES);
        let mut gp_uniform = Vec::with_capacity(constants::SHADER_STAGES);

        for _ in 0..constants::SHADER_STAGES {
            gp_storage.push(BuffersPerStage::new(constants::TOTAL_GP_STORAGE_BUFFERS));
            gp_uniform.push(BuffersPerStage::new(constants::TOTAL_GP_UNIFORM_BUFFERS));
        }

        Self {
            unaligned_storage_buffers: 0,
            has_transform_feedback_outputs: false,
            index_buffer: IndexBuffer {
                range: MultiRange::single(PTE_UNMAPPED, 0),
                index_type: IndexType::UShort,
            },
            index_buffer_covering: ContiguousRange::NONE,
            index_buffer_multi_covering: (0, 0, u64::MAX, u64::MAX),
            index_buffer_pools: [CompactPool::EMPTY; IB_ENCLOSING_POOL_WAYS],
            ib_multi_pools: boxed_array(|| None),
            ib_multi_pool_count: 0,
            ib_multi_hash: boxed_array(|| None),
            ib_direct_multi: None,
            index_buffer_cached: CachedSlotImpl::default(),
            last_ib_va: (u64::MAX, 0, u64::MAX, u64::MAX),
            last_bound_ib: None,
            ib_override_gen: 0,
            vertex_buffers: (0..constants::TOTAL_VERTEX_BUFFERS)
                .map(|_| VertexBuffer {
                    range: MultiRange::single(PTE_UNMAPPED, 0),
                    stride: 0,
                    divisor: 0,
                })
                .collect(),
            vertex_buffers_covering: [ContiguousRange::NONE; constants::TOTAL_VERTEX_BUFFERS],
            vertex_buffers_pool: [CompactPool::EMPTY; constants::TOTAL_VERTEX_BUFFERS],
            vb_shared_pools: [CompactPool::EMPTY; VB_SHARED_POOL_WAYS],
            vertex_buffers_cached: vec![CachedSlot::default(); constants::TOTAL_VERTEX_BUFFERS],
            last_vb_va: [(u64::MAX, 0, u64::MAX, u64::MAX); constants::TOTAL_VERTEX_BUFFERS],
            last_bound_vbs: [NO_VERTEX_BUFFER; constants::TOTAL_VERTEX_BUFFERS],
            last_bound_vbs_valid: false,
            last_bound_vbs_len: 0,
            contiguous_cache: boxed_array(|| ContiguousRange::NONE),
            multi_va_cache: boxed_array(|| None),
            ubo_contiguous_cache: Box::new(ContiguousRegionCache::new()),
            ubo_region_hash: boxed_array(|| [UboHashEntry::EMPTY; UBO_REGION_HASH_WAYS]),
            ubo_region_hash_gen: u64::MAX,
            ib_l0: TrackedL0Domain::new(),
            ib_l0_invalidation_gen: 0,
            vb_l0: TrackedL0Domain::new(),
            vb_l0_invalidation_gen: 0,
            ubo_l0: TrackedL0Domain::new(),
            unmapped_va_cache: [(0, 0, u64::MAX); UNMAPPED_VA_CACHE_LEN],
            unmapped_va_spans: [(0, 0, u64::MAX); UNMAPPED_VA_SPAN_WAYS],
            ib_contiguous_cache: Box::new(ContiguousRegionCache::new()),
            ib_region_hash: boxed_array(|| [UboHashEntry::EMPTY; IB_REGION_HASH_WAYS]),
            ib_coarse_region_hash: boxed_array(|| [UboHashEntry::EMPTY; COARSE_REGION_HASH_WAYS]),
            ib_region_hash_gen: u64::MAX,
            vb_contiguous_cache: Box::new(ContiguousRegionCache::new()),
            vb_region_hash: boxed_array(|| [UboHashEntry::EMPTY; VB_REGION_HASH_WAYS]),
            vb_coarse_region_hash: boxed_array(|| [UboHashEntry::EMPTY; COARSE_REGION_HASH_WAYS]),
            vb_region_hash_gen: u64::MAX,
            cp_sb_contiguous_cache: Box::new(ContiguousRegionCache::new()),
            cp_sb_region_hash: Box::new([UboHashEntry::EMPTY; CP_SB_REGION_HASH_LEN]),
            cp_sb_region_hash_gen: u64::MAX,
            cp_sb_last_hit_cache_slot: UBO_HASH_NO_SLOT,
            cp_sb_pool: [const { EnclosingPool::EMPTY }; CP_SB_ENCLOSING_POOL_WAYS],
            cp_sb_multi_va_cache: Box::new([const { None }; CP_SB_MULTI_VA_CACHE_LEN]),
            cp_ubo_pool: [CompactPool::EMPTY; constants::TOTAL_CP_UNIFORM_BUFFERS],
            gp_ubo_pools: [[CompactPool::EMPTY; constants::TOTAL_GP_UNIFORM_BUFFERS];
                constants::SHADER_STAGES],
            gp_ubo_shared_pools: [CompactPool::EMPTY; GP_UBO_SHARED_POOL_WAYS],
            lazy_gp_ubos: false,
            gp_ubo_pending_stages: 0,
            gp_ubo_pending_va: [[(u64::MAX, 0); constants::TOTAL_GP_UNIFORM_BUFFERS];
                constants::SHADER_STAGES],
            gp_ubo_pending_mask: [0; constants::SHADER_STAGES],
            transform_feedback_buffers: vec![
                BufferBounds::new(
                    MultiRange::single(PTE_UNMAPPED, 0),
                    BufferUsageFlags::empty(),
                );
                constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS
            ],
            buffer_textures: Vec::new(),
            buffer_texture_arrays: Vec::new(),
            buffer_image_arrays: Vec::new(),
            ranges: Vec::with_capacity(
                constants::TOTAL_GP_UNIFORM_BUFFERS * constants::SHADER_STAGES + 2,
            ),
            storage_ranges: Vec::with_capacity(
                constants::TOTAL_GP_STORAGE_BUFFERS * constants::SHADER_STAGES,
            ),
            cp_storage_buffers: BuffersPerStage::new(constants::TOTAL_CP_STORAGE_BUFFERS),
            cp_uniform_buffers: BuffersPerStage::new(constants::TOTAL_CP_UNIFORM_BUFFERS),
            gp_storage_buffers: gp_storage,
            gp_uniform_buffers: gp_uniform,
            gp_storage_nonempty_stages: 0,
            gp_uniform_nonempty_stages: 0,
            gp_uniform_generation: 0,
            gp_uniform_enable_mask_gen: 0,
            graphics_ubo_slot_gen: [[0u64; constants::TOTAL_GP_UNIFORM_BUFFERS];
                constants::SHADER_STAGES],
            cp_uniform_generation: 0,
            cp_uniform_slot_gen: [0u64; constants::TOTAL_CP_UNIFORM_BUFFERS],
            last_graphics_program: None,
            set_graphics_sizes: None,
            last_gp_buf_layout_hash: (0, 0),
            recent_compute_programs: boxed_array(|| None),
            last_compute_program: None,
            last_compute_sizes: None,
            last_cp_buf_layout_hash: (0, 0),
            gp_storage_buffers_dirty: false,
            gp_uniform_buffers_dirty: false,
            gp_storage_dirty_stages: 0,
            gp_uniform_dirty_stages: 0,
            index_buffer_dirty: false,
            vertex_buffers_dirty_mask: 0,
            vertex_buffers_enable_mask: 0,
            transform_feedback_buffers_dirty: false,
            rebind: false,
            rebind_compute: false,
            rebind_gen: 0,
            channel_rebind_gen: 0,
            pending_cp_clobber_storage: HostBindingSet::default(),
            pending_cp_clobber_uniform: HostBindingSet::default(),
            pending_cp_restore_gfx: false,
            cp_storage_live_binding_mask: 0,
            cp_uniform_live_binding_mask: 0,
            last_cp_ssbo_sync_key: (i32::MIN, u64::MAX, i32::MIN),
            last_cp_ubo_sync_key: (i32::MIN, u64::MAX, i32::MIN),
            last_cp_ssbo_fdg: u64::MAX,
            last_cp_ubo_fdg: u64::MAX,
            last_cp_ssbo_touch_frame: u64::MAX,
            last_cp_ubo_touch_frame: u64::MAX,
            dispatched: false,
            transform_feedback_written: false,
            last_cache_generation: 0,
            last_cp_cache_gen: u64::MAX,
            graphics_eviction_generation: 0,
            compute_eviction_generation: 0,
            phys_buf_cache: PhysBufCache::new(),
            multi_buf_cache: boxed_array(|| None),
            recent_multi_bufs: [const { None }; RECENT_MULTI_BUFS],
            write_multi_buf_cache: WriteMultiBufCache::new(),
            last_synced_seq: i32::MIN,
            last_synced_seq_ib: i32::MIN,
            last_synced_fdg_ib: 0,
            last_synced_fdg_vb: 0,
            last_synced_fdg_ssbo: 0,
            last_synced_fdg_ubo: 0,
            last_synced_fdg_tf: 0,
            last_synced_cpu_gen: 0,
            last_cp_ubo_cpu_gen: 0,
            diag_ib_vb: IbVbUboDiag::new(),
        }
    }

    /// Whether any storage buffers have unaligned offsets.
    #[must_use]
    pub const fn has_unaligned_storage_buffers(&self) -> bool {
        self.unaligned_storage_buffers > 0
    }

    /// Clones the uniform-buffer binding bounds (graphics per-stage and
    /// compute) into a detached `BufferManager`.
    ///
    /// Shader translation (`ShaderCache::get_graphics_shader`) constructs
    /// `GpuAccessor`s that hold an `Arc<BufferManager>` and query only the
    /// uniform-buffer addresses/sizes/use-masks. The C# `GpuAccessor` reads
    /// those through the live channel `BufferManager`; translation runs
    /// synchronously inside `GetGraphicsShader`, so a snapshot taken at call
    /// time observes exactly the same state. This method produces that
    /// snapshot for callers that hold the live manager by `&mut` reference.
    #[must_use]
    pub fn clone_uniform_binding_state(&self) -> Self {
        let mut snapshot = Self::new();

        for stage in 0..constants::SHADER_STAGES {
            for index in 0..constants::TOTAL_GP_UNIFORM_BUFFERS {
                snapshot.gp_uniform_buffers[stage].buffers[index] =
                    self.gp_uniform_buffers[stage].buffers[index].clone();
            }
            snapshot.gp_uniform_buffers[stage].use_mask = self.gp_uniform_buffers[stage].use_mask;
        }

        for index in 0..constants::TOTAL_CP_UNIFORM_BUFFERS {
            snapshot.cp_uniform_buffers.buffers[index] =
                self.cp_uniform_buffers.buffers[index].clone();
        }
        snapshot.cp_uniform_buffers.use_mask = self.cp_uniform_buffers.use_mask;

        snapshot
    }

    // -----------------------------------------------------------------------
    // Contiguous fast-path / multi-range virtual buffer translation
    // -----------------------------------------------------------------------

    /// Translates `[gpu_va, gpu_va + size)` using the O(1) contiguous cache
    /// fast path when mapped pages are physically contiguous and already cached,
    /// falling back to `translate_contiguous` + `ensure_physical_buffer_arc`,
    /// or `BufferCache::translate_and_create_multi_buffers` when non-contiguous.
    #[inline]
    fn translate_buffer_range(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
    ) -> MultiRange {
        let remap_gen = memory_manager.remap_generation();
        let cache_gen = buffer_cache.removal_generation();
        self.translate_buffer_range_with_gens(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            stage,
            remap_gen,
            cache_gen,
        )
        .0
    }

    /// Same as [`Self::translate_buffer_range`], reusing caller-sampled
    /// `(remap_gen, cache_gen)` and returning `(range, post_cache_gen)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn translate_buffer_range_with_gens(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
        remap_gen: u64,
        cache_gen: u64,
    ) -> (MultiRange, u64) {
        let ubo_epoch = self.resolve_ubo_epoch(memory_manager, remap_gen);
        let (range, post_cache_gen, _, _) = self.translate_buffer_range_with_gens_and_slot(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            stage,
            remap_gen,
            ubo_epoch,
            cache_gen,
        );
        (range, post_cache_gen)
    }

    /// Ensures [`Self::ubo_region_hash`] matches `ubo_epoch`, clearing it once
    /// on tracked L0 remap transitions (never on `BufferCache::removal_generation`).
    #[inline]
    fn ensure_ubo_region_hash_gen(&mut self, ubo_epoch: u64) {
        if self.ubo_region_hash_gen != ubo_epoch {
            self.reset_ubo_region_hash(ubo_epoch);
        }
    }

    #[cold]
    #[inline(never)]
    fn invalidate_ubo_l0_slots(&mut self, epoch: u64, changed: &[u16]) {
        self.ubo_contiguous_cache
            .invalidate_l0_slots(epoch, changed);
        if self.ubo_region_hash_gen == epoch {
            for set in &mut *self.ubo_region_hash {
                for entry in set {
                    if va_span_overlaps_l0s(entry.va_base, entry.va_end, changed) {
                        *entry = UboHashEntry::EMPTY;
                    }
                }
            }
            for stage_pools in &mut self.gp_ubo_pools {
                for pool in stage_pools {
                    if va_span_overlaps_l0s(pool.va_base, pool.va_end, changed) {
                        pool.clear();
                    }
                }
            }
            for pool in &mut self.gp_ubo_shared_pools {
                if va_span_overlaps_l0s(pool.va_base, pool.va_end, changed) {
                    pool.clear();
                }
            }
            for pool in &mut self.cp_ubo_pool {
                if va_span_overlaps_l0s(pool.va_base, pool.va_end, changed) {
                    pool.clear();
                }
            }
        }
        for stage in &mut self.gp_uniform_buffers {
            for lva in &mut stage.last_ubo_va {
                if lva.0 != u64::MAX
                    && lva.2 == epoch
                    && va_span_overlaps_l0s(lva.0, lva.0.saturating_add(lva.1.max(1)), changed)
                {
                    *lva = (u64::MAX, 0, u64::MAX, u64::MAX);
                }
            }
        }
        for lva in &mut self.cp_uniform_buffers.last_ubo_va {
            if lva.0 != u64::MAX
                && lva.2 == epoch
                && va_span_overlaps_l0s(lva.0, lva.0.saturating_add(lva.1.max(1)), changed)
            {
                *lva = (u64::MAX, 0, u64::MAX, u64::MAX);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn reset_ubo_region_hash(&mut self, ubo_epoch: u64) {
        self.ubo_region_hash
            .fill([UboHashEntry::EMPTY; UBO_REGION_HASH_WAYS]);
        for stage_pools in &mut self.gp_ubo_pools {
            stage_pools.fill(CompactPool::EMPTY);
        }
        self.gp_ubo_shared_pools.fill(CompactPool::EMPTY);
        self.cp_ubo_pool.fill(CompactPool::EMPTY);
        self.ubo_region_hash_gen = ubo_epoch;
    }

    /// Ensures [`Self::ib_region_hash`] matches `ib_epoch`, clearing it once
    /// on tracked L0 remap transitions (never on `BufferCache::removal_generation`).
    #[inline]
    fn ensure_ib_region_hash_gen(&mut self, ib_epoch: u64) {
        if self.ib_region_hash_gen != ib_epoch {
            self.reset_ib_region_hash(ib_epoch);
        }
    }

    /// Monotonic generation bumped whenever `ib_l0` invalidates one or more
    /// tracked IB L0 slots (surgical or full reset).
    #[inline]
    #[must_use]
    pub(crate) const fn ib_l0_invalidation_gen(&self) -> u64 {
        self.ib_l0_invalidation_gen
    }

    /// Resolves `remap_gen` for the IB domain, performing surgical
    /// per-L0 invalidation when only `1..=SURGICAL_L0_MAX_CHANGED` tracked IB
    /// L0 slots changed and the IB cache is compact.
    #[inline]
    pub(crate) fn resolve_ib_epoch(
        &mut self,
        memory_manager: &MemoryManager,
        remap_gen: u64,
    ) -> u64 {
        if let Some(ep) = self.ib_l0.peek_verified_epoch(remap_gen) {
            return ep;
        }
        let allow_surgical = self.ib_contiguous_cache.len <= SURGICAL_L0_MAX_CACHE_LEN
            && usize::from(self.ib_contiguous_cache.tombstone_count) <= IB_CONTIGUOUS_CACHE_LEN / 4;
        match self
            .ib_l0
            .resolve_epoch_surgical(memory_manager, remap_gen, allow_surgical)
        {
            L0ResolveOutcome::Unchanged(epoch) => epoch,
            L0ResolveOutcome::FullReset(epoch) => {
                self.ib_l0_invalidation_gen = self.ib_l0_invalidation_gen.wrapping_add(1);
                epoch
            }
            L0ResolveOutcome::Surgical {
                epoch,
                changed,
                count,
            } => {
                self.ib_l0_invalidation_gen = self.ib_l0_invalidation_gen.wrapping_add(1);
                self.invalidate_ib_l0_slots(epoch, &changed[..usize::from(count)]);
                epoch
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn invalidate_ib_l0_slots(&mut self, epoch: u64, changed: &[u16]) {
        self.ib_contiguous_cache.invalidate_l0_slots(epoch, changed);
        if self.ib_region_hash_gen == epoch {
            for set in &mut *self.ib_region_hash {
                for entry in set {
                    if va_span_overlaps_l0s(entry.va_base, entry.va_end, changed) {
                        *entry = UboHashEntry::EMPTY;
                    }
                }
            }
            for set in &mut *self.ib_coarse_region_hash {
                for entry in set {
                    if va_span_overlaps_l0s(entry.va_base, entry.va_end, changed) {
                        *entry = UboHashEntry::EMPTY;
                    }
                }
            }
            for pool in &mut self.index_buffer_pools {
                if va_span_overlaps_l0s(pool.va_base, pool.va_end, changed) {
                    pool.clear();
                }
            }
        }
        let multi_live = usize::from(self.ib_multi_pool_count);
        if multi_live != 0 {
            let mut write = 0usize;
            for read in 0..multi_live {
                let keep = self.ib_multi_pools[read].as_deref().is_some_and(|e| {
                    e.remap_gen == epoch && !va_span_overlaps_l0s(e.gpu_va, e.req_end, changed)
                });
                if keep {
                    if write != read {
                        self.ib_multi_pools[write] = self.ib_multi_pools[read].take();
                    }
                    write += 1;
                } else {
                    self.ib_multi_pools[read] = None;
                }
            }
            self.ib_multi_pool_count = write as u8;
            for slot in &mut *self.ib_multi_hash {
                if slot.as_deref().is_some_and(|e| {
                    e.remap_gen != epoch || va_span_overlaps_l0s(e.gpu_va, e.req_end, changed)
                }) {
                    *slot = None;
                }
            }
        }
        if self.ib_direct_multi.as_ref().is_some_and(|(e, _, _)| {
            e.remap_gen == epoch && va_span_overlaps_l0s(e.gpu_va, e.req_end, changed)
        }) {
            self.ib_direct_multi = None;
        }
        if self.index_buffer_covering.remap_gen == epoch
            && self.index_buffer_covering.verified_size != 0
            && va_span_overlaps_l0s(
                self.index_buffer_covering.gpu_va,
                self.index_buffer_covering
                    .gpu_va
                    .saturating_add(self.index_buffer_covering.verified_size),
                changed,
            )
        {
            self.index_buffer_covering = ContiguousRange::NONE;
        }
        if self.index_buffer_multi_covering.2 == epoch
            && self.index_buffer_multi_covering.1 != 0
            && va_span_overlaps_l0s(
                self.index_buffer_multi_covering.0,
                self.index_buffer_multi_covering
                    .0
                    .saturating_add(self.index_buffer_multi_covering.1),
                changed,
            )
        {
            self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
        }
        if self.last_ib_va.0 != u64::MAX
            && self.last_ib_va.2 == epoch
            && va_span_overlaps_l0s(
                self.last_ib_va.0,
                self.last_ib_va.0.saturating_add(self.last_ib_va.1.max(1)),
                changed,
            )
        {
            self.last_ib_va = (u64::MAX, 0, u64::MAX, u64::MAX);
        }
    }

    /// Monotonic generation bumped whenever the VB L0 remap domain performs a
    /// surgical or full invalidation, allowing `StateUpdater` to validate
    /// `vb_slot_cache` in O(1) without scanning `vb_l0_slots`.
    #[inline]
    #[must_use]
    pub const fn vb_l0_invalidation_gen(&self) -> u64 {
        self.vb_l0_invalidation_gen
    }

    /// Tracks `[va_start, va_end)` in the VB L0 remap domain so remapping an
    /// adjacent stopping page past a clamped vertex buffer invalidates
    /// [`Self::vb_l0_invalidation_gen`].
    #[inline]
    pub(crate) fn track_vb_l0_span(
        &mut self,
        memory_manager: &MemoryManager,
        va_start: u64,
        va_end: u64,
        remap_gen: u64,
    ) {
        self.vb_l0
            .track_verified_va_span(memory_manager, va_start, va_end, remap_gen);
    }

    /// Resolves `remap_gen` for the VB domain, performing surgical
    /// per-L0 invalidation when only `1..=SURGICAL_L0_MAX_CHANGED` tracked VB
    /// L0 slots changed and the VB cache is compact.
    #[inline]
    pub(crate) fn resolve_vb_epoch(
        &mut self,
        memory_manager: &MemoryManager,
        remap_gen: u64,
    ) -> u64 {
        if let Some(ep) = self.vb_l0.peek_verified_epoch(remap_gen) {
            return ep;
        }
        let allow_surgical = self.vb_contiguous_cache.len <= SURGICAL_L0_MAX_CACHE_LEN
            && usize::from(self.vb_contiguous_cache.tombstone_count) <= VB_CONTIGUOUS_CACHE_LEN / 4;
        match self
            .vb_l0
            .resolve_epoch_surgical(memory_manager, remap_gen, allow_surgical)
        {
            L0ResolveOutcome::Unchanged(epoch) => epoch,
            L0ResolveOutcome::FullReset(epoch) => {
                self.vb_l0_invalidation_gen = self.vb_l0_invalidation_gen.wrapping_add(1);
                epoch
            }
            L0ResolveOutcome::Surgical {
                epoch,
                changed,
                count,
            } => {
                self.vb_l0_invalidation_gen = self.vb_l0_invalidation_gen.wrapping_add(1);
                self.invalidate_vb_l0_slots(epoch, &changed[..usize::from(count)]);
                epoch
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn invalidate_vb_l0_slots(&mut self, epoch: u64, changed: &[u16]) {
        self.vb_contiguous_cache.invalidate_l0_slots(epoch, changed);
        if self.vb_region_hash_gen == epoch {
            for set in &mut *self.vb_region_hash {
                for entry in set {
                    if va_span_overlaps_l0s(entry.va_base, entry.va_end, changed) {
                        *entry = UboHashEntry::EMPTY;
                    }
                }
            }
            for set in &mut *self.vb_coarse_region_hash {
                for entry in set {
                    if va_span_overlaps_l0s(entry.va_base, entry.va_end, changed) {
                        *entry = UboHashEntry::EMPTY;
                    }
                }
            }
            for pool in &mut self.vertex_buffers_pool {
                if va_span_overlaps_l0s(pool.va_base, pool.va_end, changed) {
                    pool.clear();
                }
            }
            for pool in &mut self.vb_shared_pools {
                if va_span_overlaps_l0s(pool.va_base, pool.va_end, changed) {
                    pool.clear();
                }
            }
        }
        for covering in &mut self.vertex_buffers_covering {
            if covering.remap_gen == epoch
                && covering.verified_size != 0
                && va_span_overlaps_l0s(
                    covering.gpu_va,
                    covering.gpu_va.saturating_add(covering.verified_size),
                    changed,
                )
            {
                *covering = ContiguousRange::NONE;
            }
        }
        for lva in &mut self.last_vb_va {
            if lva.0 != u64::MAX
                && lva.2 == epoch
                && va_span_overlaps_l0s(lva.0, lva.0.saturating_add(lva.1.max(1)), changed)
            {
                *lva = (u64::MAX, 0, u64::MAX, u64::MAX);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn reset_ib_region_hash(&mut self, ib_epoch: u64) {
        self.ib_region_hash
            .fill([UboHashEntry::EMPTY; IB_REGION_HASH_WAYS]);
        self.ib_coarse_region_hash
            .fill([UboHashEntry::EMPTY; COARSE_REGION_HASH_WAYS]);
        self.index_buffer_pools.fill(CompactPool::EMPTY);
        self.ib_region_hash_gen = ib_epoch;
    }

    /// Ensures [`Self::vb_region_hash`] matches `vb_epoch`, clearing it once
    /// on tracked L0 remap transitions (never on `BufferCache::removal_generation`).
    #[inline]
    fn ensure_vb_region_hash_gen(&mut self, vb_epoch: u64) {
        if self.vb_region_hash_gen != vb_epoch {
            self.reset_vb_region_hash(vb_epoch);
        }
    }

    #[cold]
    #[inline(never)]
    fn reset_vb_region_hash(&mut self, vb_epoch: u64) {
        self.vb_region_hash
            .fill([UboHashEntry::EMPTY; VB_REGION_HASH_WAYS]);
        self.vb_coarse_region_hash
            .fill([UboHashEntry::EMPTY; COARSE_REGION_HASH_WAYS]);
        self.vertex_buffers_pool.fill(CompactPool::EMPTY);
        self.vb_shared_pools.fill(CompactPool::EMPTY);
        self.vb_region_hash_gen = vb_epoch;
    }

    /// Ensures `Self::cp_sb_region_hash` matches `remap_gen`, clearing it once
    /// on remap transitions (preserved across `BufferCache::removal_generation`).
    #[inline]
    fn ensure_cp_sb_region_hash_gen(&mut self, remap_gen: u64) {
        if self.cp_sb_region_hash_gen != remap_gen {
            self.reset_cp_sb_region_hash(remap_gen);
        }
    }

    #[cold]
    #[inline(never)]
    fn reset_cp_sb_region_hash(&mut self, remap_gen: u64) {
        self.cp_sb_region_hash.fill(UboHashEntry::EMPTY);
        self.cp_sb_region_hash_gen = remap_gen;
        self.cp_sb_last_hit_cache_slot = UBO_HASH_NO_SLOT;
    }

    /// Pre-populates up to [`MAX_CP_SB_HASH_FILL_GRANULES`] 64 KiB granules
    /// anchored around `focus_va` into [`Self::cp_sb_region_hash`] from
    /// `cp_sb_contiguous_cache[slot_idx]`.
    #[inline]
    fn fill_cp_sb_region_hash(&mut self, slot_idx: usize, focus_va: u64, cur_frame: u64) {
        let () = UboHashEntry::CHECK_SIZE;
        let meta = self.cp_sb_contiguous_cache.hot_meta[slot_idx];
        let (va_base, va_end, pa_base) = (meta.va_base, meta.va_end, meta.pa_base);
        if va_end <= va_base {
            return;
        }
        let remap_gen = self.cp_sb_contiguous_cache.remap_gen;
        self.ensure_cp_sb_region_hash_gen(remap_gen);
        let slot_u16 = u16::try_from(slot_idx).unwrap_or(UBO_HASH_NO_SLOT);
        let frame_tag = (cur_frame & 0x7FFF_FFFF) as u32;
        let entry = UboHashEntry {
            va_base,
            va_end,
            pa_base,
            last_touch_frame: frame_tag,
            cache_slot: slot_u16,
        };
        let first_granule = va_base >> 16;
        let last_granule = (va_end - 1) >> 16;
        let total = last_granule.saturating_sub(first_granule) + 1;
        let (start_granule, count) = if total <= MAX_CP_SB_HASH_FILL_GRANULES {
            (first_granule, total)
        } else {
            let focus_granule = (focus_va >> 16).clamp(first_granule, last_granule);
            let max_start = last_granule + 1 - MAX_CP_SB_HASH_FILL_GRANULES;
            let start = focus_granule
                .saturating_sub(4)
                .clamp(first_granule, max_start);
            (start, MAX_CP_SB_HASH_FILL_GRANULES)
        };
        for g in 0..count {
            let hslot = cp_sb_region_hash_slot((start_granule + g) << 16);
            self.cp_sb_region_hash[hslot] = entry;
        }
    }

    /// Probes the direct-mapped [`Self::cp_sb_region_hash`] for `[gpu_va, req_end)`,
    /// returning `(pa, va_end, cslot, buf_valid)` on hit. When `require_valid_buf`
    /// is `true`, rejects entries whose backing host buffer was dropped by a
    /// `cache_gen` bump so callers without `&mut BufferCache` fall back cleanly.
    #[inline]
    fn lookup_cp_sb_region_hash(
        &mut self,
        gpu_va: u64,
        req_end: u64,
        remap_gen: u64,
        cache_gen: u64,
        cur_frame: u64,
        require_valid_buf: bool,
    ) -> Option<(u64, u64, Option<usize>, bool)> {
        if self.cp_sb_region_hash_gen != remap_gen {
            return None;
        }
        let hslot = cp_sb_region_hash_slot(gpu_va);
        let e = &mut self.cp_sb_region_hash[hslot];
        if !e.contains(gpu_va, req_end) {
            return None;
        }
        let pa = e.pa_base + (gpu_va - e.va_base);
        let e_va = e.va_base;
        let e_pa = e.pa_base;
        let e_end = e.va_end;
        let cslot = usize::from(e.cache_slot);
        let frame_tag = (cur_frame & 0x7FFF_FFFF) as u32;
        let need_touch = e.last_touch_frame != frame_tag;
        let slot_matches_va = Self::region_cache_slot_matches_va(
            &self.cp_sb_contiguous_cache,
            cslot,
            gpu_va,
            req_end,
            e_va,
            e_pa,
            remap_gen,
        );
        let buf_valid =
            slot_matches_va && self.cp_sb_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen;
        if require_valid_buf && !buf_valid {
            return None;
        }
        if need_touch && buf_valid {
            e.last_touch_frame = frame_tag;
            self.cp_sb_contiguous_cache
                .touch_entry(cslot, cache_gen, cur_frame);
        }
        self.cp_sb_last_hit_cache_slot = if slot_matches_va {
            u16::try_from(cslot).unwrap_or(UBO_HASH_NO_SLOT)
        } else {
            UBO_HASH_NO_SLOT
        };
        Some((pa, e_end, slot_matches_va.then_some(cslot), buf_valid))
    }

    /// Pre-warms `cp_storage_buffers.cached[index]` from the buffer identified by
    /// the latest `cp_sb_region_hash` / `cp_sb_pool` lookup.
    #[inline]
    fn seed_cp_sb_slot_from_last_hit(&mut self, index: usize, pa: u64, size: u64, cache_gen: u64) {
        if self.cp_storage_buffers.cached[index].covers_single_range(cache_gen, pa, size) {
            return;
        }
        let cslot = usize::from(self.cp_sb_last_hit_cache_slot);
        if let Some(buf) = self.cp_sb_contiguous_cache.buf_for_gen(cslot, cache_gen) {
            self.cp_storage_buffers.cached[index].seed_buf(
                buf,
                pa,
                size,
                cache_gen,
                BOUND_KIND_SSBO,
            );
            return;
        }
        if let Some(buf) = self.cp_sb_pool[0].buf_for_gen(cache_gen) {
            self.cp_storage_buffers.cached[index].seed_buf(
                buf,
                pa,
                size,
                cache_gen,
                BOUND_KIND_SSBO,
            );
        }
    }

    /// Returns whether `cache[slot]` still holds the same linear VA->PA mapping
    /// `(va_base, pa_base)` at `remap_gen` covering `[gpu_va, req_end)`.
    #[inline]
    fn region_cache_slot_matches_va<const N: usize>(
        cache: &ContiguousRegionCache<N>,
        slot: usize,
        gpu_va: u64,
        req_end: u64,
        va_base: u64,
        pa_base: u64,
        remap_gen: u64,
    ) -> bool {
        if slot >= usize::from(cache.len) || cache.remap_gen != remap_gen {
            return false;
        }
        let meta = cache.hot_meta[slot];
        meta.va_base <= gpu_va
            && req_end <= meta.va_end
            && meta.va_base.wrapping_sub(va_base) == meta.pa_base.wrapping_sub(pa_base)
    }

    /// Returns whether `cache[slot]` holds the same linear mapping
    /// `(va_base, pa_base)` at `remap_gen` covering `[gpu_va, req_end)` AND
    /// has a live backing [`Arc<Buffer>`] verified for `cache_gen`.
    #[inline]
    fn region_cache_slot_matches<const N: usize>(
        cache: &ContiguousRegionCache<N>,
        slot: usize,
        gpu_va: u64,
        req_end: u64,
        va_base: u64,
        pa_base: u64,
        remap_gen: u64,
        cache_gen: u64,
    ) -> bool {
        if slot >= usize::from(cache.len) || cache.remap_gen != remap_gen {
            return false;
        }
        let meta = cache.hot_meta[slot];
        meta.buf_gen == cache_gen
            && meta.va_base <= gpu_va
            && req_end <= meta.va_end
            && meta.va_base.wrapping_sub(va_base) == meta.pa_base.wrapping_sub(pa_base)
    }

    /// Returns whether `ubo_contiguous_cache[slot]` still holds the same linear
    /// VA->PA mapping `(va_base, pa_base)` at `ubo_epoch` covering `[gpu_va, req_end)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn ubo_cache_slot_matches_va(
        &self,
        slot: usize,
        gpu_va: u64,
        req_end: u64,
        va_base: u64,
        pa_base: u64,
        ubo_epoch: u64,
    ) -> bool {
        Self::region_cache_slot_matches_va(
            &self.ubo_contiguous_cache,
            slot,
            gpu_va,
            req_end,
            va_base,
            pa_base,
            ubo_epoch,
        )
    }

    /// Ensures a live physical [`Buffer`] covers `[pa, pa + size)` after a
    /// VA->PA cache hit whose cached [`Arc<Buffer>`] handle was invalidated by
    /// an earlier `BufferCache::removal_generation` change.
    #[cold]
    #[inline(never)]
    fn refresh_va_hit_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        pa: u64,
        size: u64,
        stage: BufferStage,
    ) -> (u64, Option<Arc<Buffer>>) {
        let buf = self.ensure_physical_buffer_arc(buffer_cache, pa, size, stage);
        let post_cache_gen = buffer_cache.removal_generation();
        (post_cache_gen, buf)
    }

    /// Like [`Self::translate_buffer_range_with_gens`], accepting a pre-resolved
    /// `ubo_epoch` and also returning the domain-local `post_ubo_epoch` and
    /// `Some((pa, slot_idx, was_new_or_extended))` when resolved through
    /// `self.ubo_contiguous_cache`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn translate_buffer_range_with_gens_and_slot(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
        remap_gen: u64,
        ubo_epoch: u64,
        cache_gen: u64,
    ) -> (MultiRange, u64, u64, Option<(u64, usize, bool)>) {
        if gpu_va == 0 {
            return (
                MultiRange::single(PTE_UNMAPPED, size),
                cache_gen,
                ubo_epoch,
                None,
            );
        }
        if size == 0 {
            let pre_snap = TrackedL0Domain::snapshot_va_with_neighbors(memory_manager, gpu_va, 1);
            let range = buffer_cache.translate_and_create_buffer(memory_manager, gpu_va, 0, stage);
            let post_cache_gen = buffer_cache.removal_generation();
            let post_ubo_epoch = self.resolve_ubo_epoch(memory_manager, remap_gen);
            self.ubo_l0.track_va_span_with_snapshot(
                memory_manager,
                gpu_va,
                gpu_va.saturating_add(1),
                remap_gen,
                &pre_snap,
            );
            return (range, post_cache_gen, post_ubo_epoch, None);
        }
        if let Some(req_end) = gpu_va.checked_add(size) {
            let cur_frame = buffer_cache.frame_number();
            if let Some((pa, slot_idx)) = self
                .ubo_contiguous_cache
                .lookup_with_index(gpu_va, req_end, ubo_epoch, cache_gen, cur_frame)
            {
                let mut post_cache_gen = cache_gen;
                if self.ubo_contiguous_cache.hot_meta[slot_idx].buf_gen != cache_gen {
                    let (refreshed_gen, refreshed_buf) =
                        self.refresh_va_hit_buffer(buffer_cache, pa, size, stage);
                    post_cache_gen = refreshed_gen;
                    if let Some(ref buf) = refreshed_buf {
                        let _ = self.ubo_contiguous_cache.refresh_slot_buf(
                            slot_idx,
                            buf,
                            post_cache_gen,
                            cur_frame,
                        );
                    }
                }
                return (
                    MultiRange::single(pa, size),
                    post_cache_gen,
                    ubo_epoch,
                    Some((pa, slot_idx, false)),
                );
            }
            let pre_snap =
                TrackedL0Domain::snapshot_va_with_neighbors(memory_manager, gpu_va, size);
            if let Some((pa, slot_idx)) = self.ubo_contiguous_cache.try_extend_with_index(
                memory_manager,
                gpu_va,
                req_end,
                ubo_epoch,
                cache_gen,
                cur_frame,
            ) {
                let meta = self.ubo_contiguous_cache.hot_meta[slot_idx];
                self.ubo_l0.track_va_span_with_snapshot(
                    memory_manager,
                    meta.va_base,
                    meta.va_end,
                    remap_gen,
                    &pre_snap,
                );
                return (
                    MultiRange::single(pa, size),
                    cache_gen,
                    ubo_epoch,
                    Some((pa, slot_idx, true)),
                );
            }
        }
        self.translate_buffer_range_slow(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            stage,
            remap_gen,
        )
    }

    #[cold]
    #[inline(never)]
    fn translate_buffer_range_slow(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
        remap_gen: u64,
    ) -> (MultiRange, u64, u64, Option<(u64, usize, bool)>) {
        #[cfg(test)]
        {
            self.ubo_contiguous_cache.misses += 1;
        }
        let pre_snap = TrackedL0Domain::snapshot_va_with_neighbors(memory_manager, gpu_va, size);
        let contiguous_pa = usize::try_from(size)
            .ok()
            .and_then(|sz| memory_manager.translate_contiguous(gpu_va, sz));
        if let Some(pa) = contiguous_pa {
            let buf = self.ensure_physical_buffer_arc(buffer_cache, pa, size, stage);
            let post_cache_gen = buffer_cache.removal_generation();
            let post_ubo_epoch = self.resolve_ubo_epoch(memory_manager, remap_gen);
            let slot_hit = buf.and_then(|buf| {
                let cur_frame = buffer_cache.frame_number();
                self.ubo_contiguous_cache
                    .insert_with_lookahead(
                        gpu_va,
                        size,
                        pa,
                        buf,
                        post_ubo_epoch,
                        post_cache_gen,
                        cur_frame,
                        Some(memory_manager),
                        UBO_INSERT_LOOKAHEAD_MIN_BUF,
                        UBO_INSERT_LOOKAHEAD_MAX,
                    )
                    .map(|slot_idx| (pa, slot_idx, true))
            });
            let (va_base, va_end) = slot_hit.map_or_else(
                || (gpu_va, gpu_va.saturating_add(size.max(1))),
                |(_, slot_idx, _)| {
                    let meta = self.ubo_contiguous_cache.hot_meta[slot_idx];
                    (meta.va_base, meta.va_end)
                },
            );
            self.ubo_l0.track_va_span_with_snapshot(
                memory_manager,
                va_base,
                va_end,
                remap_gen,
                &pre_snap,
            );
            (
                MultiRange::single(pa, size),
                post_cache_gen,
                post_ubo_epoch,
                slot_hit,
            )
        } else {
            let range = buffer_cache.translate_and_create_multi_buffers(
                memory_manager,
                gpu_va,
                size,
                stage,
            );
            let post_cache_gen = buffer_cache.removal_generation();
            let post_ubo_epoch = self.resolve_ubo_epoch(memory_manager, remap_gen);
            self.ubo_l0.track_va_span_with_snapshot(
                memory_manager,
                gpu_va,
                gpu_va.saturating_add(size.max(1)),
                remap_gen,
                &pre_snap,
            );
            (range, post_cache_gen, post_ubo_epoch, None)
        }
    }

    /// Makes sure that one buffer contains `[pa, pa + size)`, and that it is in
    /// `phys_buf_cache` for whatever looks for it next.
    #[inline]
    fn ensure_physical_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        pa: u64,
        size: u64,
        stage: BufferStage,
    ) {
        let _ = self.ensure_physical_buffer_arc(buffer_cache, pa, size, stage);
    }

    /// Same as [`Self::ensure_physical_buffer`], returning the covering
    /// [`Arc<Buffer>`] when present (acquiring `BufferCache::buffers` at most once).
    #[inline]
    fn ensure_physical_buffer_arc(
        &mut self,
        buffer_cache: &mut BufferCache,
        pa: u64,
        size: u64,
        stage: BufferStage,
    ) -> Option<Arc<Buffer>> {
        if self.last_cache_generation == buffer_cache.removal_generation() {
            if let Some(buf) = self.phys_buf_cache.find(pa, size) {
                // Same as `create_buffer` does: graphics commits do not report it.
                buf.touch_used_frame(buffer_cache.frame_number());
                return Some(Arc::clone(buf));
            }
        }
        let buf = buffer_cache.create_and_get_buffer_arc(pa, size, stage);
        let found = buf.fully_contains(pa, size).then_some(buf);
        // If that replaced buffers, `check_cache_generation` is going to clear
        // everything that is cached.
        if self.last_cache_generation == buffer_cache.removal_generation() {
            if let Some(ref buf) = found {
                self.phys_buf_cache.insert(pa, buf);
            }
        }
        found
    }

    /// Finds a `ContiguousRange` that covers `[gpu_va, gpu_va + size)`, starting
    /// from what is already known about `gpu_va`, which `bound` (the range that is
    /// being replaced) may be part of.
    ///
    /// Only the pages that were not checked before are looked up. Returns `None`
    /// for a range that is empty, not contiguous, or not completely mapped.
    fn find_contiguous_range(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
        bound: &ContiguousRange,
    ) -> Option<ContiguousRange> {
        if gpu_va == 0 || size == 0 {
            return None;
        }
        // Sampled before the lookups, so that a remap in the meantime makes the
        // result outdated.
        let remap_gen = memory_manager.remap_generation();
        let cache_gen = buffer_cache.removal_generation();
        let slot = contiguous_cache_hash(gpu_va);
        let known = [bound, &self.contiguous_cache[slot]]
            .into_iter()
            .filter(|range| range.is_current(gpu_va, remap_gen, cache_gen))
            .max_by_key(|range| range.verified_size)
            .copied();
        if let Some(known) = known {
            if known.verified_size >= size {
                return Some(known);
            }
        }

        let verified_size = known.map_or(0, |known| known.verified_size);
        let tail_va = gpu_va.checked_add(verified_size)?;
        let tail_size = usize::try_from(size - verified_size).ok()?;
        let tail_pa = memory_manager.translate_contiguous(tail_va, tail_size)?;
        let pa = known.map_or(tail_pa, |known| known.pa);
        if tail_pa != pa + verified_size {
            return None;
        }

        self.ensure_physical_buffer(buffer_cache, pa, size, stage);
        let range = ContiguousRange {
            gpu_va,
            verified_size: size,
            pa,
            remap_gen,
            cache_gen: buffer_cache.removal_generation(),
        };
        self.contiguous_cache[slot] = range;
        Some(range)
    }

    /// Resolves `[gpu_va, gpu_va + size)` for an index or vertex buffer slot that
    /// has `bound` as its covering range. Returns the range to bind on the host,
    /// the new covering one ([`ContiguousRange::NONE`] if there is none), and
    /// whether the translation hit [`Self::multi_va_cache`].
    ///
    /// All of the covering range is bound: draws that use another part of it do
    /// not have to bind anything then.
    #[inline]
    fn translate_covering_range(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
        bound: &ContiguousRange,
    ) -> (MultiRange, ContiguousRange, bool) {
        if let Some(covering) =
            self.find_contiguous_range(buffer_cache, memory_manager, gpu_va, size, stage, bound)
        {
            let range = MultiRange::single(covering.pa, covering.verified_size);
            return (range, covering, false);
        }
        if gpu_va != 0 && size != 0 {
            let remap_gen = memory_manager.remap_generation();
            let cache_gen = buffer_cache.removal_generation();
            let slot = multi_va_cache_slot(gpu_va, size);
            if let Some(entry) = &self.multi_va_cache[slot] {
                if entry.gpu_va == gpu_va
                    && entry.size == size
                    && entry.remap_gen == remap_gen
                    && entry.cache_gen == cache_gen
                {
                    return (entry.range.clone(), ContiguousRange::NONE, true);
                }
            }
            let range = buffer_cache.translate_and_create_multi_buffers(
                memory_manager,
                gpu_va,
                size,
                stage,
            );
            let post_cache_gen = buffer_cache.removal_generation();
            self.multi_va_cache[slot] = Some(MultiVaCacheEntry {
                gpu_va,
                size,
                remap_gen,
                cache_gen: post_cache_gen,
                range: range.clone(),
            });
            return (range, ContiguousRange::NONE, false);
        }
        let range = self.translate_buffer_range(buffer_cache, memory_manager, gpu_va, size, stage);
        (range, ContiguousRange::NONE, false)
    }

    /// Same as [`Self::translate_buffer_range`] for a storage buffer, which is
    /// unbound when it has no size.
    #[inline]
    fn translate_storage_buffer_range(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
    ) -> MultiRange {
        if size == 0 {
            return MultiRange::single(PTE_UNMAPPED, 0);
        }
        self.translate_buffer_range(buffer_cache, memory_manager, gpu_va, size, stage)
    }

    // -----------------------------------------------------------------------
    // Index buffer
    // -----------------------------------------------------------------------

    /// Returns `true` if `[gpu_va, gpu_va + size)` is cached as unmapped for
    /// `remap_gen` (exact direct-mapped hit or inside an enclosing unmapped span).
    #[inline]
    fn is_cached_unmapped(&self, gpu_va: u64, size: u64, remap_gen: u64) -> bool {
        if self.unmapped_va_cache[unmapped_va_slot(gpu_va, size)] == (gpu_va, size, remap_gen) {
            return true;
        }
        if size == 0 {
            for &(va_base, va_end, rgen) in &self.unmapped_va_spans {
                if rgen == remap_gen && gpu_va >= va_base && gpu_va < va_end {
                    return true;
                }
            }
        } else if let Some(req_end) = gpu_va.checked_add(size) {
            for &(va_base, va_end, rgen) in &self.unmapped_va_spans {
                if rgen == remap_gen && gpu_va >= va_base && req_end <= va_end {
                    return true;
                }
            }
        }
        false
    }

    /// Records `[gpu_va, gpu_va + size)` as unmapped for `remap_gen`.
    #[inline]
    fn record_unmapped_va(&mut self, gpu_va: u64, size: u64, remap_gen: u64) {
        self.unmapped_va_cache[unmapped_va_slot(gpu_va, size)] = (gpu_va, size, remap_gen);
        let span = if size == 0 {
            let page_base = gpu_va & !CONTIGUOUS_PAGE_MASK;
            page_base
                .checked_add(CONTIGUOUS_PAGE_SIZE)
                .map(|page_end| (page_base, page_end))
        } else {
            gpu_va.checked_add(size).map(|req_end| (gpu_va, req_end))
        };
        if let Some((va_base, va_end)) = span {
            if let Some(way) = self.unmapped_va_spans.iter().position(|&(b, e, r)| {
                r == remap_gen && ((va_base <= b && va_end >= e) || (b <= va_base && e >= va_end))
            }) {
                let (b, e, _) = self.unmapped_va_spans[way];
                if way != 0 {
                    self.unmapped_va_spans[..=way].rotate_right(1);
                }
                self.unmapped_va_spans[0] = (b.min(va_base), e.max(va_end), remap_gen);
            } else {
                self.unmapped_va_spans.rotate_right(1);
                self.unmapped_va_spans[0] = (va_base, va_end, remap_gen);
            }
        }
    }

    /// Binds an unmapped range to the index buffer slot.
    #[inline]
    fn bind_unmapped_ib(&mut self, key: (u64, u64, u64, u64), size: u64) {
        self.last_ib_va = key;
        self.index_buffer_covering = ContiguousRange::NONE;
        self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
        self.ib_direct_multi = None;
        if !is_single_range(&self.index_buffer.range, PTE_UNMAPPED, size) {
            self.index_buffer.range.set_single(PTE_UNMAPPED, size);
            self.index_buffer_cached.invalidate_range();
            self.index_buffer_dirty = true;
        }
    }

    /// Binds an unmapped range to vertex buffer slot `index`.
    #[inline]
    fn bind_unmapped_vb(&mut self, index: usize, key: (u64, u64, u64, u64), size: u64) {
        self.last_vb_va[index] = key;
        self.vertex_buffers_covering[index] = ContiguousRange::NONE;
        self.vertex_buffers_enable_mask &= !(1u32 << index);
        let vb = &mut self.vertex_buffers[index];
        if !is_single_range(&vb.range, PTE_UNMAPPED, size) {
            vb.range.set_single(PTE_UNMAPPED, size);
            self.vertex_buffers_cached[index].invalidate_range();
            self.vertex_buffers_dirty_mask |= 1u16 << index;
        }
    }

    /// Inserts or updates a non-contiguous virtual IB pool entry at MRU way `0`
    /// of [`Self::ib_multi_pools`] and across 64 KiB granules anchored around
    /// `focus_va` (plus the base granule `gpu_va`) in [`Self::ib_multi_hash`],
    /// replacing any enclosed entry.
    #[inline]
    fn record_ib_multi_pool(
        &mut self,
        gpu_va: u64,
        req_end: u64,
        focus_va: u64,
        remap_gen: u64,
        cache_gen: u64,
        range: &MultiRange,
    ) -> Arc<MultiPoolEntry> {
        let entry = Arc::new(MultiPoolEntry {
            gpu_va,
            req_end,
            mapped_size: range.total_size(),
            remap_gen,
            cache_gen,
            range: range.clone(),
            enclosing_mb: OnceLock::new(),
            sync_seq: AtomicI32::new(i32::MIN),
            kind_fdg: AtomicU64::new(u64::MAX),
            mod_seq: AtomicI32::new(i32::MIN),
            virtual_mod_seq: AtomicI32::new(i32::MIN),
            last_touched_frame: AtomicU64::new(u64::MAX),
        });
        if req_end > gpu_va {
            let first_granule = gpu_va >> 16;
            let last_granule = (req_end - 1) >> 16;
            let total = last_granule.saturating_sub(first_granule) + 1;
            let (start_granule, count) = if total <= MAX_MULTI_HASH_FILL_GRANULES {
                (first_granule, total)
            } else {
                let focus_granule = (focus_va >> 16).clamp(first_granule, last_granule);
                let max_start = last_granule + 1 - MAX_MULTI_HASH_FILL_GRANULES;
                let start = focus_granule
                    .saturating_sub(8)
                    .clamp(first_granule, max_start);
                (start, MAX_MULTI_HASH_FILL_GRANULES)
            };
            if start_granule != first_granule {
                let hslot = ib_multi_hash_slot(first_granule << 16);
                let keep_existing = self.ib_multi_hash[hslot].as_ref().is_some_and(|e| {
                    e.remap_gen == remap_gen
                        && e.cache_gen == cache_gen
                        && e.gpu_va <= gpu_va
                        && e.req_end >= req_end
                });
                if !keep_existing {
                    self.ib_multi_hash[hslot] = Some(Arc::clone(&entry));
                }
            }
            for g in 0..count {
                let hslot = ib_multi_hash_slot((start_granule + g) << 16);
                let keep_existing = self.ib_multi_hash[hslot].as_ref().is_some_and(|e| {
                    e.remap_gen == remap_gen
                        && e.cache_gen == cache_gen
                        && e.gpu_va <= gpu_va
                        && e.req_end >= req_end
                });
                if !keep_existing {
                    self.ib_multi_hash[hslot] = Some(Arc::clone(&entry));
                }
            }
        }
        let mut live = usize::from(self.ib_multi_pool_count);
        if live != 0
            && self.ib_multi_pools[0]
                .as_deref()
                .is_some_and(|e| e.remap_gen != remap_gen)
        {
            for slot in &mut self.ib_multi_pools[..live] {
                *slot = None;
            }
            live = 0;
            self.ib_multi_pool_count = 0;
        }
        if let Some(way) = self.ib_multi_pools[..live].iter().position(|slot| {
            slot.as_ref().is_some_and(|e| {
                e.remap_gen == remap_gen && gpu_va <= e.gpu_va && req_end >= e.req_end
            })
        }) {
            if way != 0 {
                self.ib_multi_pools[..=way].rotate_right(1);
            }
            self.ib_multi_pools[0] = Some(Arc::clone(&entry));
            return entry;
        }
        if live < IB_MULTI_POOL_WAYS {
            self.ib_multi_pools[..=live].rotate_right(1);
            self.ib_multi_pools[0] = Some(Arc::clone(&entry));
            self.ib_multi_pool_count = (live + 1) as u8;
        } else {
            self.ib_multi_pools.rotate_right(1);
            self.ib_multi_pools[0] = Some(Arc::clone(&entry));
        }
        entry
    }

    /// Applies an enclosing virtual multi-range IB hit directly from `entry`,
    /// avoiding `Vec<MemoryRange>` allocation whenever `entry.enclosing_mb` is
    /// already cached or the slice fits within a single mapped sub-range.
    #[inline]
    fn apply_ib_multi_entry_hit(
        &mut self,
        key: (u64, u64, u64, u64),
        gpu_va: u64,
        size: u64,
        remap_gen: u64,
        cache_gen: u64,
        entry: Arc<MultiPoolEntry>,
    ) -> (u64, u64) {
        let rel_off = gpu_va - entry.gpu_va;
        if entry.range.count() > 1 && !entry.range.is_unmapped() {
            match classify_multi_slice(&entry.range, entry.mapped_size, rel_off, size) {
                MultiSliceKind::SingleMapped(pa, sub_sz) => {
                    return self.apply_ib_multi_resolved(
                        key,
                        gpu_va,
                        size,
                        remap_gen,
                        cache_gen,
                        entry.gpu_va,
                        entry.req_end,
                        MultiRange::single(pa, sub_sz),
                        None,
                    );
                }
                MultiSliceKind::Unmapped => {
                    return self.apply_ib_multi_resolved(
                        key,
                        gpu_va,
                        size,
                        remap_gen,
                        cache_gen,
                        entry.gpu_va,
                        entry.req_end,
                        MultiRange::single(PTE_UNMAPPED, size),
                        None,
                    );
                }
                MultiSliceKind::Multi(take) => {
                    let (covered, direct_take) = if gpu_va == entry.gpu_va {
                        (entry.req_end - entry.gpu_va, entry.mapped_size)
                    } else {
                        (size, take)
                    };
                    if entry.enclosing_mb.get().is_some() {
                        self.last_ib_va = key;
                        self.index_buffer_covering = ContiguousRange::NONE;
                        self.index_buffer_multi_covering = (gpu_va, covered, remap_gen, cache_gen);
                        let same_direct = self.ib_direct_multi.as_ref().is_some_and(
                            |(cur_e, cur_off, cur_len)| {
                                Arc::ptr_eq(cur_e, &entry)
                                    && *cur_off == rel_off
                                    && *cur_len == direct_take
                            },
                        );
                        if !same_direct {
                            if self.index_buffer.range.count() <= 1 {
                                self.index_buffer.range = entry.range.clone();
                            }
                            self.ib_direct_multi = Some((entry, rel_off, direct_take));
                            self.index_buffer_cached.invalidate_range();
                            self.index_buffer_dirty = true;
                        }
                        return (cache_gen, covered);
                    }
                    let (entry_va, entry_end, range) =
                        Self::slice_ib_multi_entry(&entry, gpu_va, size);
                    return self.apply_ib_multi_resolved(
                        key,
                        gpu_va,
                        size,
                        remap_gen,
                        cache_gen,
                        entry_va,
                        entry_end,
                        range,
                        Some((entry, rel_off, direct_take)),
                    );
                }
            }
        }
        let (entry_va, entry_end, range) = Self::slice_ib_multi_entry(&entry, gpu_va, size);
        self.apply_ib_multi_resolved(
            key, gpu_va, size, remap_gen, cache_gen, entry_va, entry_end, range, None,
        )
    }

    /// Applies an enclosing virtual multi-range IB hit `(entry_va, entry_end, range)`
    /// for `(gpu_va, size)`, returning `(cache_gen, covered_size)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn apply_ib_multi_resolved(
        &mut self,
        key: (u64, u64, u64, u64),
        gpu_va: u64,
        size: u64,
        remap_gen: u64,
        cache_gen: u64,
        entry_va: u64,
        entry_end: u64,
        range: MultiRange,
        direct_multi: Option<(Arc<MultiPoolEntry>, u64, u64)>,
    ) -> (u64, u64) {
        self.last_ib_va = key;
        if gpu_va == entry_va {
            let covered = entry_end - entry_va;
            self.index_buffer_covering = ContiguousRange::NONE;
            self.index_buffer_multi_covering = (gpu_va, covered, remap_gen, cache_gen);
            self.ib_direct_multi = if range.count() > 1 && !range.is_unmapped() {
                direct_multi
            } else {
                None
            };
            if self.index_buffer.range != range {
                self.index_buffer.range = range;
                self.index_buffer_cached.invalidate_range();
                self.index_buffer_dirty = true;
            }
            return (cache_gen, covered);
        }
        if range.count() == 1 && !range.is_unmapped() {
            let sub = range.get_sub_range(0);
            let pa = sub.address();
            let sub_sz = sub.size();
            self.ib_direct_multi = None;
            self.index_buffer_covering = if sub_sz >= size {
                ContiguousRange {
                    gpu_va,
                    verified_size: sub_sz,
                    pa,
                    remap_gen,
                    cache_gen,
                }
            } else {
                ContiguousRange::NONE
            };
            self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
            if !is_single_range(&self.index_buffer.range, pa, sub_sz) {
                self.index_buffer.range = range;
                self.index_buffer_cached.invalidate_range();
                if self.last_cache_generation == cache_gen
                    && !self
                        .index_buffer_cached
                        .covers_single_range(cache_gen, pa, sub_sz)
                {
                    if let Some(buf) = self.phys_buf_cache.find(pa, sub_sz) {
                        self.index_buffer_cached.seed_buf(
                            buf,
                            pa,
                            sub_sz,
                            cache_gen,
                            BOUND_KIND_IB,
                        );
                    }
                }
                self.index_buffer_dirty = true;
            }
        } else {
            self.index_buffer_covering = ContiguousRange::NONE;
            self.index_buffer_multi_covering = if range.is_unmapped() {
                (0, 0, u64::MAX, u64::MAX)
            } else {
                (gpu_va, size, remap_gen, cache_gen)
            };
            self.ib_direct_multi = if range.count() > 1 && !range.is_unmapped() {
                direct_multi
            } else {
                None
            };
            if self.index_buffer.range != range {
                self.index_buffer.range = range;
                self.index_buffer_cached.invalidate_range();
                self.index_buffer_dirty = true;
            }
        }
        let covered = self.index_buffer_covered_size(gpu_va, remap_gen, cache_gen);
        (cache_gen, covered)
    }

    /// Slices `(gpu_va, size)` out of a matching [`MultiPoolEntry`] without
    /// cloning the enclosing pool entry.
    #[inline]
    fn slice_ib_multi_entry(
        entry: &MultiPoolEntry,
        gpu_va: u64,
        size: u64,
    ) -> (u64, u64, MultiRange) {
        let range = if gpu_va == entry.gpu_va {
            entry.range.clone()
        } else {
            slice_multi_range_trimmed(&entry.range, entry.mapped_size, gpu_va - entry.gpu_va, size)
        };
        (entry.gpu_va, entry.req_end, range)
    }

    /// Looks up `[gpu_va, req_end)` in ways `2..` of [`Self::index_buffer_pools`]
    /// by VA->PA (caller guarantees `ib_region_hash_gen == remap_gen` and ways
    /// `0..2` were already checked), promoting any hit to way `0` and returning
    /// its physical address.
    #[inline]
    fn lookup_ib_pool_tail(
        &mut self,
        gpu_va: u64,
        req_end: u64,
        remap_gen: u64,
        cache_gen: u64,
        cur_frame: u64,
        frame_tag: u32,
    ) -> Option<u64> {
        if let Some(rel) = self.index_buffer_pools[2..]
            .iter()
            .position(|pool| pool.contains_va(gpu_va, req_end))
        {
            self.index_buffer_pools[..=rel + 2].rotate_right(1);
            let pool = &mut self.index_buffer_pools[0];
            let pa = pool.pa_base + (gpu_va - pool.va_base);
            if pool.last_touch_frame != frame_tag {
                let cslot = usize::from(pool.cache_slot);
                if Self::region_cache_slot_matches(
                    &self.ib_contiguous_cache,
                    cslot,
                    gpu_va,
                    req_end,
                    pool.va_base,
                    pool.pa_base,
                    remap_gen,
                    cache_gen,
                ) {
                    self.ib_contiguous_cache
                        .touch_entry(cslot, cache_gen, cur_frame);
                    pool.last_touch_frame = frame_tag;
                } else if self.index_buffer_cached.covers_single_range(
                    cache_gen,
                    pa,
                    req_end - gpu_va,
                ) {
                    self.index_buffer_cached.touch_used_frame(cur_frame);
                    pool.last_touch_frame = frame_tag;
                } else if self.last_cache_generation == cache_gen {
                    if let Some(buf) = self.phys_buf_cache.peek(pa, req_end - gpu_va) {
                        buf.touch_used_frame(cur_frame);
                        pool.last_touch_frame = frame_tag;
                    }
                }
            }
            return Some(pa);
        }
        None
    }

    /// Inserts or updates `ib_contiguous_cache[slot_idx]` at MRU way `0` of
    /// [`Self::index_buffer_pools`] with zero `Arc` traffic, reusing any
    /// existing linear way (caller guarantees `ib_region_hash_gen == ib_epoch`).
    #[inline]
    fn record_ib_pool(&mut self, slot_idx: usize) {
        let meta = self.ib_contiguous_cache.hot_meta[slot_idx];
        if let Some(way) = self
            .index_buffer_pools
            .iter()
            .position(|pool| pool.same_linear_va(meta.va_base, meta.va_end, meta.pa_base))
        {
            if way != 0 {
                self.index_buffer_pools[..=way].rotate_right(1);
            }
            self.index_buffer_pools[0].set_meta_from_cache(&self.ib_contiguous_cache, slot_idx);
            return;
        }
        self.index_buffer_pools.rotate_right(1);
        self.index_buffer_pools[0].set_meta_from_cache(&self.ib_contiguous_cache, slot_idx);
    }

    /// Resolves or extends `[gpu_va, req_end)` in [`Self::ib_contiguous_cache`]
    /// in O(1) without linearly scanning all 2,048 slots on cold `ib_slow`
    /// misses.
    ///
    /// Returns immediately on any direct `last_hit`, `va_hint`,
    /// `ib_region_hash`, or `large_slots` containment hit before probing
    /// remaining candidate sources, deduplicating extension candidates in O(1)
    /// via a stack bitset (capped at 48 candidates).
    #[inline]
    fn lookup_or_extend_ib_contiguous_fast(
        &mut self,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        req_end: u64,
        remap_gen: u64,
        cache_gen: u64,
        cur_frame: u64,
    ) -> Option<(u64, usize)> {
        const { assert!(IB_CONTIGUOUS_CACHE_LEN <= 2048) };
        let cache = &mut *self.ib_contiguous_cache;
        let len = usize::from(cache.len);
        if len == 0 || cache.remap_gen != remap_gen {
            return None;
        }
        let last_u16 = cache.last_hit;
        let last = usize::from(last_u16);
        if let Some(hit) = cache.lookup_slot(last, gpu_va, req_end, remap_gen, cache_gen, cur_frame)
        {
            return Some(hit);
        }
        let h_a = cache.va_hint_for(gpu_va);
        let h_b = cache.va_hint_for(req_end.saturating_sub(1));
        let h_c = cache.va_hint_for(gpu_va.saturating_sub(1u64 << VA_HINT_SHIFT));
        let h_d = cache.va_hint_for(req_end);
        let large_slots = cache.large_slots;
        let large_len = usize::from(cache.large_len);
        let region_hash = &self.ib_region_hash;
        let region_hash_valid = self.ib_region_hash_gen == remap_gen;

        let mut seen = [0u64; 32];
        let mut cands = [UBO_HASH_NO_SLOT; 48];
        let mut n_cands = 0usize;
        if last < len {
            seen[last >> 6] |= 1u64 << (last & 63);
            cands[0] = last_u16;
            n_cands = 1;
        }
        {
            let mut probe_slot = |slot_u16: u16| -> Option<(u64, usize)> {
                let idx = usize::from(slot_u16);
                if idx >= len {
                    return None;
                }
                let bit = 1u64 << (idx & 63);
                if (seen[idx >> 6] & bit) != 0 {
                    return None;
                }
                seen[idx >> 6] |= bit;
                if let Some(hit) =
                    cache.lookup_slot(idx, gpu_va, req_end, remap_gen, cache_gen, cur_frame)
                {
                    return Some(hit);
                }
                if n_cands < cands.len() {
                    cands[n_cands] = slot_u16;
                    n_cands += 1;
                }
                None
            };
            for slot_u16 in h_a.into_iter().chain(h_b).chain(h_c).chain(h_d) {
                if let Some(hit) = probe_slot(slot_u16) {
                    return Some(hit);
                }
            }
            if region_hash_valid {
                for probe_va in [
                    gpu_va,
                    gpu_va.saturating_sub(1u64 << IB_REGION_HASH_SHIFT),
                    req_end,
                ] {
                    for entry in region_hash[ib_region_hash_set(probe_va)] {
                        if entry.va_end != 0 {
                            if let Some(hit) = probe_slot(entry.cache_slot) {
                                return Some(hit);
                            }
                        }
                    }
                }
            }
            for &slot_u16 in &large_slots[..large_len] {
                if let Some(hit) = probe_slot(slot_u16) {
                    return Some(hit);
                }
            }
        }
        Self::try_extend_candidates(
            cache,
            memory_manager,
            &cands[..n_cands],
            gpu_va,
            req_end,
            cache_gen,
            cur_frame,
        )
    }

    /// Resolves or extends `[gpu_va, req_end)` in [`Self::vb_contiguous_cache`]
    /// in O(1) without linearly scanning all 1,024 slots on cold `vb_slow`
    /// misses.
    #[inline]
    fn lookup_or_extend_vb_contiguous_fast(
        &mut self,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        req_end: u64,
        remap_gen: u64,
        cache_gen: u64,
        cur_frame: u64,
    ) -> Option<(u64, usize)> {
        const { assert!(VB_CONTIGUOUS_CACHE_LEN <= 1024) };
        let cache = &mut *self.vb_contiguous_cache;
        let len = usize::from(cache.len);
        if len == 0 || cache.remap_gen != remap_gen {
            return None;
        }
        let last_u16 = cache.last_hit;
        let last = usize::from(last_u16);
        if let Some(hit) = cache.lookup_slot(last, gpu_va, req_end, remap_gen, cache_gen, cur_frame)
        {
            return Some(hit);
        }
        let h_a = cache.va_hint_for(gpu_va);
        let h_b = cache.va_hint_for(req_end.saturating_sub(1));
        let h_c = cache.va_hint_for(gpu_va.saturating_sub(1u64 << VA_HINT_SHIFT));
        let h_d = cache.va_hint_for(req_end);
        let large_slots = cache.large_slots;
        let large_len = usize::from(cache.large_len);
        let region_hash = &self.vb_region_hash;
        let region_hash_valid = self.vb_region_hash_gen == remap_gen;

        let mut seen = [0u64; 16];
        let mut cands = [UBO_HASH_NO_SLOT; 48];
        let mut n_cands = 0usize;
        if last < len {
            seen[last >> 6] |= 1u64 << (last & 63);
            cands[0] = last_u16;
            n_cands = 1;
        }
        {
            let mut probe_slot = |slot_u16: u16| -> Option<(u64, usize)> {
                let idx = usize::from(slot_u16);
                if idx >= len {
                    return None;
                }
                let bit = 1u64 << (idx & 63);
                if (seen[idx >> 6] & bit) != 0 {
                    return None;
                }
                seen[idx >> 6] |= bit;
                if let Some(hit) =
                    cache.lookup_slot(idx, gpu_va, req_end, remap_gen, cache_gen, cur_frame)
                {
                    return Some(hit);
                }
                if n_cands < cands.len() {
                    cands[n_cands] = slot_u16;
                    n_cands += 1;
                }
                None
            };
            for slot_u16 in h_a.into_iter().chain(h_b).chain(h_c).chain(h_d) {
                if let Some(hit) = probe_slot(slot_u16) {
                    return Some(hit);
                }
            }
            if region_hash_valid {
                for probe_va in [
                    gpu_va,
                    gpu_va.saturating_sub(1u64 << VB_REGION_HASH_SHIFT),
                    req_end,
                ] {
                    for entry in region_hash[vb_region_hash_set(probe_va)] {
                        if entry.va_end != 0 {
                            if let Some(hit) = probe_slot(entry.cache_slot) {
                                return Some(hit);
                            }
                        }
                    }
                }
            }
            for &slot_u16 in &large_slots[..large_len] {
                if let Some(hit) = probe_slot(slot_u16) {
                    return Some(hit);
                }
            }
        }
        Self::try_extend_candidates(
            cache,
            memory_manager,
            &cands[..n_cands],
            gpu_va,
            req_end,
            cache_gen,
            cur_frame,
        )
    }

    #[inline]
    fn try_extend_candidates<const N: usize>(
        cache: &mut ContiguousRegionCache<N>,
        memory_manager: &MemoryManager,
        cands: &[u16],
        gpu_va: u64,
        req_end: u64,
        cache_gen: u64,
        cur_frame: u64,
    ) -> Option<(u64, usize)> {
        if req_end > CONTIGUOUS_GPU_VA_LIMIT {
            return None;
        }
        let needed_base = gpu_va & !CONTIGUOUS_PAGE_MASK;
        let needed_end = (req_end + CONTIGUOUS_PAGE_MASK) & !CONTIGUOUS_PAGE_MASK;
        if needed_end <= cache.min_va.saturating_sub(CONTIGUOUS_MAX_LOOKAHEAD)
            || needed_base >= cache.max_va.saturating_add(CONTIGUOUS_MAX_LOOKAHEAD)
        {
            return None;
        }
        for &slot_u16 in cands {
            match cache.try_extend_entry(
                usize::from(slot_u16),
                memory_manager,
                gpu_va,
                req_end,
                needed_base,
                needed_end,
                cache_gen,
                cur_frame,
            ) {
                ExtendOutcome::Continue => {}
                ExtendOutcome::Stop => return None,
                ExtendOutcome::Extended(pa, slot_idx) => return Some((pa, slot_idx)),
            }
        }
        None
    }

    /// Set the index buffer from a GPU virtual address.
    ///
    /// Only binds it on the host again if the range bound there does not contain
    /// the new one, see `ContiguousRange`.
    pub fn set_index_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        index_type: IndexType,
    ) {
        let remap_gen = memory_manager.remap_generation();
        let ib_epoch = self.resolve_ib_epoch(memory_manager, remap_gen);
        let cache_gen = buffer_cache.removal_generation();
        let cur_frame = buffer_cache.frame_number();
        let _ = self.set_index_buffer_fast(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            size,
            index_type,
            remap_gen,
            ib_epoch,
            cache_gen,
            cur_frame,
        );
    }

    /// Same as [`Self::set_index_buffer`] using caller-sampled
    /// `(remap_gen, ib_epoch, cache_gen, cur_frame)` and guest declared
    /// `max_limit` (`>= size`), returning `(post_cache_gen, covered_size, post_ib_epoch)`.
    ///
    /// When hitting a whole-buffer-clean enclosing contiguous pool, expands the
    /// bound range up to `min(pool.va_end - gpu_va, max_limit)` on Draw 1 so
    /// subsequent draws from the same IB base with larger
    /// `first_index + index_count` hit `is_index_range_set_with_gens` in O(1)
    /// while preserving OOB clamping.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn set_index_buffer_fast(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        max_limit: u64,
        index_type: IndexType,
        remap_gen: u64,
        ib_epoch: u64,
        cache_gen: u64,
        cur_frame: u64,
    ) -> (u64, u64, u64) {
        if self.index_buffer.index_type != index_type {
            self.index_buffer.index_type = index_type;
            self.index_buffer_dirty = true;
        }

        let key = (gpu_va, size, ib_epoch, cache_gen);
        if self.last_ib_va == key {
            if self.diag_ib_vb.enabled {
                self.diag_ib_vb.ib_same += 1;
            }
            let covered = self.index_buffer_covered_size(gpu_va, remap_gen, cache_gen);
            return (cache_gen, covered, ib_epoch);
        }
        let bound = self.index_buffer_covering;
        if bound.covers(gpu_va, size, ib_epoch, cache_gen) {
            if self.diag_ib_vb.enabled {
                self.diag_ib_vb.ib_same += 1;
            }
            self.last_ib_va = key;
            return (cache_gen, bound.verified_size, ib_epoch);
        }
        let (m_va, m_size, m_remap, m_cache) = self.index_buffer_multi_covering;
        if m_va == gpu_va
            && size != 0
            && size <= m_size
            && m_remap == ib_epoch
            && m_cache == cache_gen
        {
            if self.diag_ib_vb.enabled {
                self.diag_ib_vb.ib_same += 1;
            }
            self.last_ib_va = key;
            return (cache_gen, m_size, ib_epoch);
        }

        self.set_index_buffer_pool_or_miss(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            max_limit,
            bound,
            key,
            remap_gen,
            ib_epoch,
            cache_gen,
            cur_frame,
        )
    }

    /// Outlined pool/hash/miss path for [`Self::set_index_buffer_fast`],
    /// keeping `StateUpdater::update_index_buffer_state`'s L0-hit path compact
    /// in I-cache.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn set_index_buffer_pool_or_miss(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        max_limit: u64,
        bound: ContiguousRange,
        key: (u64, u64, u64, u64),
        remap_gen: u64,
        ib_epoch: u64,
        cache_gen: u64,
        cur_frame: u64,
    ) -> (u64, u64, u64) {
        let allow_granular_scan = gpu_va == self.last_ib_va.0;

        if gpu_va == 0 {
            if self.diag_ib_vb.enabled {
                self.diag_ib_vb.ib_unmap_hit += 1;
            }
            self.bind_unmapped_ib(key, size);
            return (cache_gen, 0, ib_epoch);
        }
        if size == 0 {
            if self.is_cached_unmapped(gpu_va, 0, remap_gen) {
                if self.diag_ib_vb.enabled {
                    self.diag_ib_vb.ib_unmap_hit += 1;
                }
                self.ib_l0.track_verified_va_span(
                    memory_manager,
                    gpu_va,
                    gpu_va.saturating_add(1),
                    remap_gen,
                );
                self.bind_unmapped_ib(key, 0);
                return (cache_gen, 0, ib_epoch);
            }
            let pre_snap = TrackedL0Domain::snapshot_va_with_neighbors(memory_manager, gpu_va, 1);
            if memory_manager.translate(gpu_va) == PTE_UNMAPPED {
                self.record_unmapped_va(gpu_va, 0, remap_gen);
                self.ib_l0.track_va_span_with_snapshot(
                    memory_manager,
                    gpu_va,
                    gpu_va.saturating_add(1),
                    remap_gen,
                    &pre_snap,
                );
                if self.diag_ib_vb.enabled {
                    self.diag_ib_vb.ib_unmap_hit += 1;
                }
                self.bind_unmapped_ib(key, 0);
                return (cache_gen, 0, ib_epoch);
            }
        }

        // Fast O(1) MRU way-0 + 1024x4 compact 128 KiB region-hash + ways 1..16
        // lookup ahead of cold multi-pool, unmapped, and contiguous-cache paths.
        let clamped_limit = max_limit.min(i32::MAX as u64).max(size);
        let frame_tag = (cur_frame & 0x7FFF_FFFF) as u32;
        if size != 0 {
            if let Some(req_end) = gpu_va.checked_add(size) {
                self.ensure_ib_region_hash_gen(ib_epoch);
                let pool_hit = if self.index_buffer_pools[0].contains_va(gpu_va, req_end) {
                    true
                } else if self.index_buffer_pools[1].contains_va(gpu_va, req_end) {
                    self.index_buffer_pools.swap(0, 1);
                    true
                } else {
                    false
                };
                if pool_hit {
                    if self.diag_ib_vb.enabled {
                        self.diag_ib_vb.ib_pool_hit += 1;
                    }
                    #[cfg(test)]
                    {
                        self.ib_contiguous_cache.hits += 1;
                    }
                    let (pa, pool_va_base, pool_pa_base, cslot, pool_cache_gen, pool_touch_frame) = {
                        let pool = &self.index_buffer_pools[0];
                        (
                            pool.pa_base + (gpu_va - pool.va_base),
                            pool.va_base,
                            pool.pa_base,
                            usize::from(pool.cache_slot),
                            pool.cache_gen,
                            pool.last_touch_frame,
                        )
                    };
                    let mut matched_cslot_opt: Option<bool> = None;
                    let mut check_matched =
                        |cache: &ContiguousRegionCache<IB_CONTIGUOUS_CACHE_LEN>| {
                            *matched_cslot_opt.get_or_insert_with(|| {
                                Self::region_cache_slot_matches_va(
                                    cache,
                                    cslot,
                                    gpu_va,
                                    req_end,
                                    pool_va_base,
                                    pool_pa_base,
                                    ib_epoch,
                                )
                            })
                        };
                    let slot_covers = self
                        .index_buffer_cached
                        .covers_single_range(cache_gen, pa, size);
                    let has_valid_buf = pool_cache_gen == cache_gen
                        || slot_covers
                        || (check_matched(&self.ib_contiguous_cache)
                            && self.ib_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen)
                        || (self.last_cache_generation == cache_gen
                            && self.phys_buf_cache.peek(pa, size).is_some());
                    let mut post_cache_gen = cache_gen;
                    let mut refreshed_buf: Option<Arc<Buffer>> = None;
                    if has_valid_buf {
                        if pool_touch_frame != frame_tag {
                            if check_matched(&self.ib_contiguous_cache)
                                && self.ib_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen
                            {
                                self.ib_contiguous_cache
                                    .touch_entry(cslot, cache_gen, cur_frame);
                                self.index_buffer_pools[0].last_touch_frame = frame_tag;
                            } else if slot_covers {
                                self.index_buffer_cached.touch_used_frame(cur_frame);
                                self.index_buffer_pools[0].last_touch_frame = frame_tag;
                            } else if self.last_cache_generation == cache_gen {
                                if let Some(buf) = self.phys_buf_cache.peek(pa, size) {
                                    buf.touch_used_frame(cur_frame);
                                    self.index_buffer_pools[0].last_touch_frame = frame_tag;
                                }
                            }
                        }
                    } else {
                        let (rgen, rbuf) = self.refresh_va_hit_buffer(
                            buffer_cache,
                            pa,
                            size,
                            BufferStage::IndexBuffer,
                        );
                        post_cache_gen = rgen;
                        if let Some(ref buf) = rbuf {
                            if check_matched(&self.ib_contiguous_cache)
                                && self.ib_contiguous_cache.refresh_slot_buf(
                                    cslot,
                                    buf,
                                    post_cache_gen,
                                    cur_frame,
                                )
                            {
                                self.index_buffer_pools[0]
                                    .set_meta_from_cache(&self.ib_contiguous_cache, cslot);
                            } else {
                                self.index_buffer_pools[0].refresh_buf(
                                    buf,
                                    post_cache_gen,
                                    frame_tag,
                                );
                            }
                        }
                        refreshed_buf = rbuf;
                    }
                    let pool_va_end = self.index_buffer_pools[0].va_end;
                    let slot_covers_post = slot_covers && post_cache_gen == cache_gen;
                    let bind_size = if clamped_limit > size {
                        let cur_seq = buffer_cache.sequence_number();
                        if cur_seq != i32::MIN
                            && slot_covers_post
                            && self.index_buffer_cached.buf_clean_seq == cur_seq
                        {
                            let buf_end = self.index_buffer_cached.buf_ranges[0].1;
                            let pool_avail = pool_va_end.saturating_sub(gpu_va);
                            let buf_avail = buf_end.saturating_sub(pa);
                            pool_avail.min(clamped_limit).min(buf_avail).max(size)
                        } else {
                            let matched_cslot = check_matched(&self.ib_contiguous_cache);
                            let expand_buf = refreshed_buf
                                .as_deref()
                                .or_else(|| {
                                    slot_covers_post
                                        .then(|| self.index_buffer_cached.bufs[0].as_deref())
                                        .flatten()
                                })
                                .or_else(|| {
                                    if matched_cslot {
                                        self.ib_contiguous_cache
                                            .buf_for_gen(cslot, post_cache_gen)
                                            .map(Arc::as_ref)
                                    } else {
                                        None
                                    }
                                })
                                .or_else(|| {
                                    (self.last_cache_generation == post_cache_gen)
                                        .then(|| self.phys_buf_cache.peek(pa, size))
                                        .flatten()
                                });
                            expand_clean_ib_bind_size(
                                expand_buf,
                                gpu_va,
                                pa,
                                size,
                                pool_va_end,
                                clamped_limit,
                                allow_granular_scan,
                            )
                        }
                    } else {
                        size
                    };
                    let covering = ContiguousRange {
                        gpu_va,
                        verified_size: bind_size,
                        pa,
                        remap_gen: ib_epoch,
                        cache_gen: post_cache_gen,
                    };
                    self.last_ib_va = (gpu_va, size, ib_epoch, post_cache_gen);
                    self.index_buffer_covering = covering;
                    self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
                    self.ib_direct_multi = None;
                    let range_changed = !is_single_range(&self.index_buffer.range, pa, bind_size);
                    if range_changed {
                        self.index_buffer.range.set_single(pa, bind_size);
                        self.index_buffer_dirty = true;
                    }
                    let covers_bind = (slot_covers_post && bind_size == size)
                        || self.index_buffer_cached.covers_single_range(
                            post_cache_gen,
                            pa,
                            bind_size,
                        );
                    if !covers_bind {
                        if range_changed {
                            self.index_buffer_cached.invalidate_range();
                        }
                        if self.index_buffer_cached.cache_gen != post_cache_gen
                            || !self.index_buffer_cached.promote_matching(pa, bind_size)
                        {
                            let matched_cslot = check_matched(&self.ib_contiguous_cache);
                            let src_buf = refreshed_buf
                                .as_ref()
                                .or_else(|| {
                                    if matched_cslot {
                                        self.ib_contiguous_cache.buf_for_gen(cslot, post_cache_gen)
                                    } else {
                                        None
                                    }
                                })
                                .or_else(|| {
                                    (self.last_cache_generation == post_cache_gen)
                                        .then(|| self.phys_buf_cache.find(pa, bind_size))
                                        .flatten()
                                });
                            if let Some(buf) = src_buf {
                                self.index_buffer_cached.seed_buf_after_miss(
                                    buf,
                                    pa,
                                    bind_size,
                                    post_cache_gen,
                                    BOUND_KIND_IB,
                                );
                            }
                        }
                    }
                    return (post_cache_gen, bind_size, ib_epoch);
                }

                let hset = ib_region_hash_set(gpu_va);
                let ib_hash_hit = lookup_compact_hash_set(
                    &mut self.ib_region_hash[hset],
                    gpu_va,
                    req_end,
                    frame_tag,
                )
                .or_else(|| {
                    let cset = coarse_region_hash_set(gpu_va);
                    let hit = lookup_compact_hash_set(
                        &mut self.ib_coarse_region_hash[cset],
                        gpu_va,
                        req_end,
                        frame_tag,
                    )?;
                    insert_ubo_hash_entry(
                        &mut self.ib_region_hash[hset],
                        hit.1,
                        hit.3,
                        hit.2,
                        frame_tag,
                        u16::try_from(hit.4).unwrap_or(UBO_HASH_NO_SLOT),
                    );
                    Some(hit)
                });
                if let Some((pa, e_va, e_pa, e_end, cslot, need_touch)) = ib_hash_hit {
                    if self.diag_ib_vb.enabled {
                        self.diag_ib_vb.ib_hash_hit += 1;
                    }
                    #[cfg(test)]
                    {
                        self.ib_contiguous_cache.hits += 1;
                    }
                    if !self.index_buffer_pools[0].same_linear_va(e_va, e_end, e_pa) {
                        self.index_buffer_pools.swap(0, 1);
                    }
                    let slot_covers = self
                        .index_buffer_cached
                        .covers_single_range(cache_gen, pa, size);
                    let mut matched_slot_opt: Option<bool> = None;
                    let mut check_matched =
                        |cache: &ContiguousRegionCache<IB_CONTIGUOUS_CACHE_LEN>| {
                            *matched_slot_opt.get_or_insert_with(|| {
                                Self::region_cache_slot_matches_va(
                                    cache, cslot, gpu_va, req_end, e_va, e_pa, ib_epoch,
                                )
                            })
                        };
                    let has_valid_buf = slot_covers
                        || (check_matched(&self.ib_contiguous_cache)
                            && self.ib_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen)
                        || (self.last_cache_generation == cache_gen
                            && self.phys_buf_cache.peek(pa, size).is_some());
                    let mut post_cache_gen = cache_gen;
                    let mut refreshed_buf: Option<Arc<Buffer>> = None;
                    if slot_covers {
                        if need_touch {
                            self.index_buffer_cached.touch_used_frame(cur_frame);
                        }
                        let pool_gen = if self.index_buffer_cached.bufs[0]
                            .as_deref()
                            .is_some_and(|b| b.fully_contains(e_pa, e_end.saturating_sub(e_va)))
                        {
                            cache_gen
                        } else {
                            NO_CACHE_GEN
                        };
                        self.index_buffer_pools[0].set_meta_raw_with_slot(
                            e_va,
                            e_end,
                            e_pa,
                            pool_gen,
                            frame_tag,
                            u16::try_from(cslot).unwrap_or(UBO_HASH_NO_SLOT),
                        );
                    } else if has_valid_buf {
                        if check_matched(&self.ib_contiguous_cache) {
                            if need_touch {
                                self.ib_contiguous_cache
                                    .touch_entry(cslot, cache_gen, cur_frame);
                            }
                            self.index_buffer_pools[0]
                                .set_meta_from_cache(&self.ib_contiguous_cache, cslot);
                        } else {
                            let mut touched_frame = frame_tag;
                            let mut pool_gen = NO_CACHE_GEN;
                            if self.last_cache_generation == cache_gen {
                                if let Some(buf) = self.phys_buf_cache.peek(pa, size) {
                                    if need_touch {
                                        buf.touch_used_frame(cur_frame);
                                    }
                                    if buf.fully_contains(e_pa, e_end.saturating_sub(e_va)) {
                                        pool_gen = cache_gen;
                                    }
                                } else if need_touch {
                                    touched_frame = UBO_HASH_UNTOUCHED_FRAME;
                                }
                            } else if need_touch {
                                touched_frame = UBO_HASH_UNTOUCHED_FRAME;
                            }
                            self.index_buffer_pools[0].set_meta_raw(
                                e_va,
                                e_end,
                                e_pa,
                                pool_gen,
                                touched_frame,
                            );
                        }
                    } else {
                        let (rgen, rbuf) = self.refresh_va_hit_buffer(
                            buffer_cache,
                            pa,
                            size,
                            BufferStage::IndexBuffer,
                        );
                        post_cache_gen = rgen;
                        if let Some(ref buf) = rbuf {
                            if check_matched(&self.ib_contiguous_cache)
                                && self.ib_contiguous_cache.refresh_slot_buf(
                                    cslot,
                                    buf,
                                    post_cache_gen,
                                    cur_frame,
                                )
                            {
                                self.index_buffer_pools[0]
                                    .set_meta_from_cache(&self.ib_contiguous_cache, cslot);
                            } else {
                                self.index_buffer_pools[0].set_meta_raw(
                                    e_va,
                                    e_end,
                                    e_pa,
                                    NO_CACHE_GEN,
                                    frame_tag,
                                );
                                self.index_buffer_pools[0].refresh_buf(
                                    buf,
                                    post_cache_gen,
                                    frame_tag,
                                );
                            }
                        } else if check_matched(&self.ib_contiguous_cache) {
                            self.index_buffer_pools[0]
                                .set_meta_from_cache(&self.ib_contiguous_cache, cslot);
                        } else {
                            self.index_buffer_pools[0].set_meta_raw(
                                e_va,
                                e_end,
                                e_pa,
                                NO_CACHE_GEN,
                                UBO_HASH_UNTOUCHED_FRAME,
                            );
                        }
                        refreshed_buf = rbuf;
                    }
                    let pool_va_end = self.index_buffer_pools[0].va_end;
                    let slot_covers_post = slot_covers && post_cache_gen == cache_gen;
                    let bind_size = if clamped_limit > size {
                        let cur_seq = buffer_cache.sequence_number();
                        if cur_seq != i32::MIN
                            && slot_covers_post
                            && self.index_buffer_cached.buf_clean_seq == cur_seq
                        {
                            let buf_end = self.index_buffer_cached.buf_ranges[0].1;
                            let pool_avail = pool_va_end.saturating_sub(gpu_va);
                            let buf_avail = buf_end.saturating_sub(pa);
                            pool_avail.min(clamped_limit).min(buf_avail).max(size)
                        } else {
                            let expand_buf = refreshed_buf
                                .as_deref()
                                .or_else(|| {
                                    slot_covers_post
                                        .then(|| self.index_buffer_cached.bufs[0].as_deref())
                                        .flatten()
                                })
                                .or_else(|| {
                                    if check_matched(&self.ib_contiguous_cache) {
                                        self.ib_contiguous_cache
                                            .buf_for_gen(cslot, post_cache_gen)
                                            .map(Arc::as_ref)
                                    } else {
                                        None
                                    }
                                })
                                .or_else(|| {
                                    (self.last_cache_generation == post_cache_gen)
                                        .then(|| self.phys_buf_cache.peek(pa, size))
                                        .flatten()
                                });
                            expand_clean_ib_bind_size(
                                expand_buf,
                                gpu_va,
                                pa,
                                size,
                                pool_va_end,
                                clamped_limit,
                                allow_granular_scan,
                            )
                        }
                    } else {
                        size
                    };
                    let covering = ContiguousRange {
                        gpu_va,
                        verified_size: bind_size,
                        pa,
                        remap_gen: ib_epoch,
                        cache_gen: post_cache_gen,
                    };
                    self.last_ib_va = (gpu_va, size, ib_epoch, post_cache_gen);
                    self.index_buffer_covering = covering;
                    self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
                    self.ib_direct_multi = None;
                    let range_changed = !is_single_range(&self.index_buffer.range, pa, bind_size);
                    if range_changed {
                        self.index_buffer.range.set_single(pa, bind_size);
                        self.index_buffer_dirty = true;
                    }
                    let covers_bind = (slot_covers_post && bind_size == size)
                        || self.index_buffer_cached.covers_single_range(
                            post_cache_gen,
                            pa,
                            bind_size,
                        );
                    if !covers_bind {
                        if range_changed {
                            self.index_buffer_cached.invalidate_range();
                        }
                        if self.index_buffer_cached.cache_gen != post_cache_gen
                            || !self.index_buffer_cached.promote_matching(pa, bind_size)
                        {
                            let matched_slot = check_matched(&self.ib_contiguous_cache);
                            let src_buf = refreshed_buf
                                .as_ref()
                                .or_else(|| {
                                    if matched_slot {
                                        self.ib_contiguous_cache.buf_for_gen(cslot, post_cache_gen)
                                    } else {
                                        None
                                    }
                                })
                                .or_else(|| {
                                    (self.last_cache_generation == post_cache_gen)
                                        .then(|| self.phys_buf_cache.find(pa, bind_size))
                                        .flatten()
                                });
                            if let Some(buf) = src_buf {
                                self.index_buffer_cached.seed_buf_after_miss(
                                    buf,
                                    pa,
                                    bind_size,
                                    post_cache_gen,
                                    BOUND_KIND_IB,
                                );
                            }
                        }
                    }
                    return (post_cache_gen, bind_size, ib_epoch);
                }

                if let Some(pa) = self
                    .lookup_ib_pool_tail(gpu_va, req_end, ib_epoch, cache_gen, cur_frame, frame_tag)
                {
                    if self.diag_ib_vb.enabled {
                        self.diag_ib_vb.ib_pool_hit += 1;
                    }
                    #[cfg(test)]
                    {
                        self.ib_contiguous_cache.hits += 1;
                    }
                    let (pool_va_base, pool_va_end, pool_pa_base, pool_cache_slot, pool_cache_gen) = {
                        let pool = &self.index_buffer_pools[0];
                        (
                            pool.va_base,
                            pool.va_end,
                            pool.pa_base,
                            pool.cache_slot,
                            pool.cache_gen,
                        )
                    };
                    let cslot = usize::from(pool_cache_slot);
                    insert_ubo_hash_entry(
                        &mut self.ib_region_hash[hset],
                        pool_va_base,
                        pool_va_end,
                        pool_pa_base,
                        frame_tag,
                        pool_cache_slot,
                    );
                    let mut matched_cslot_opt: Option<bool> = None;
                    let mut check_matched =
                        |cache: &ContiguousRegionCache<IB_CONTIGUOUS_CACHE_LEN>| {
                            *matched_cslot_opt.get_or_insert_with(|| {
                                Self::region_cache_slot_matches_va(
                                    cache,
                                    cslot,
                                    gpu_va,
                                    req_end,
                                    pool_va_base,
                                    pool_pa_base,
                                    ib_epoch,
                                )
                            })
                        };
                    let slot_covers = self
                        .index_buffer_cached
                        .covers_single_range(cache_gen, pa, size);
                    let has_valid_buf = pool_cache_gen == cache_gen
                        || slot_covers
                        || (check_matched(&self.ib_contiguous_cache)
                            && self.ib_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen)
                        || (self.last_cache_generation == cache_gen
                            && self.phys_buf_cache.peek(pa, size).is_some());
                    let mut post_cache_gen = cache_gen;
                    let mut refreshed_buf: Option<Arc<Buffer>> = None;
                    if !has_valid_buf {
                        let (rgen, rbuf) = self.refresh_va_hit_buffer(
                            buffer_cache,
                            pa,
                            size,
                            BufferStage::IndexBuffer,
                        );
                        post_cache_gen = rgen;
                        if let Some(ref buf) = rbuf {
                            if check_matched(&self.ib_contiguous_cache)
                                && self.ib_contiguous_cache.refresh_slot_buf(
                                    cslot,
                                    buf,
                                    post_cache_gen,
                                    cur_frame,
                                )
                            {
                                self.index_buffer_pools[0]
                                    .set_meta_from_cache(&self.ib_contiguous_cache, cslot);
                            } else {
                                self.index_buffer_pools[0].refresh_buf(
                                    buf,
                                    post_cache_gen,
                                    frame_tag,
                                );
                            }
                        }
                        refreshed_buf = rbuf;
                    }
                    let pool_va_end = self.index_buffer_pools[0].va_end;
                    let slot_covers_post = slot_covers && post_cache_gen == cache_gen;
                    let bind_size = if clamped_limit > size {
                        let cur_seq = buffer_cache.sequence_number();
                        if cur_seq != i32::MIN
                            && slot_covers_post
                            && self.index_buffer_cached.buf_clean_seq == cur_seq
                        {
                            let buf_end = self.index_buffer_cached.buf_ranges[0].1;
                            let pool_avail = pool_va_end.saturating_sub(gpu_va);
                            let buf_avail = buf_end.saturating_sub(pa);
                            pool_avail.min(clamped_limit).min(buf_avail).max(size)
                        } else {
                            let matched_cslot = check_matched(&self.ib_contiguous_cache);
                            let expand_buf = refreshed_buf
                                .as_deref()
                                .or_else(|| {
                                    slot_covers_post
                                        .then(|| self.index_buffer_cached.bufs[0].as_deref())
                                        .flatten()
                                })
                                .or_else(|| {
                                    if matched_cslot {
                                        self.ib_contiguous_cache
                                            .buf_for_gen(cslot, post_cache_gen)
                                            .map(Arc::as_ref)
                                    } else {
                                        None
                                    }
                                })
                                .or_else(|| {
                                    (self.last_cache_generation == post_cache_gen)
                                        .then(|| self.phys_buf_cache.peek(pa, size))
                                        .flatten()
                                });
                            expand_clean_ib_bind_size(
                                expand_buf,
                                gpu_va,
                                pa,
                                size,
                                pool_va_end,
                                clamped_limit,
                                allow_granular_scan,
                            )
                        }
                    } else {
                        size
                    };
                    let covering = ContiguousRange {
                        gpu_va,
                        verified_size: bind_size,
                        pa,
                        remap_gen: ib_epoch,
                        cache_gen: post_cache_gen,
                    };
                    self.last_ib_va = (gpu_va, size, ib_epoch, post_cache_gen);
                    self.index_buffer_covering = covering;
                    self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
                    self.ib_direct_multi = None;
                    let range_changed = !is_single_range(&self.index_buffer.range, pa, bind_size);
                    if range_changed {
                        self.index_buffer.range.set_single(pa, bind_size);
                        self.index_buffer_dirty = true;
                    }
                    if !self
                        .index_buffer_cached
                        .covers_single_range(post_cache_gen, pa, bind_size)
                    {
                        if range_changed {
                            self.index_buffer_cached.invalidate_range();
                        }
                        if self.index_buffer_cached.cache_gen != post_cache_gen
                            || !self.index_buffer_cached.promote_matching(pa, bind_size)
                        {
                            let matched_cslot = check_matched(&self.ib_contiguous_cache);
                            let src_buf = refreshed_buf
                                .as_ref()
                                .or_else(|| {
                                    if matched_cslot {
                                        self.ib_contiguous_cache.buf_for_gen(cslot, post_cache_gen)
                                    } else {
                                        None
                                    }
                                })
                                .or_else(|| {
                                    (self.last_cache_generation == post_cache_gen)
                                        .then(|| self.phys_buf_cache.find(pa, bind_size))
                                        .flatten()
                                });
                            if let Some(buf) = src_buf {
                                self.index_buffer_cached.seed_buf_after_miss(
                                    buf,
                                    pa,
                                    bind_size,
                                    post_cache_gen,
                                    BOUND_KIND_IB,
                                );
                            }
                        }
                    }
                    return (post_cache_gen, bind_size, ib_epoch);
                }
            }
        }

        self.set_index_buffer_miss(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            clamped_limit,
            allow_granular_scan,
            bound,
            key,
            remap_gen,
            ib_epoch,
            cache_gen,
            cur_frame,
            frame_tag,
        )
    }

    /// Cold miss tail for [`Self::set_index_buffer_fast`], outlined so the hot
    /// pool/hash path keeps a minimal instruction footprint and stack frame.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn set_index_buffer_miss(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        clamped_limit: u64,
        allow_granular_scan: bool,
        bound: ContiguousRange,
        key: (u64, u64, u64, u64),
        remap_gen: u64,
        ib_epoch: u64,
        cache_gen: u64,
        cur_frame: u64,
        frame_tag: u32,
    ) -> (u64, u64, u64) {
        let mut growing_base: Option<u64> = None;
        if size != 0 {
            if let Some(req_end) = gpu_va.checked_add(size) {
                let mhslot = ib_multi_hash_slot(gpu_va);
                let mut mh_entry = None;
                if let Some(e) = self.ib_multi_hash[mhslot].as_ref() {
                    if e.remap_gen == ib_epoch {
                        if gpu_va >= e.gpu_va && req_end <= e.req_end {
                            mh_entry = Some(Arc::clone(e));
                        } else if gpu_va >= e.gpu_va && gpu_va < e.req_end && req_end > e.req_end {
                            growing_base = Some(e.gpu_va);
                        }
                    }
                }
                if let Some(entry) = mh_entry {
                    if self.diag_ib_vb.enabled {
                        self.diag_ib_vb.ib_multi_hit += 1;
                    }
                    if entry.cache_gen == cache_gen {
                        let (cg, cov) = self.apply_ib_multi_entry_hit(
                            key, gpu_va, size, ib_epoch, cache_gen, entry,
                        );
                        return (cg, cov, ib_epoch);
                    }
                    buffer_cache.create_buffer_from_range(&entry.range, BufferStage::IndexBuffer);
                    let post_cache_gen = buffer_cache.removal_generation();
                    let refreshed = self.record_ib_multi_pool(
                        entry.gpu_va,
                        entry.req_end,
                        gpu_va,
                        ib_epoch,
                        post_cache_gen,
                        &entry.range,
                    );
                    let post_key = (gpu_va, size, ib_epoch, post_cache_gen);
                    let (cg, cov) = self.apply_ib_multi_entry_hit(
                        post_key,
                        gpu_va,
                        size,
                        ib_epoch,
                        post_cache_gen,
                        refreshed,
                    );
                    return (cg, cov, ib_epoch);
                }

                let multi_live = usize::from(self.ib_multi_pool_count);
                if multi_live != 0
                    && self.ib_multi_pools[0]
                        .as_deref()
                        .is_some_and(|e| e.remap_gen == ib_epoch)
                {
                    let mut multi_hit_way = None;
                    for (way, slot) in self.ib_multi_pools[..multi_live].iter().enumerate() {
                        if let Some(e) = slot.as_deref() {
                            if e.remap_gen == ib_epoch {
                                if gpu_va >= e.gpu_va && req_end <= e.req_end {
                                    multi_hit_way = Some(way);
                                    break;
                                }
                                if gpu_va >= e.gpu_va && gpu_va < e.req_end && req_end > e.req_end {
                                    if e.gpu_va == gpu_va {
                                        growing_base = Some(gpu_va);
                                    } else {
                                        growing_base.get_or_insert(e.gpu_va);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(way) = multi_hit_way {
                        if way != 0 {
                            self.ib_multi_pools[..=way].rotate_right(1);
                        }
                        if self.diag_ib_vb.enabled {
                            self.diag_ib_vb.ib_multi_hit += 1;
                        }
                        if let Some(entry) = self.ib_multi_pools[0].as_ref().map(Arc::clone) {
                            if entry.cache_gen == cache_gen {
                                self.ib_multi_hash[mhslot] = Some(Arc::clone(&entry));
                                let (cg, cov) = self.apply_ib_multi_entry_hit(
                                    key, gpu_va, size, ib_epoch, cache_gen, entry,
                                );
                                return (cg, cov, ib_epoch);
                            }
                            buffer_cache
                                .create_buffer_from_range(&entry.range, BufferStage::IndexBuffer);
                            let post_cache_gen = buffer_cache.removal_generation();
                            let refreshed = self.record_ib_multi_pool(
                                entry.gpu_va,
                                entry.req_end,
                                gpu_va,
                                ib_epoch,
                                post_cache_gen,
                                &entry.range,
                            );
                            let post_key = (gpu_va, size, ib_epoch, post_cache_gen);
                            let (cg, cov) = self.apply_ib_multi_entry_hit(
                                post_key,
                                gpu_va,
                                size,
                                ib_epoch,
                                post_cache_gen,
                                refreshed,
                            );
                            return (cg, cov, ib_epoch);
                        }
                    }
                }

                if self.is_cached_unmapped(gpu_va, size, remap_gen) {
                    if self.diag_ib_vb.enabled {
                        self.diag_ib_vb.ib_unmap_hit += 1;
                    }
                    self.ib_l0
                        .track_verified_va_span(memory_manager, gpu_va, req_end, remap_gen);
                    self.bind_unmapped_ib(key, size);
                    return (cache_gen, 0, ib_epoch);
                }
            }
        }

        // O(1) direct-mapped VA lookup ahead of the `ib_contiguous_cache` probe.
        if size != 0 {
            let slot = contiguous_cache_hash(gpu_va);
            let known = self.contiguous_cache[slot];
            if known.covers(gpu_va, size, remap_gen, cache_gen) {
                if self.diag_ib_vb.enabled {
                    self.diag_ib_vb.ib_direct_hit += 1;
                }
                self.ib_l0.track_verified_va_span(
                    memory_manager,
                    known.gpu_va,
                    known.gpu_va.saturating_add(known.verified_size),
                    remap_gen,
                );
                self.last_ib_va = key;
                self.index_buffer_covering = ContiguousRange {
                    remap_gen: ib_epoch,
                    ..known
                };
                self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
                self.ib_direct_multi = None;
                if !is_single_range(&self.index_buffer.range, known.pa, known.verified_size) {
                    self.index_buffer
                        .range
                        .set_single(known.pa, known.verified_size);
                    self.index_buffer_cached.invalidate_range();
                    self.index_buffer_dirty = true;
                }
                return (cache_gen, known.verified_size, ib_epoch);
            }
        }

        // Enclosing-pool + covering-buffer lookup/extension via `ib_contiguous_cache`
        // (O(1) candidate probing — zero linear 2,048-entry scans on cold misses).
        let mut pre_snap_opt = None;
        if size != 0 {
            if let Some(req_end) = gpu_va.checked_add(size) {
                let pre_snap =
                    TrackedL0Domain::snapshot_va_with_neighbors(memory_manager, gpu_va, size);
                if let Some((pa, slot_idx)) = self.lookup_or_extend_ib_contiguous_fast(
                    memory_manager,
                    gpu_va,
                    req_end,
                    ib_epoch,
                    cache_gen,
                    cur_frame,
                ) {
                    let meta = self.ib_contiguous_cache.hot_meta[slot_idx];
                    self.ib_l0.track_va_span_with_snapshot(
                        memory_manager,
                        meta.va_base,
                        meta.va_end,
                        remap_gen,
                        &pre_snap,
                    );
                    let mut post_cache_gen = cache_gen;
                    let mut refreshed_buf: Option<Arc<Buffer>> = None;
                    if meta.buf_gen != cache_gen {
                        let (rgen, rbuf) = self.refresh_va_hit_buffer(
                            buffer_cache,
                            pa,
                            size,
                            BufferStage::IndexBuffer,
                        );
                        post_cache_gen = rgen;
                        if let Some(ref buf) = rbuf {
                            let _ = self.ib_contiguous_cache.refresh_slot_buf(
                                slot_idx,
                                buf,
                                post_cache_gen,
                                cur_frame,
                            );
                        }
                        refreshed_buf = rbuf;
                    }
                    self.ensure_ib_region_hash_gen(ib_epoch);
                    self.record_ib_pool(slot_idx);
                    fill_compact_hash_from_cache::<
                        IB_CONTIGUOUS_CACHE_LEN,
                        IB_REGION_HASH_SETS,
                        IB_REGION_HASH_WAYS,
                        IB_REGION_HASH_SHIFT,
                        IB_REGION_HASH_MAX_FILL,
                    >(
                        &mut self.ib_region_hash,
                        ib_region_hash_set,
                        &self.ib_contiguous_cache,
                        slot_idx,
                        gpu_va,
                        frame_tag,
                    );
                    fill_coarse_hash_from_cache(
                        &mut self.ib_coarse_region_hash,
                        &self.ib_contiguous_cache,
                        slot_idx,
                        gpu_va,
                        frame_tag,
                    );
                    if self.diag_ib_vb.enabled {
                        self.diag_ib_vb.ib_cache_hit += 1;
                    }
                    let bind_size = if clamped_limit > size {
                        let pool_va_end = self.index_buffer_pools[0].va_end;
                        let expand_buf = refreshed_buf.as_deref().or_else(|| {
                            self.ib_contiguous_cache
                                .buf_for_gen(slot_idx, post_cache_gen)
                                .map(Arc::as_ref)
                        });
                        expand_clean_ib_bind_size(
                            expand_buf,
                            gpu_va,
                            pa,
                            size,
                            pool_va_end,
                            clamped_limit,
                            allow_granular_scan,
                        )
                    } else {
                        size
                    };
                    let covering = ContiguousRange {
                        gpu_va,
                        verified_size: bind_size,
                        pa,
                        remap_gen: ib_epoch,
                        cache_gen: post_cache_gen,
                    };
                    self.last_ib_va = (gpu_va, size, ib_epoch, post_cache_gen);
                    self.index_buffer_covering = covering;
                    self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
                    self.ib_direct_multi = None;
                    let range_changed = !is_single_range(&self.index_buffer.range, pa, bind_size);
                    if range_changed {
                        self.index_buffer.range.set_single(pa, bind_size);
                        self.index_buffer_dirty = true;
                    }
                    if !self
                        .index_buffer_cached
                        .covers_single_range(post_cache_gen, pa, bind_size)
                    {
                        if range_changed {
                            self.index_buffer_cached.invalidate_range();
                        }
                        let src_buf = refreshed_buf.as_ref().or_else(|| {
                            self.ib_contiguous_cache
                                .buf_for_gen(slot_idx, post_cache_gen)
                        });
                        if let Some(buf) = src_buf {
                            self.index_buffer_cached.seed_buf(
                                buf,
                                pa,
                                bind_size,
                                post_cache_gen,
                                BOUND_KIND_IB,
                            );
                        }
                    }
                    return (post_cache_gen, bind_size, ib_epoch);
                }
                pre_snap_opt = Some(pre_snap);
            }
        }

        #[cfg(test)]
        {
            self.ib_contiguous_cache.misses += 1;
        }

        let pre_snap = pre_snap_opt.unwrap_or_else(|| {
            TrackedL0Domain::snapshot_va_with_neighbors(memory_manager, gpu_va, size)
        });
        if let Some(covering) = self.find_contiguous_range(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            BufferStage::IndexBuffer,
            &bound,
        ) {
            if self.diag_ib_vb.enabled {
                self.diag_ib_vb.ib_slow_contig += 1;
            }
            let post_cache_gen = buffer_cache.removal_generation();
            let post_ib_epoch = self.resolve_ib_epoch(memory_manager, covering.remap_gen);
            let mut inserted_pool_slot = None;
            let buf = if self.last_cache_generation == covering.cache_gen {
                self.phys_buf_cache
                    .find(covering.pa, covering.verified_size)
                    .cloned()
            } else {
                None
            }
            .or_else(|| buffer_cache.find_buffer_arc(covering.pa, covering.verified_size));
            if let Some(buf) = buf {
                let lookahead_max =
                    if self.ib_contiguous_cache.evictions > IB_LOOKAHEAD_EVICTION_THRESHOLD {
                        IB_INSERT_LOOKAHEAD_EVICTING_MAX
                    } else {
                        IB_INSERT_LOOKAHEAD_MAX
                    };
                inserted_pool_slot = self.ib_contiguous_cache.insert_with_lookahead(
                    covering.gpu_va,
                    covering.verified_size,
                    covering.pa,
                    buf,
                    post_ib_epoch,
                    post_cache_gen,
                    cur_frame,
                    Some(memory_manager),
                    IB_INSERT_LOOKAHEAD_MIN_BUF,
                    lookahead_max,
                );
                if let Some(slot_idx) = inserted_pool_slot {
                    let meta = self.ib_contiguous_cache.hot_meta[slot_idx];
                    self.ib_l0.track_va_span_with_snapshot(
                        memory_manager,
                        meta.va_base,
                        meta.va_end,
                        covering.remap_gen,
                        &pre_snap,
                    );
                    self.ensure_ib_region_hash_gen(post_ib_epoch);
                    self.record_ib_pool(slot_idx);
                    fill_compact_hash_from_cache::<
                        IB_CONTIGUOUS_CACHE_LEN,
                        IB_REGION_HASH_SETS,
                        IB_REGION_HASH_WAYS,
                        IB_REGION_HASH_SHIFT,
                        IB_REGION_HASH_MAX_FILL,
                    >(
                        &mut self.ib_region_hash,
                        ib_region_hash_set,
                        &self.ib_contiguous_cache,
                        slot_idx,
                        covering.gpu_va,
                        frame_tag,
                    );
                    fill_coarse_hash_from_cache(
                        &mut self.ib_coarse_region_hash,
                        &self.ib_contiguous_cache,
                        slot_idx,
                        covering.gpu_va,
                        frame_tag,
                    );
                }
            }
            if inserted_pool_slot.is_none() {
                self.ib_l0.track_va_span_with_snapshot(
                    memory_manager,
                    covering.gpu_va,
                    covering.gpu_va.saturating_add(covering.verified_size),
                    covering.remap_gen,
                    &pre_snap,
                );
            }
            let bind_size = inserted_pool_slot.map_or(covering.verified_size, |slot_idx| {
                let pool_va_end = self.ib_contiguous_cache.hot_meta[slot_idx].va_end;
                expand_clean_ib_bind_size(
                    self.ib_contiguous_cache
                        .buf_for_gen(slot_idx, post_cache_gen)
                        .map(Arc::as_ref),
                    covering.gpu_va,
                    covering.pa,
                    covering.verified_size,
                    pool_va_end,
                    clamped_limit,
                    allow_granular_scan,
                )
            });
            let expanded_covering = ContiguousRange {
                verified_size: bind_size,
                remap_gen: post_ib_epoch,
                cache_gen: post_cache_gen,
                ..covering
            };
            self.last_ib_va = (gpu_va, size, post_ib_epoch, post_cache_gen);
            self.index_buffer_covering = expanded_covering;
            self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
            self.ib_direct_multi = None;
            if !is_single_range(&self.index_buffer.range, covering.pa, bind_size) {
                self.index_buffer.range.set_single(covering.pa, bind_size);
                if !self.index_buffer_cached.covers_single_range(
                    post_cache_gen,
                    covering.pa,
                    bind_size,
                ) {
                    self.index_buffer_cached.invalidate_range();
                    let pool_buf = inserted_pool_slot.and_then(|slot_idx| {
                        self.ib_contiguous_cache
                            .buf_for_gen(slot_idx, post_cache_gen)
                    });
                    if let Some(buf) = pool_buf {
                        self.index_buffer_cached.seed_buf(
                            buf,
                            covering.pa,
                            bind_size,
                            post_cache_gen,
                            BOUND_KIND_IB,
                        );
                    }
                }
                self.index_buffer_dirty = true;
            }
            return (post_cache_gen, bind_size, post_ib_epoch);
        }

        // Non-contiguous (virtual multi-range) or unmapped IB path.
        if size != 0 {
            if let Some(req_end) = gpu_va.checked_add(size) {
                let mslot = multi_va_cache_slot(gpu_va, size);
                let exact_hit = self.multi_va_cache[mslot].as_ref().and_then(|entry| {
                    (entry.gpu_va == gpu_va
                        && entry.size == size
                        && entry.remap_gen == remap_gen
                        && entry.cache_gen == cache_gen)
                        .then(|| entry.range.clone())
                });
                if let Some(range) = exact_hit {
                    if self.diag_ib_vb.enabled {
                        self.diag_ib_vb.ib_multi_hit += 1;
                    }
                    self.ib_l0
                        .track_verified_va_span(memory_manager, gpu_va, req_end, remap_gen);
                    let direct_multi = if range.is_unmapped() {
                        None
                    } else {
                        let e = self.record_ib_multi_pool(
                            gpu_va, req_end, gpu_va, ib_epoch, cache_gen, &range,
                        );
                        (range.count() > 1).then(|| {
                            let len = e.mapped_size;
                            (e, 0, len)
                        })
                    };
                    let (cg, cov) = self.apply_ib_multi_resolved(
                        key,
                        gpu_va,
                        size,
                        ib_epoch,
                        cache_gen,
                        gpu_va,
                        req_end,
                        range,
                        direct_multi,
                    );
                    return (cg, cov, ib_epoch);
                }

                // Expand to a mapped virtual IB slab: growing or large (>512 KiB)
                // arenas stay anchored at their base (avoiding backward bleed into
                // unrelated buffers) and grow exponentially up to 32 MiB; cold
                // small misses align down to 256 KiB up to 512 KiB so scattered
                // sub-mesh offsets populate `ib_multi_hash` once and resolve in O(1).
                let (cand_start, cap) = if let Some(base) = growing_base {
                    let min_span = req_end - base;
                    let grow_cap = min_span
                        .saturating_mul(2)
                        .checked_next_power_of_two()
                        .unwrap_or(IB_MULTI_GROW_MAX)
                        .clamp(2 * 1024 * 1024, IB_MULTI_GROW_MAX);
                    (base, grow_cap)
                } else if size > IB_MULTI_SLAB_MAX {
                    let grow_cap = size
                        .saturating_mul(2)
                        .checked_next_power_of_two()
                        .unwrap_or(IB_MULTI_GROW_MAX)
                        .clamp(2 * 1024 * 1024, IB_MULTI_GROW_MAX);
                    (gpu_va, grow_cap)
                } else {
                    let aligned_base = gpu_va & !(IB_MULTI_SLAB_ALIGN - 1);
                    let back_len = gpu_va - aligned_base;
                    let start = if back_len == 0
                        || memory_manager.get_mapped_size(aligned_base, back_len) >= back_len
                    {
                        aligned_base
                    } else {
                        gpu_va & !CONTIGUOUS_PAGE_MASK
                    };
                    (start, IB_MULTI_SLAB_MAX)
                };
                let min_size = req_end - cand_start;
                let target = min_size.max(cap);
                let slab_snap =
                    TrackedL0Domain::snapshot_va_with_neighbors(memory_manager, cand_start, target);
                let mapped = memory_manager.get_mapped_size(cand_start, target);
                let unmap_stopped = mapped < min_size;
                let (win_start, win_size, slab_range) = if unmap_stopped {
                    let (probed_size, probed_slab) = probe_unmap_stopped_ib_slab(
                        memory_manager,
                        cand_start,
                        min_size,
                        target,
                        growing_base.is_some(),
                    );
                    if !probed_slab.is_unmapped() {
                        buffer_cache
                            .create_buffer_from_range(&probed_slab, BufferStage::IndexBuffer);
                    }
                    (cand_start, probed_size, probed_slab)
                } else {
                    let slab = buffer_cache.translate_and_create_multi_buffers(
                        memory_manager,
                        cand_start,
                        mapped,
                        BufferStage::IndexBuffer,
                    );
                    (cand_start, mapped, slab)
                };
                let post_cache_gen = buffer_cache.removal_generation();
                let post_ib_epoch = self.resolve_ib_epoch(memory_manager, remap_gen);
                let post_key = (gpu_va, size, post_ib_epoch, post_cache_gen);
                let win_end = win_start.saturating_add(win_size);
                self.ib_l0.track_va_span_with_snapshot(
                    memory_manager,
                    win_start,
                    win_end,
                    remap_gen,
                    &slab_snap,
                );
                if slab_range.is_unmapped() {
                    if self.diag_ib_vb.enabled {
                        self.diag_ib_vb.ib_slow_unmap += 1;
                    }
                    self.record_unmapped_va(win_start, win_size, remap_gen);
                    self.bind_unmapped_ib(post_key, size);
                    return (post_cache_gen, 0, post_ib_epoch);
                }
                if self.diag_ib_vb.enabled {
                    self.diag_ib_vb.ib_slow_multi += 1;
                    if growing_base.is_some() {
                        self.diag_ib_vb.ib_slow_multi_grow += 1;
                    } else {
                        self.diag_ib_vb.ib_slow_multi_cold += 1;
                    }
                    if post_cache_gen != cache_gen {
                        self.diag_ib_vb.ib_slow_multi_cg += 1;
                    }
                    if unmap_stopped {
                        self.diag_ib_vb.ib_slow_multi_unmap_stop += 1;
                    }
                }
                let entry = self.record_ib_multi_pool(
                    win_start,
                    win_end,
                    gpu_va,
                    post_ib_epoch,
                    post_cache_gen,
                    &slab_range,
                );
                let rel_off = gpu_va - win_start;
                let draw_range = if gpu_va == win_start {
                    slab_range
                } else {
                    let mapped_size = slab_range.total_size();
                    slice_multi_range_trimmed(&slab_range, mapped_size, rel_off, size)
                };
                self.multi_va_cache[mslot] = Some(MultiVaCacheEntry {
                    gpu_va,
                    size,
                    remap_gen,
                    cache_gen: post_cache_gen,
                    range: draw_range.clone(),
                });
                let direct_multi = if entry.range.count() > 1
                    && draw_range.count() > 1
                    && !draw_range.is_unmapped()
                    && rel_off < entry.mapped_size
                {
                    let direct_take = if gpu_va == win_start {
                        entry.mapped_size
                    } else {
                        size.min(entry.mapped_size - rel_off)
                    };
                    Some((entry, rel_off, direct_take))
                } else {
                    None
                };
                let (cg, cov) = self.apply_ib_multi_resolved(
                    post_key,
                    gpu_va,
                    size,
                    post_ib_epoch,
                    post_cache_gen,
                    win_start,
                    win_end,
                    draw_range,
                    direct_multi,
                );
                return (cg, cov, post_ib_epoch);
            }
        }

        let range = self.translate_buffer_range(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            BufferStage::IndexBuffer,
        );
        let post_cache_gen = buffer_cache.removal_generation();
        let post_ib_epoch = self.resolve_ib_epoch(memory_manager, remap_gen);
        self.ib_l0.track_va_span_with_snapshot(
            memory_manager,
            gpu_va,
            gpu_va.saturating_add(size.max(1)),
            remap_gen,
            &pre_snap,
        );
        if self.diag_ib_vb.enabled {
            if range.is_unmapped() {
                self.diag_ib_vb.ib_slow_unmap += 1;
            } else {
                self.diag_ib_vb.ib_slow_multi += 1;
                self.diag_ib_vb.ib_slow_multi_cold += 1;
                if post_cache_gen != cache_gen {
                    self.diag_ib_vb.ib_slow_multi_cg += 1;
                }
            }
        }
        self.last_ib_va = (gpu_va, size, post_ib_epoch, post_cache_gen);
        self.index_buffer_covering = ContiguousRange::NONE;
        self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
        self.ib_direct_multi = None;
        if range.is_unmapped() {
            self.record_unmapped_va(gpu_va, size, remap_gen);
        }
        if self.index_buffer.range != range {
            self.index_buffer.range = range;
            self.index_buffer_cached.invalidate_range();
            self.index_buffer_dirty = true;
        }
        (post_cache_gen, 0, post_ib_epoch)
    }

    /// Override the index buffer with a pre-built host range.
    pub fn set_index_buffer_range<P: Pipeline>(
        &mut self,
        pipeline: &P,
        buffer: BufferRange,
        index_type: IndexType,
    ) {
        pipeline.set_index_buffer(buffer, index_type);
        self.last_bound_ib = None;
        self.index_buffer_covering = ContiguousRange::NONE;
        self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
        self.ib_direct_multi = None;
        self.last_ib_va = (u64::MAX, 0, u64::MAX, u64::MAX);
        self.ib_override_gen = self.ib_override_gen.wrapping_add(1);
        self.index_buffer_dirty = true;
    }

    /// Returns the verified byte size currently bound for `gpu_va` at
    /// `(remap_gen, cache_gen)` (contiguous or multi-range), or `0` if the
    /// bound index buffer does not cover `gpu_va`.
    #[inline]
    #[must_use]
    pub const fn index_buffer_covered_size(
        &self,
        gpu_va: u64,
        remap_gen: u64,
        cache_gen: u64,
    ) -> u64 {
        let eff_gen = self.ib_l0.verified_epoch_or(remap_gen);
        if self
            .index_buffer_covering
            .is_current(gpu_va, eff_gen, cache_gen)
        {
            self.index_buffer_covering.verified_size
        } else if self.index_buffer_multi_covering.0 == gpu_va
            && self.index_buffer_multi_covering.2 == eff_gen
            && self.index_buffer_multi_covering.3 == cache_gen
        {
            self.index_buffer_multi_covering.1
        } else {
            0
        }
    }

    /// Monotonic generation bumped whenever [`Self::set_index_buffer_range`]
    /// overrides the host index buffer outside the normal register path.
    #[inline]
    #[must_use]
    pub const fn index_buffer_override_gen(&self) -> u64 {
        self.ib_override_gen
    }

    /// Captures the currently bound IB (contiguous or multi-range) for `gpu_va`
    /// at `(ib_epoch, cache_gen)` into an [`IbL0Binding`] for `StateUpdater`'s
    /// L0 IB cache.
    #[inline]
    #[must_use]
    pub(crate) fn current_ib_l0_binding(
        &self,
        gpu_va: u64,
        ib_epoch: u64,
        cache_gen: u64,
    ) -> Option<IbL0Binding> {
        if self
            .index_buffer_covering
            .is_current(gpu_va, ib_epoch, cache_gen)
            && self.index_buffer_covering.verified_size != 0
        {
            return Some(IbL0Binding(IbL0Kind::Contiguous {
                pa: self.index_buffer_covering.pa,
                bind_size: self.index_buffer_covering.verified_size,
            }));
        }
        if let Some((ref entry, rel_off, direct_take)) = self.ib_direct_multi {
            let (m_va, m_cov, m_ep, m_cg) = self.index_buffer_multi_covering;
            if m_va == gpu_va
                && m_cov != 0
                && m_ep == ib_epoch
                && m_cg == cache_gen
                && entry.remap_gen == ib_epoch
                && entry.cache_gen == cache_gen
            {
                return Some(IbL0Binding(IbL0Kind::Multi {
                    entry: Arc::clone(entry),
                    rel_off,
                    direct_take,
                    covered_size: m_cov,
                }));
            }
        }
        None
    }

    /// Applies a validated [`IbL0Binding`] hit from `StateUpdater`'s 16-entry
    /// L0 IB cache in O(1), bypassing `ib_region_hash`, `index_buffer_pools`,
    /// `set_index_buffer_miss`, and `ib_multi_hash` / `classify_multi_slice`.
    #[inline]
    pub(crate) fn apply_ib_l0_binding(
        &mut self,
        binding: &IbL0Binding,
        gpu_va: u64,
        size: u64,
        index_type: IndexType,
        ib_epoch: u64,
        cache_gen: u64,
    ) {
        if self.index_buffer.index_type != index_type {
            self.index_buffer.index_type = index_type;
            self.index_buffer_dirty = true;
        }
        if self.diag_ib_vb.enabled {
            self.diag_ib_vb.ib_direct_hit += 1;
        }
        let key = (gpu_va, size, ib_epoch, cache_gen);
        match binding.0 {
            IbL0Kind::Contiguous { pa, bind_size } => {
                self.last_ib_va = key;
                self.index_buffer_covering = ContiguousRange {
                    gpu_va,
                    verified_size: bind_size,
                    pa,
                    remap_gen: ib_epoch,
                    cache_gen,
                };
                self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
                self.ib_direct_multi = None;
                if !is_single_range(&self.index_buffer.range, pa, bind_size) {
                    self.index_buffer.range.set_single(pa, bind_size);
                    self.index_buffer_dirty = true;
                    if !self
                        .index_buffer_cached
                        .covers_single_range(cache_gen, pa, bind_size)
                    {
                        self.index_buffer_cached.invalidate_range();
                        if self.index_buffer_cached.cache_gen == cache_gen {
                            let _ = self.index_buffer_cached.promote_matching(pa, bind_size);
                        }
                    }
                }
            }
            IbL0Kind::Multi {
                ref entry,
                rel_off,
                direct_take,
                covered_size,
            } => {
                if entry.enclosing_mb.get().is_some() {
                    self.last_ib_va = key;
                    self.index_buffer_covering = ContiguousRange::NONE;
                    self.index_buffer_multi_covering = (gpu_va, covered_size, ib_epoch, cache_gen);
                    let same_direct =
                        self.ib_direct_multi
                            .as_ref()
                            .is_some_and(|(cur_e, cur_off, cur_len)| {
                                Arc::ptr_eq(cur_e, entry)
                                    && *cur_off == rel_off
                                    && *cur_len == direct_take
                            });
                    if !same_direct {
                        if self.index_buffer.range.count() <= 1 {
                            self.index_buffer.range = entry.range.clone();
                        }
                        self.ib_direct_multi = Some((Arc::clone(entry), rel_off, direct_take));
                        self.index_buffer_cached.invalidate_range();
                        self.index_buffer_dirty = true;
                    }
                } else {
                    let (entry_va, entry_end, range) =
                        Self::slice_ib_multi_entry(entry, gpu_va, size);
                    let _ = self.apply_ib_multi_resolved(
                        key,
                        gpu_va,
                        size,
                        ib_epoch,
                        cache_gen,
                        entry_va,
                        entry_end,
                        range,
                        Some((Arc::clone(entry), rel_off, direct_take)),
                    );
                }
            }
        }
    }

    /// Returns `true` if `[address, address + size.max(1))` lies inside a cached
    /// contiguous vertex-buffer pool for `remap_gen` (VA->PA survives
    /// `BufferCache::removal_generation`).
    ///
    /// Lets `StateUpdater::update_vertex_buffer_state` skip redundant
    /// `get_mapped_size` walks.
    #[inline]
    #[must_use]
    pub fn is_vb_region_cached_mapped(
        &self,
        address: u64,
        size: u64,
        remap_gen: u64,
        cache_gen: u64,
    ) -> bool {
        if address == 0 {
            return false;
        }
        let probe_size = size.max(1);
        if self.contiguous_cache[contiguous_cache_hash(address)]
            .covers(address, probe_size, remap_gen, cache_gen)
        {
            return true;
        }
        let Some(vb_epoch) = self.vb_l0.peek_verified_epoch(remap_gen) else {
            return false;
        };
        let Some(req_end) = address.checked_add(probe_size) else {
            return false;
        };
        if self.vb_region_hash_gen == vb_epoch {
            let vb_set = &self.vb_region_hash[vb_region_hash_set(address)];
            if vb_set[0].contains(address, req_end)
                || vb_set[1].contains(address, req_end)
                || vb_set[2].contains(address, req_end)
                || vb_set[3].contains(address, req_end)
            {
                return true;
            }
            let c_set = &self.vb_coarse_region_hash[coarse_region_hash_set(address)];
            if c_set[0].contains(address, req_end) || c_set[1].contains(address, req_end) {
                return true;
            }
        }
        self.vb_contiguous_cache
            .contains(address, req_end, vb_epoch)
    }

    #[inline]
    fn is_vb_region_cached_mapped_slot_with_epoch(
        &self,
        index: usize,
        address: u64,
        probe_size: u64,
        req_end: u64,
        raw_remap_gen: u64,
        vb_epoch: Option<u64>,
        cache_gen: u64,
    ) -> bool {
        if let Some(vb_epoch) = vb_epoch {
            if self.vb_region_hash_gen == vb_epoch {
                if index < constants::TOTAL_VERTEX_BUFFERS
                    && self.vertex_buffers_pool[index].contains_va(address, req_end)
                {
                    return true;
                }
                let vb_set = &self.vb_region_hash[vb_region_hash_set(address)];
                if vb_set[0].contains(address, req_end)
                    || vb_set[1].contains(address, req_end)
                    || vb_set[2].contains(address, req_end)
                    || vb_set[3].contains(address, req_end)
                {
                    return true;
                }
                let c_set = &self.vb_coarse_region_hash[coarse_region_hash_set(address)];
                if c_set[0].contains(address, req_end) || c_set[1].contains(address, req_end) {
                    return true;
                }
                if self
                    .vb_shared_pools
                    .iter()
                    .any(|pool| pool.contains_va(address, req_end))
                {
                    return true;
                }
            }
            if self
                .vb_contiguous_cache
                .contains(address, req_end, vb_epoch)
            {
                return true;
            }
        }
        self.contiguous_cache[contiguous_cache_hash(address)].covers(
            address,
            probe_size,
            raw_remap_gen,
            cache_gen,
        )
    }

    /// Slot-first variant of [`Self::is_vb_region_cached_mapped`].
    ///
    /// Checks vertex buffer slot `index`'s enclosing pool and the 16-way shared
    /// VB pools first so sub-mesh offset advances avoid touching
    /// `contiguous_cache` and `vb_contiguous_cache`.
    #[inline]
    #[must_use]
    pub fn is_vb_region_cached_mapped_slot(
        &self,
        index: usize,
        address: u64,
        size: u64,
        remap_gen: u64,
        cache_gen: u64,
    ) -> bool {
        if address == 0 {
            return false;
        }
        let probe_size = size.max(1);
        let Some(req_end) = address.checked_add(probe_size) else {
            return false;
        };
        let vb_epoch = self.vb_l0.peek_verified_epoch(remap_gen);
        self.is_vb_region_cached_mapped_slot_with_epoch(
            index, address, probe_size, req_end, remap_gen, vb_epoch, cache_gen,
        )
    }

    /// Per-L0-aware variant of [`Self::is_vb_region_cached_mapped_slot`].
    ///
    /// Consults `memory_manager` when `remap_gen` has advanced due to an
    /// unrelated L0 remap so cached VB pools still skip `get_mapped_size` walks.
    #[inline]
    #[must_use]
    pub fn is_vb_region_cached_mapped_slot_mm(
        &self,
        memory_manager: &MemoryManager,
        index: usize,
        address: u64,
        size: u64,
        remap_gen: u64,
        cache_gen: u64,
    ) -> bool {
        if address == 0 {
            return false;
        }
        let probe_size = size.max(1);
        let Some(req_end) = address.checked_add(probe_size) else {
            return false;
        };
        let vb_epoch = self.vb_l0.peek_epoch(memory_manager, remap_gen);
        self.is_vb_region_cached_mapped_slot_with_epoch(
            index, address, probe_size, req_end, remap_gen, vb_epoch, cache_gen,
        )
    }

    /// Probes the VB region caches ONCE for `[address, address + size.max(1))`
    /// so `StateUpdater::update_vertex_buffer_state` can skip `get_mapped_size`
    /// AND pass the resolved [`VbCachedRegionHint`] directly into
    /// [`Self::set_vertex_buffer_fast_with_hint`] without probing
    /// `vertex_buffers_pool` / `vb_region_hash` / `vb_coarse_region_hash` /
    /// `vb_shared_pools` a second time.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn probe_vb_region_cached_slot(
        &mut self,
        index: usize,
        address: u64,
        size: u64,
        remap_gen: u64,
        vb_epoch: u64,
        cache_gen: u64,
        frame_tag: u32,
    ) -> Option<VbCachedRegionHint> {
        if address == 0 {
            return None;
        }
        let probe_size = size.max(1);
        let req_end = address.checked_add(probe_size)?;
        if index < constants::TOTAL_VERTEX_BUFFERS
            && self.vertex_buffers_covering[index].covers(address, probe_size, vb_epoch, cache_gen)
        {
            let c = self.vertex_buffers_covering[index];
            return Some(VbCachedRegionHint {
                pa: c.pa + (address - c.gpu_va),
                va_base: c.gpu_va,
                va_end: c.gpu_va.saturating_add(c.verified_size),
                pa_base: c.pa,
                cache_slot: UBO_HASH_NO_SLOT,
                src: VB_HINT_SRC_COVERING,
                pool_cache_gen: cache_gen,
                need_touch: false,
            });
        }
        self.ensure_vb_region_hash_gen(vb_epoch);
        if index < constants::TOTAL_VERTEX_BUFFERS
            && self.vertex_buffers_pool[index].contains_va(address, req_end)
        {
            let pool = self.vertex_buffers_pool[index];
            return Some(VbCachedRegionHint {
                pa: pool.pa_base + (address - pool.va_base),
                va_base: pool.va_base,
                va_end: pool.va_end,
                pa_base: pool.pa_base,
                cache_slot: pool.cache_slot,
                src: VB_HINT_SRC_SLOT_POOL,
                pool_cache_gen: pool.cache_gen,
                need_touch: pool.last_touch_frame != frame_tag,
            });
        }
        let hset = vb_region_hash_set(address);
        let hash_hit =
            lookup_compact_hash_set(&mut self.vb_region_hash[hset], address, req_end, frame_tag)
                .or_else(|| {
                    let cset = coarse_region_hash_set(address);
                    let hit = lookup_compact_hash_set(
                        &mut self.vb_coarse_region_hash[cset],
                        address,
                        req_end,
                        frame_tag,
                    )?;
                    insert_ubo_hash_entry(
                        &mut self.vb_region_hash[hset],
                        hit.1,
                        hit.3,
                        hit.2,
                        frame_tag,
                        u16::try_from(hit.4).unwrap_or(UBO_HASH_NO_SLOT),
                    );
                    Some(hit)
                });
        if let Some((pa, va_base, pa_base, va_end, cslot, need_touch)) = hash_hit {
            return Some(VbCachedRegionHint {
                pa,
                va_base,
                va_end,
                pa_base,
                cache_slot: u16::try_from(cslot).unwrap_or(UBO_HASH_NO_SLOT),
                src: VB_HINT_SRC_HASH,
                pool_cache_gen: NO_CACHE_GEN,
                need_touch,
            });
        }
        if let Some(way) = self
            .vb_shared_pools
            .iter()
            .position(|pool| pool.contains_va(address, req_end))
        {
            if way != 0 {
                self.vb_shared_pools[..=way].rotate_right(1);
            }
            let pool = self.vb_shared_pools[0];
            insert_ubo_hash_entry(
                &mut self.vb_region_hash[hset],
                pool.va_base,
                pool.va_end,
                pool.pa_base,
                frame_tag,
                pool.cache_slot,
            );
            return Some(VbCachedRegionHint {
                pa: pool.pa_base + (address - pool.va_base),
                va_base: pool.va_base,
                va_end: pool.va_end,
                pa_base: pool.pa_base,
                cache_slot: pool.cache_slot,
                src: VB_HINT_SRC_SHARED_POOL,
                pool_cache_gen: pool.cache_gen,
                need_touch: pool.last_touch_frame != frame_tag,
            });
        }
        if self
            .vb_contiguous_cache
            .contains(address, req_end, vb_epoch)
            || self.contiguous_cache[contiguous_cache_hash(address)]
                .covers(address, probe_size, remap_gen, cache_gen)
        {
            return Some(VbCachedRegionHint {
                pa: 0,
                va_base: 0,
                va_end: 0,
                pa_base: 0,
                cache_slot: UBO_HASH_NO_SLOT,
                src: VB_HINT_SRC_COLD_CACHE,
                pool_cache_gen: NO_CACHE_GEN,
                need_touch: true,
            });
        }
        None
    }

    /// Probes whether `[address, address + vb_size)` is already covered by a
    /// cached contiguous VB pool AND backed by a resident clean [`Buffer`],
    /// fused with [`Self::probe_vb_region_cached_slot`] for `draw_size` so
    /// non-clean or shorter pools still return their resolved
    /// [`VbCachedRegionHint`] directly to [`Self::set_vertex_buffer_fast_with_hint`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn probe_vb_clean_full_span_or_hint(
        &mut self,
        index: usize,
        address: u64,
        draw_size: u64,
        vb_size: u64,
        remap_gen: u64,
        vb_epoch: u64,
        cache_gen: u64,
        frame_tag: u32,
        existing_hint: Option<VbCachedRegionHint>,
    ) -> (bool, Option<VbCachedRegionHint>) {
        if address == 0 || vb_size == 0 {
            return (false, existing_hint);
        }
        let hint = if let Some(h) = existing_hint {
            h
        } else if let Some(h) = self.probe_vb_region_cached_slot(
            index,
            address,
            draw_size.max(1),
            remap_gen,
            vb_epoch,
            cache_gen,
            frame_tag,
        ) {
            h
        } else {
            return (false, None);
        };
        let Some(req_end) = address.checked_add(vb_size) else {
            return (false, Some(hint));
        };
        if hint.src > VB_HINT_SRC_SHARED_POOL || address < hint.va_base || req_end > hint.va_end {
            return (false, Some(hint));
        }
        let pa = hint.pa;
        let cslot = usize::from(hint.cache_slot);
        let Some(buf) = (if Self::region_cache_slot_matches_va(
            &self.vb_contiguous_cache,
            cslot,
            address,
            req_end,
            hint.va_base,
            hint.pa_base,
            vb_epoch,
        ) {
            self.vb_contiguous_cache
                .buf_for_gen(cslot, cache_gen)
                .map(Arc::as_ref)
        } else {
            None
        })
        .or_else(|| {
            (index < constants::TOTAL_VERTEX_BUFFERS
                && self.vertex_buffers_cached[index].cache_gen == cache_gen)
                .then(|| self.vertex_buffers_cached[index].bufs[0].as_deref())
                .flatten()
        })
        .or_else(|| {
            (self.last_cache_generation == cache_gen)
                .then(|| self.phys_buf_cache.peek(pa, vb_size))
                .flatten()
        }) else {
            return (false, Some(hint));
        };
        if !buf.fully_contains(pa, vb_size) || buf.has_pending_virtual_writes_fast() {
            return (false, Some(hint));
        }
        let clean = buf.is_whole_buffer_clean_fast()
            || (buf.is_granular()
                && buf.size() > MAX_WHOLE_BUF_CLEAN_SCAN_BYTES
                && vb_size <= IB_GRANULAR_CLEAN_EXPAND_MAX
                && buf.is_range_granular_clean_fast(pa, vb_size));
        (clean, Some(hint))
    }

    // -----------------------------------------------------------------------
    // Vertex buffers
    // -----------------------------------------------------------------------

    #[inline]
    fn record_vb_shared_pool(&mut self, slot_idx: usize) {
        let meta = self.vb_contiguous_cache.hot_meta[slot_idx];
        if let Some(way) = self
            .vb_shared_pools
            .iter()
            .position(|pool| pool.same_linear_va(meta.va_base, meta.va_end, meta.pa_base))
        {
            if way != 0 {
                self.vb_shared_pools[..=way].rotate_right(1);
            }
            self.vb_shared_pools[0].set_meta_from_cache(&self.vb_contiguous_cache, slot_idx);
            return;
        }
        self.vb_shared_pools.rotate_right(1);
        self.vb_shared_pools[0].set_meta_from_cache(&self.vb_contiguous_cache, slot_idx);
    }

    /// Set a vertex buffer from a GPU virtual address.
    ///
    /// Only binds it on the host again if the range bound there does not contain
    /// the new one, see `ContiguousRange`.
    ///
    /// Returns `true` if the bound vertex buffer range is mapped.
    #[allow(clippy::too_many_arguments)]
    pub fn set_vertex_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        index: usize,
        gpu_va: u64,
        size: u64,
        stride: i32,
        divisor: i32,
    ) -> bool {
        let remap_gen = memory_manager.remap_generation();
        let vb_epoch = self.resolve_vb_epoch(memory_manager, remap_gen);
        let cache_gen = buffer_cache.removal_generation();
        let cur_frame = buffer_cache.frame_number();
        self.set_vertex_buffer_fast(
            buffer_cache,
            memory_manager,
            index,
            gpu_va,
            size,
            stride,
            divisor,
            remap_gen,
            vb_epoch,
            cache_gen,
            cur_frame,
        )
        .0
    }

    /// Same as [`Self::set_vertex_buffer`] using caller-sampled
    /// `(remap_gen, vb_epoch, cache_gen, cur_frame)`, returning
    /// `(is_mapped, post_cache_gen)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn set_vertex_buffer_fast(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        index: usize,
        gpu_va: u64,
        size: u64,
        stride: i32,
        divisor: i32,
        remap_gen: u64,
        vb_epoch: u64,
        cache_gen: u64,
        cur_frame: u64,
    ) -> (bool, u64) {
        self.set_vertex_buffer_fast_with_hint(
            buffer_cache,
            memory_manager,
            index,
            gpu_va,
            size,
            stride,
            divisor,
            remap_gen,
            vb_epoch,
            cache_gen,
            cur_frame,
            None,
        )
    }

    /// Same as [`Self::set_vertex_buffer_fast`], reusing an optional
    /// [`VbCachedRegionHint`] produced by [`Self::probe_vb_region_cached_slot`]
    /// so large VB changes probe `vertex_buffers_pool` / `vb_region_hash` /
    /// `vb_coarse_region_hash` / `vb_shared_pools` once instead of twice.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_vertex_buffer_fast_with_hint(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        index: usize,
        gpu_va: u64,
        size: u64,
        stride: i32,
        divisor: i32,
        remap_gen: u64,
        vb_epoch: u64,
        cache_gen: u64,
        cur_frame: u64,
        region_hint: Option<VbCachedRegionHint>,
    ) -> (bool, u64) {
        {
            let vb = &mut self.vertex_buffers[index];
            if vb.stride != stride || vb.divisor != divisor {
                vb.stride = stride;
                vb.divisor = divisor;
                self.vertex_buffers_dirty_mask |= 1u16 << index;
            }
        }

        let key = (gpu_va, size, vb_epoch, cache_gen);
        let bound = self.vertex_buffers_covering[index];
        if bound.covers(gpu_va, size, vb_epoch, cache_gen) {
            if self.diag_ib_vb.enabled {
                self.diag_ib_vb.vb_same += 1;
            }
            self.last_vb_va[index] = key;
            return (true, cache_gen);
        }
        if self.last_vb_va[index] == key {
            if self.diag_ib_vb.enabled {
                self.diag_ib_vb.vb_same += 1;
            }
            return (!self.vertex_buffers[index].range.is_unmapped(), cache_gen);
        }

        // Fast-exit trivial zero-VA / zero-size unmapped VB slots without
        // touching `BufferCache`. Non-zero negative-cache probes run AFTER the
        // hot `pool`/`hash` fast paths so mapped hits pay zero overhead.
        if gpu_va == 0 {
            if self.diag_ib_vb.enabled {
                self.diag_ib_vb.vb_unmap_hit += 1;
            }
            self.bind_unmapped_vb(index, key, size);
            return (false, cache_gen);
        }
        if size == 0 {
            if self.is_cached_unmapped(gpu_va, 0, remap_gen) {
                if self.diag_ib_vb.enabled {
                    self.diag_ib_vb.vb_unmap_hit += 1;
                }
                self.vb_l0.track_verified_va_span(
                    memory_manager,
                    gpu_va,
                    gpu_va.saturating_add(1),
                    remap_gen,
                );
                self.bind_unmapped_vb(index, key, 0);
                return (false, cache_gen);
            }
            let pre_snap = TrackedL0Domain::snapshot_va_with_neighbors(memory_manager, gpu_va, 1);
            if memory_manager.translate(gpu_va) == PTE_UNMAPPED {
                self.record_unmapped_va(gpu_va, 0, remap_gen);
                self.vb_l0.track_va_span_with_snapshot(
                    memory_manager,
                    gpu_va,
                    gpu_va.saturating_add(1),
                    remap_gen,
                    &pre_snap,
                );
                if self.diag_ib_vb.enabled {
                    self.diag_ib_vb.vb_unmap_hit += 1;
                }
                self.bind_unmapped_vb(index, key, 0);
                return (false, cache_gen);
            }
        }

        // Fast O(1) per-slot pool + 1024x4 compact 256 KiB region-hash + 16-way
        // shared pool lookup BEFORE probing `unmapped_va_cache`,
        // `contiguous_cache`, or `vb_contiguous_cache`.
        let frame_tag = (cur_frame & 0x7FFF_FFFF) as u32;
        if size != 0 {
            if let Some(req_end) = gpu_va.checked_add(size) {
                let mut hit_src = 0u8;
                let mut hit_cslot: Option<usize> = None;
                let mut pool_hint: Option<(usize, u64, u64)> = None;
                let mut hash_span: Option<(u64, u64, u64)> = None;
                let mut has_valid_buf = false;
                let fast_pa = if let Some(hint) = region_hint.filter(|h| {
                    h.src <= VB_HINT_SRC_SHARED_POOL && gpu_va >= h.va_base && req_end <= h.va_end
                }) {
                    #[cfg(test)]
                    {
                        self.vb_contiguous_cache.hits += 1;
                    }
                    let pa = hint.pa;
                    let cslot = usize::from(hint.cache_slot);
                    hit_src = hint.src;
                    if hint.src == VB_HINT_SRC_HASH {
                        if Self::region_cache_slot_matches_va(
                            &self.vb_contiguous_cache,
                            cslot,
                            gpu_va,
                            req_end,
                            hint.va_base,
                            hint.pa_base,
                            vb_epoch,
                        ) {
                            has_valid_buf =
                                self.vb_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen;
                            if hint.need_touch && has_valid_buf {
                                self.vb_contiguous_cache
                                    .touch_entry(cslot, cache_gen, cur_frame);
                            }
                            self.vertex_buffers_pool[index]
                                .set_meta_from_cache(&self.vb_contiguous_cache, cslot);
                            hit_cslot = Some(cslot);
                        } else {
                            hash_span = Some((hint.va_base, hint.va_end, hint.pa_base));
                            let mut touched_frame = frame_tag;
                            let mut pool_gen = NO_CACHE_GEN;
                            if self.vertex_buffers_cached[index]
                                .covers_single_range(cache_gen, pa, size)
                            {
                                has_valid_buf = true;
                                if hint.need_touch {
                                    self.vertex_buffers_cached[index].touch_used_frame(cur_frame);
                                }
                                if self.vertex_buffers_cached[index].bufs[0]
                                    .as_deref()
                                    .is_some_and(|b| {
                                        b.fully_contains(
                                            hint.pa_base,
                                            hint.va_end.saturating_sub(hint.va_base),
                                        )
                                    })
                                {
                                    pool_gen = cache_gen;
                                }
                            } else if self.last_cache_generation == cache_gen {
                                if let Some(buf) = self.phys_buf_cache.peek(pa, size) {
                                    has_valid_buf = true;
                                    if hint.need_touch {
                                        buf.touch_used_frame(cur_frame);
                                    }
                                    if buf.fully_contains(
                                        hint.pa_base,
                                        hint.va_end.saturating_sub(hint.va_base),
                                    ) {
                                        pool_gen = cache_gen;
                                    }
                                } else if hint.need_touch {
                                    touched_frame = UBO_HASH_UNTOUCHED_FRAME;
                                }
                            } else if hint.need_touch {
                                touched_frame = UBO_HASH_UNTOUCHED_FRAME;
                            }
                            self.vertex_buffers_pool[index].set_meta_raw(
                                hint.va_base,
                                hint.va_end,
                                hint.pa_base,
                                pool_gen,
                                touched_frame,
                            );
                        }
                    } else {
                        pool_hint = Some((cslot, hint.va_base, hint.pa_base));
                        if hint.pool_cache_gen == cache_gen {
                            has_valid_buf = true;
                            if hint.need_touch {
                                if Self::region_cache_slot_matches_va(
                                    &self.vb_contiguous_cache,
                                    cslot,
                                    gpu_va,
                                    req_end,
                                    hint.va_base,
                                    hint.pa_base,
                                    vb_epoch,
                                ) {
                                    hit_cslot = Some(cslot);
                                    if self.vb_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen
                                    {
                                        self.vb_contiguous_cache
                                            .touch_entry(cslot, cache_gen, cur_frame);
                                        if hint.src == VB_HINT_SRC_SHARED_POOL {
                                            self.vb_shared_pools[0].last_touch_frame = frame_tag;
                                        } else {
                                            self.vertex_buffers_pool[index].last_touch_frame =
                                                frame_tag;
                                        }
                                    }
                                } else if self.vertex_buffers_cached[index]
                                    .covers_single_range(cache_gen, pa, size)
                                {
                                    self.vertex_buffers_cached[index].touch_used_frame(cur_frame);
                                    if hint.src == VB_HINT_SRC_SHARED_POOL {
                                        self.vb_shared_pools[0].last_touch_frame = frame_tag;
                                    } else {
                                        self.vertex_buffers_pool[index].last_touch_frame =
                                            frame_tag;
                                    }
                                } else if self.last_cache_generation == cache_gen {
                                    if let Some(buf) = self.phys_buf_cache.peek(pa, size) {
                                        buf.touch_used_frame(cur_frame);
                                        if hint.src == VB_HINT_SRC_SHARED_POOL {
                                            self.vb_shared_pools[0].last_touch_frame = frame_tag;
                                        } else {
                                            self.vertex_buffers_pool[index].last_touch_frame =
                                                frame_tag;
                                        }
                                    }
                                }
                            }
                        } else if Self::region_cache_slot_matches_va(
                            &self.vb_contiguous_cache,
                            cslot,
                            gpu_va,
                            req_end,
                            hint.va_base,
                            hint.pa_base,
                            vb_epoch,
                        ) {
                            hit_cslot = Some(cslot);
                            if self.vb_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen {
                                has_valid_buf = true;
                                self.vb_contiguous_cache
                                    .touch_entry(cslot, cache_gen, cur_frame);
                                if hint.src == VB_HINT_SRC_SHARED_POOL {
                                    self.vb_shared_pools[0]
                                        .set_meta_from_cache(&self.vb_contiguous_cache, cslot);
                                } else {
                                    self.vertex_buffers_pool[index]
                                        .set_meta_from_cache(&self.vb_contiguous_cache, cslot);
                                }
                            }
                        }
                        if hint.src == VB_HINT_SRC_SHARED_POOL {
                            self.vertex_buffers_pool[index]
                                .set_meta_from_pool(&self.vb_shared_pools[0]);
                        }
                    }
                    Some(pa)
                } else {
                    self.ensure_vb_region_hash_gen(vb_epoch);
                    if self.vertex_buffers_pool[index].contains_va(gpu_va, req_end) {
                        #[cfg(test)]
                        {
                            self.vb_contiguous_cache.hits += 1;
                        }
                        let (pa, p_va, p_pa, p_cslot, p_gen, p_touch) = {
                            let pool = &self.vertex_buffers_pool[index];
                            (
                                pool.pa_base + (gpu_va - pool.va_base),
                                pool.va_base,
                                pool.pa_base,
                                usize::from(pool.cache_slot),
                                pool.cache_gen,
                                pool.last_touch_frame,
                            )
                        };
                        pool_hint = Some((p_cslot, p_va, p_pa));
                        if p_gen == cache_gen {
                            has_valid_buf = true;
                            if p_touch != frame_tag {
                                if Self::region_cache_slot_matches_va(
                                    &self.vb_contiguous_cache,
                                    p_cslot,
                                    gpu_va,
                                    req_end,
                                    p_va,
                                    p_pa,
                                    vb_epoch,
                                ) {
                                    hit_cslot = Some(p_cslot);
                                    if self.vb_contiguous_cache.hot_meta[p_cslot].buf_gen
                                        == cache_gen
                                    {
                                        self.vb_contiguous_cache
                                            .touch_entry(p_cslot, cache_gen, cur_frame);
                                        self.vertex_buffers_pool[index].last_touch_frame =
                                            frame_tag;
                                    }
                                } else if self.vertex_buffers_cached[index]
                                    .covers_single_range(cache_gen, pa, size)
                                {
                                    self.vertex_buffers_cached[index].touch_used_frame(cur_frame);
                                    self.vertex_buffers_pool[index].last_touch_frame = frame_tag;
                                } else if self.last_cache_generation == cache_gen {
                                    if let Some(buf) = self.phys_buf_cache.peek(pa, size) {
                                        buf.touch_used_frame(cur_frame);
                                        self.vertex_buffers_pool[index].last_touch_frame =
                                            frame_tag;
                                    }
                                }
                            }
                        } else if Self::region_cache_slot_matches_va(
                            &self.vb_contiguous_cache,
                            p_cslot,
                            gpu_va,
                            req_end,
                            p_va,
                            p_pa,
                            vb_epoch,
                        ) {
                            hit_cslot = Some(p_cslot);
                            if self.vb_contiguous_cache.hot_meta[p_cslot].buf_gen == cache_gen {
                                has_valid_buf = true;
                                self.vb_contiguous_cache
                                    .touch_entry(p_cslot, cache_gen, cur_frame);
                                self.vertex_buffers_pool[index]
                                    .set_meta_from_cache(&self.vb_contiguous_cache, p_cslot);
                            }
                        }
                        Some(pa)
                    } else {
                        let hset = vb_region_hash_set(gpu_va);
                        if let Some((pa, e_va, e_pa, e_end, cslot, need_touch)) =
                            lookup_compact_hash_set(
                                &mut self.vb_region_hash[hset],
                                gpu_va,
                                req_end,
                                frame_tag,
                            )
                            .or_else(|| {
                                let cset = coarse_region_hash_set(gpu_va);
                                let hit = lookup_compact_hash_set(
                                    &mut self.vb_coarse_region_hash[cset],
                                    gpu_va,
                                    req_end,
                                    frame_tag,
                                )?;
                                insert_ubo_hash_entry(
                                    &mut self.vb_region_hash[hset],
                                    hit.1,
                                    hit.3,
                                    hit.2,
                                    frame_tag,
                                    u16::try_from(hit.4).unwrap_or(UBO_HASH_NO_SLOT),
                                );
                                Some(hit)
                            })
                        {
                            #[cfg(test)]
                            {
                                self.vb_contiguous_cache.hits += 1;
                            }
                            if self.vertex_buffers_cached[index]
                                .covers_single_range(cache_gen, pa, size)
                            {
                                has_valid_buf = true;
                                if need_touch {
                                    self.vertex_buffers_cached[index].touch_used_frame(cur_frame);
                                }
                                let pool_gen = if self.vertex_buffers_cached[index].bufs[0]
                                    .as_deref()
                                    .is_some_and(|b| {
                                        b.fully_contains(e_pa, e_end.saturating_sub(e_va))
                                    }) {
                                    cache_gen
                                } else {
                                    NO_CACHE_GEN
                                };
                                self.vertex_buffers_pool[index].set_meta_raw_with_slot(
                                    e_va,
                                    e_end,
                                    e_pa,
                                    pool_gen,
                                    frame_tag,
                                    u16::try_from(cslot).unwrap_or(UBO_HASH_NO_SLOT),
                                );
                            } else if Self::region_cache_slot_matches_va(
                                &self.vb_contiguous_cache,
                                cslot,
                                gpu_va,
                                req_end,
                                e_va,
                                e_pa,
                                vb_epoch,
                            ) {
                                has_valid_buf =
                                    self.vb_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen;
                                if need_touch && has_valid_buf {
                                    self.vb_contiguous_cache
                                        .touch_entry(cslot, cache_gen, cur_frame);
                                }
                                self.vertex_buffers_pool[index]
                                    .set_meta_from_cache(&self.vb_contiguous_cache, cslot);
                                hit_cslot = Some(cslot);
                            } else {
                                hash_span = Some((e_va, e_end, e_pa));
                                let mut touched_frame = frame_tag;
                                let mut pool_gen = NO_CACHE_GEN;
                                if self.last_cache_generation == cache_gen {
                                    if let Some(buf) = self.phys_buf_cache.peek(pa, size) {
                                        has_valid_buf = true;
                                        if need_touch {
                                            buf.touch_used_frame(cur_frame);
                                        }
                                        if buf.fully_contains(e_pa, e_end.saturating_sub(e_va)) {
                                            pool_gen = cache_gen;
                                        }
                                    } else if need_touch {
                                        touched_frame = UBO_HASH_UNTOUCHED_FRAME;
                                    }
                                } else if need_touch {
                                    touched_frame = UBO_HASH_UNTOUCHED_FRAME;
                                }
                                self.vertex_buffers_pool[index].set_meta_raw(
                                    e_va,
                                    e_end,
                                    e_pa,
                                    pool_gen,
                                    touched_frame,
                                );
                            }
                            hit_src = 1;
                            Some(pa)
                        } else if let Some(way) = self
                            .vb_shared_pools
                            .iter()
                            .position(|pool| pool.contains_va(gpu_va, req_end))
                        {
                            if way != 0 {
                                self.vb_shared_pools[..=way].rotate_right(1);
                            }
                            #[cfg(test)]
                            {
                                self.vb_contiguous_cache.hits += 1;
                            }
                            let (pa, p_va, p_end, p_pa, p_slot, p_gen, p_touch) = {
                                let pool = &self.vb_shared_pools[0];
                                (
                                    pool.pa_base + (gpu_va - pool.va_base),
                                    pool.va_base,
                                    pool.va_end,
                                    pool.pa_base,
                                    pool.cache_slot,
                                    pool.cache_gen,
                                    pool.last_touch_frame,
                                )
                            };
                            let cslot = usize::from(p_slot);
                            pool_hint = Some((cslot, p_va, p_pa));
                            if p_gen == cache_gen {
                                has_valid_buf = true;
                                if p_touch != frame_tag {
                                    if Self::region_cache_slot_matches_va(
                                        &self.vb_contiguous_cache,
                                        cslot,
                                        gpu_va,
                                        req_end,
                                        p_va,
                                        p_pa,
                                        vb_epoch,
                                    ) {
                                        hit_cslot = Some(cslot);
                                        if self.vb_contiguous_cache.hot_meta[cslot].buf_gen
                                            == cache_gen
                                        {
                                            self.vb_contiguous_cache
                                                .touch_entry(cslot, cache_gen, cur_frame);
                                            self.vb_shared_pools[0].last_touch_frame = frame_tag;
                                        }
                                    } else if self.vertex_buffers_cached[index]
                                        .covers_single_range(cache_gen, pa, size)
                                    {
                                        self.vertex_buffers_cached[index]
                                            .touch_used_frame(cur_frame);
                                        self.vb_shared_pools[0].last_touch_frame = frame_tag;
                                    } else if self.last_cache_generation == cache_gen {
                                        if let Some(buf) = self.phys_buf_cache.peek(pa, size) {
                                            buf.touch_used_frame(cur_frame);
                                            self.vb_shared_pools[0].last_touch_frame = frame_tag;
                                        }
                                    }
                                }
                            } else if Self::region_cache_slot_matches_va(
                                &self.vb_contiguous_cache,
                                cslot,
                                gpu_va,
                                req_end,
                                p_va,
                                p_pa,
                                vb_epoch,
                            ) {
                                hit_cslot = Some(cslot);
                                if self.vb_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen {
                                    has_valid_buf = true;
                                    self.vb_contiguous_cache
                                        .touch_entry(cslot, cache_gen, cur_frame);
                                    self.vb_shared_pools[0]
                                        .set_meta_from_cache(&self.vb_contiguous_cache, cslot);
                                }
                            }
                            insert_ubo_hash_entry(
                                &mut self.vb_region_hash[hset],
                                p_va,
                                p_end,
                                p_pa,
                                frame_tag,
                                p_slot,
                            );
                            self.vertex_buffers_pool[index]
                                .set_meta_from_pool(&self.vb_shared_pools[0]);
                            hit_src = 2;
                            Some(pa)
                        } else {
                            None
                        }
                    }
                };

                if let Some(pa) = fast_pa {
                    if self.diag_ib_vb.enabled {
                        if hit_src == 1 {
                            self.diag_ib_vb.vb_hash_hit += 1;
                        } else {
                            self.diag_ib_vb.vb_pool_hit += 1;
                        }
                    }
                    if !has_valid_buf {
                        if self.vertex_buffers_cached[index]
                            .covers_single_range(cache_gen, pa, size)
                        {
                            self.vertex_buffers_cached[index].touch_used_frame(cur_frame);
                            has_valid_buf = true;
                        } else if self.last_cache_generation == cache_gen
                            && self.phys_buf_cache.peek(pa, size).is_some()
                        {
                            has_valid_buf = true;
                        }
                    }
                    let mut post_cache_gen = cache_gen;
                    let mut refreshed_buf: Option<Arc<Buffer>> = None;
                    if !has_valid_buf {
                        let (rgen, rbuf) = self.refresh_va_hit_buffer(
                            buffer_cache,
                            pa,
                            size,
                            BufferStage::VertexBuffer,
                        );
                        post_cache_gen = rgen;
                        if let Some(ref buf) = rbuf {
                            let refreshed_cslot = hit_cslot.filter(|&cslot| {
                                self.vb_contiguous_cache.refresh_slot_buf(
                                    cslot,
                                    buf,
                                    post_cache_gen,
                                    cur_frame,
                                )
                            });
                            if hit_src == 2 {
                                if let Some(cslot) = refreshed_cslot {
                                    self.vb_shared_pools[0]
                                        .set_meta_from_cache(&self.vb_contiguous_cache, cslot);
                                } else {
                                    self.vb_shared_pools[0].refresh_buf(
                                        buf,
                                        post_cache_gen,
                                        frame_tag,
                                    );
                                }
                                self.vertex_buffers_pool[index]
                                    .set_meta_from_pool(&self.vb_shared_pools[0]);
                            } else if hit_src == 0 {
                                if let Some(cslot) = refreshed_cslot {
                                    self.vertex_buffers_pool[index]
                                        .set_meta_from_cache(&self.vb_contiguous_cache, cslot);
                                } else {
                                    self.vertex_buffers_pool[index].refresh_buf(
                                        buf,
                                        post_cache_gen,
                                        frame_tag,
                                    );
                                }
                            } else if let Some(cslot) = hit_cslot {
                                self.vertex_buffers_pool[index]
                                    .set_meta_from_cache(&self.vb_contiguous_cache, cslot);
                            } else if let Some((e_va, e_end, e_pa)) = hash_span {
                                self.vertex_buffers_pool[index].set_meta_raw(
                                    e_va,
                                    e_end,
                                    e_pa,
                                    NO_CACHE_GEN,
                                    frame_tag,
                                );
                                self.vertex_buffers_pool[index].refresh_buf(
                                    buf,
                                    post_cache_gen,
                                    frame_tag,
                                );
                            }
                        }
                        refreshed_buf = rbuf;
                    }
                    let covering = ContiguousRange {
                        gpu_va,
                        verified_size: size,
                        pa,
                        remap_gen: vb_epoch,
                        cache_gen: post_cache_gen,
                    };
                    self.last_vb_va[index] = (gpu_va, size, vb_epoch, post_cache_gen);
                    self.vertex_buffers_covering[index] = covering;
                    self.vertex_buffers_enable_mask |= 1u32 << index;
                    let slot_covers = self.vertex_buffers_cached[index].covers_single_range(
                        post_cache_gen,
                        pa,
                        size,
                    );
                    let vb = &mut self.vertex_buffers[index];
                    if !is_single_range(&vb.range, pa, size) {
                        vb.range.set_single(pa, size);
                        self.vertex_buffers_cached[index].invalidate_range();
                        self.vertex_buffers_dirty_mask |= 1u16 << index;
                    }
                    if !slot_covers
                        && (self.vertex_buffers_cached[index].cache_gen != post_cache_gen
                            || !self.vertex_buffers_cached[index].promote_matching(pa, size))
                    {
                        let src_buf = refreshed_buf
                            .as_ref()
                            .or_else(|| {
                                if let Some(c) = hit_cslot {
                                    self.vb_contiguous_cache.buf_for_gen(c, post_cache_gen)
                                } else if let Some((cslot, p_va, p_pa)) = pool_hint {
                                    if Self::region_cache_slot_matches(
                                        &self.vb_contiguous_cache,
                                        cslot,
                                        gpu_va,
                                        req_end,
                                        p_va,
                                        p_pa,
                                        vb_epoch,
                                        post_cache_gen,
                                    ) {
                                        self.vb_contiguous_cache.buf_for_gen(cslot, post_cache_gen)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            })
                            .or_else(|| {
                                (self.last_cache_generation == post_cache_gen)
                                    .then(|| self.phys_buf_cache.find(pa, size))
                                    .flatten()
                            });
                        if let Some(buf) = src_buf {
                            self.vertex_buffers_cached[index].seed_buf_after_miss(
                                buf,
                                pa,
                                size,
                                post_cache_gen,
                                BOUND_KIND_VB,
                            );
                        }
                    }
                    return (true, post_cache_gen);
                }
            }
        }

        self.set_vertex_buffer_miss(
            buffer_cache,
            memory_manager,
            index,
            gpu_va,
            size,
            bound,
            key,
            remap_gen,
            vb_epoch,
            cache_gen,
            cur_frame,
            frame_tag,
        )
    }

    /// Cold miss tail for [`Self::set_vertex_buffer_fast`], outlined so the hot
    /// pool/hash path keeps a minimal instruction footprint and stack frame.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn set_vertex_buffer_miss(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        index: usize,
        gpu_va: u64,
        size: u64,
        bound: ContiguousRange,
        key: (u64, u64, u64, u64),
        remap_gen: u64,
        vb_epoch: u64,
        cache_gen: u64,
        cur_frame: u64,
        frame_tag: u32,
    ) -> (bool, u64) {
        if size != 0 {
            if let Some(req_end) = gpu_va.checked_add(size) {
                if self.is_cached_unmapped(gpu_va, size, remap_gen) {
                    if self.diag_ib_vb.enabled {
                        self.diag_ib_vb.vb_unmap_hit += 1;
                    }
                    self.vb_l0
                        .track_verified_va_span(memory_manager, gpu_va, req_end, remap_gen);
                    self.bind_unmapped_vb(index, key, size);
                    return (false, cache_gen);
                }
            }
        }

        // O(1) direct-mapped VA lookup ahead of the `vb_contiguous_cache` probe.
        if gpu_va != 0 && size != 0 {
            let slot = contiguous_cache_hash(gpu_va);
            let known = self.contiguous_cache[slot];
            if known.covers(gpu_va, size, remap_gen, cache_gen) {
                if self.diag_ib_vb.enabled {
                    self.diag_ib_vb.vb_direct_hit += 1;
                }
                self.vb_l0.track_verified_va_span(
                    memory_manager,
                    known.gpu_va,
                    known.gpu_va.saturating_add(known.verified_size),
                    remap_gen,
                );
                self.last_vb_va[index] = key;
                self.vertex_buffers_covering[index] = ContiguousRange {
                    remap_gen: vb_epoch,
                    ..known
                };
                self.vertex_buffers_enable_mask |= 1u32 << index;
                let vb = &mut self.vertex_buffers[index];
                if !is_single_range(&vb.range, known.pa, known.verified_size) {
                    vb.range.set_single(known.pa, known.verified_size);
                    self.vertex_buffers_cached[index].invalidate_range();
                    self.vertex_buffers_dirty_mask |= 1u16 << index;
                }
                return (true, cache_gen);
            }
        }

        // Enclosing-pool + covering-buffer lookup/extension via `vb_contiguous_cache`
        // (O(1) candidate probing — zero linear 1,024-entry scans on cold misses).
        let mut pre_snap_opt = None;
        if gpu_va != 0 && size != 0 {
            if let Some(req_end) = gpu_va.checked_add(size) {
                let pre_snap =
                    TrackedL0Domain::snapshot_va_with_neighbors(memory_manager, gpu_va, size);
                if let Some((pa, slot_idx)) = self.lookup_or_extend_vb_contiguous_fast(
                    memory_manager,
                    gpu_va,
                    req_end,
                    vb_epoch,
                    cache_gen,
                    cur_frame,
                ) {
                    let meta = self.vb_contiguous_cache.hot_meta[slot_idx];
                    self.vb_l0.track_va_span_with_snapshot(
                        memory_manager,
                        meta.va_base,
                        meta.va_end,
                        remap_gen,
                        &pre_snap,
                    );
                    let mut post_cache_gen = cache_gen;
                    let mut refreshed_buf: Option<Arc<Buffer>> = None;
                    if meta.buf_gen != cache_gen {
                        let (rgen, rbuf) = self.refresh_va_hit_buffer(
                            buffer_cache,
                            pa,
                            size,
                            BufferStage::VertexBuffer,
                        );
                        post_cache_gen = rgen;
                        if let Some(ref buf) = rbuf {
                            let _ = self.vb_contiguous_cache.refresh_slot_buf(
                                slot_idx,
                                buf,
                                post_cache_gen,
                                cur_frame,
                            );
                        }
                        refreshed_buf = rbuf;
                    }
                    self.ensure_vb_region_hash_gen(vb_epoch);
                    self.vertex_buffers_pool[index]
                        .set_meta_from_cache(&self.vb_contiguous_cache, slot_idx);
                    self.record_vb_shared_pool(slot_idx);
                    fill_compact_hash_from_cache::<
                        VB_CONTIGUOUS_CACHE_LEN,
                        VB_REGION_HASH_SETS,
                        VB_REGION_HASH_WAYS,
                        VB_REGION_HASH_SHIFT,
                        VB_REGION_HASH_MAX_FILL,
                    >(
                        &mut self.vb_region_hash,
                        vb_region_hash_set,
                        &self.vb_contiguous_cache,
                        slot_idx,
                        gpu_va,
                        frame_tag,
                    );
                    fill_coarse_hash_from_cache(
                        &mut self.vb_coarse_region_hash,
                        &self.vb_contiguous_cache,
                        slot_idx,
                        gpu_va,
                        frame_tag,
                    );
                    if self.diag_ib_vb.enabled {
                        self.diag_ib_vb.vb_cache_hit += 1;
                    }
                    let covering = ContiguousRange {
                        gpu_va,
                        verified_size: size,
                        pa,
                        remap_gen: vb_epoch,
                        cache_gen: post_cache_gen,
                    };
                    self.last_vb_va[index] = (gpu_va, size, vb_epoch, post_cache_gen);
                    self.vertex_buffers_covering[index] = covering;
                    self.vertex_buffers_enable_mask |= 1u32 << index;
                    let vb = &mut self.vertex_buffers[index];
                    if !is_single_range(&vb.range, pa, size) {
                        vb.range.set_single(pa, size);
                        self.vertex_buffers_cached[index].invalidate_range();
                        self.vertex_buffers_dirty_mask |= 1u16 << index;
                    }
                    if !self.vertex_buffers_cached[index].covers_single_range(
                        post_cache_gen,
                        pa,
                        size,
                    ) {
                        let src_buf = refreshed_buf.as_ref().or_else(|| {
                            self.vb_contiguous_cache
                                .buf_for_gen(slot_idx, post_cache_gen)
                        });
                        if let Some(buf) = src_buf {
                            self.vertex_buffers_cached[index].seed_buf(
                                buf,
                                pa,
                                size,
                                post_cache_gen,
                                BOUND_KIND_VB,
                            );
                        }
                    }
                    return (true, post_cache_gen);
                }
                pre_snap_opt = Some(pre_snap);
            }
        }

        #[cfg(test)]
        {
            self.vb_contiguous_cache.misses += 1;
        }

        let pre_snap = pre_snap_opt.unwrap_or_else(|| {
            TrackedL0Domain::snapshot_va_with_neighbors(memory_manager, gpu_va, size)
        });
        let (range, covering, multi_hit) = self.translate_covering_range(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            BufferStage::VertexBuffer,
            &bound,
        );
        if self.diag_ib_vb.enabled {
            if multi_hit {
                self.diag_ib_vb.vb_multi_hit += 1;
            } else if covering.verified_size != 0 {
                self.diag_ib_vb.vb_slow_contig += 1;
            } else if range.is_unmapped() {
                self.diag_ib_vb.vb_slow_unmap += 1;
            } else {
                self.diag_ib_vb.vb_slow_multi += 1;
            }
        }
        let post_cache_gen = buffer_cache.removal_generation();
        let eff_raw_remap = if covering.verified_size != 0 {
            covering.remap_gen
        } else {
            remap_gen
        };
        let post_vb_epoch = self.resolve_vb_epoch(memory_manager, eff_raw_remap);
        self.last_vb_va[index] = (gpu_va, size, post_vb_epoch, post_cache_gen);
        let mut inserted_pool_slot = None;
        if covering.verified_size != 0 {
            self.vertex_buffers_covering[index] = ContiguousRange {
                remap_gen: post_vb_epoch,
                cache_gen: post_cache_gen,
                ..covering
            };
            let buf = if self.last_cache_generation == covering.cache_gen {
                self.phys_buf_cache
                    .find(covering.pa, covering.verified_size)
                    .cloned()
            } else {
                None
            }
            .or_else(|| buffer_cache.find_buffer_arc(covering.pa, covering.verified_size));
            if let Some(buf) = buf {
                inserted_pool_slot = self.vb_contiguous_cache.insert_with_lookahead(
                    covering.gpu_va,
                    covering.verified_size,
                    covering.pa,
                    buf,
                    post_vb_epoch,
                    post_cache_gen,
                    cur_frame,
                    Some(memory_manager),
                    IB_INSERT_LOOKAHEAD_MIN_BUF,
                    IB_INSERT_LOOKAHEAD_MAX,
                );
                if let Some(slot_idx) = inserted_pool_slot {
                    let meta = self.vb_contiguous_cache.hot_meta[slot_idx];
                    self.vb_l0.track_va_span_with_snapshot(
                        memory_manager,
                        meta.va_base,
                        meta.va_end,
                        eff_raw_remap,
                        &pre_snap,
                    );
                    self.ensure_vb_region_hash_gen(post_vb_epoch);
                    self.vertex_buffers_pool[index]
                        .set_meta_from_cache(&self.vb_contiguous_cache, slot_idx);
                    self.record_vb_shared_pool(slot_idx);
                    fill_compact_hash_from_cache::<
                        VB_CONTIGUOUS_CACHE_LEN,
                        VB_REGION_HASH_SETS,
                        VB_REGION_HASH_WAYS,
                        VB_REGION_HASH_SHIFT,
                        VB_REGION_HASH_MAX_FILL,
                    >(
                        &mut self.vb_region_hash,
                        vb_region_hash_set,
                        &self.vb_contiguous_cache,
                        slot_idx,
                        covering.gpu_va,
                        frame_tag,
                    );
                    fill_coarse_hash_from_cache(
                        &mut self.vb_coarse_region_hash,
                        &self.vb_contiguous_cache,
                        slot_idx,
                        covering.gpu_va,
                        frame_tag,
                    );
                }
            }
            if inserted_pool_slot.is_none() {
                self.vb_l0.track_va_span_with_snapshot(
                    memory_manager,
                    covering.gpu_va,
                    covering.gpu_va.saturating_add(covering.verified_size),
                    eff_raw_remap,
                    &pre_snap,
                );
            }
        } else {
            self.vertex_buffers_covering[index] = ContiguousRange::NONE;
            self.vb_l0.track_va_span_with_snapshot(
                memory_manager,
                gpu_va,
                gpu_va.saturating_add(size.max(1)),
                remap_gen,
                &pre_snap,
            );
        }

        if range.is_unmapped() {
            self.record_unmapped_va(gpu_va, size, remap_gen);
            self.vertex_buffers_enable_mask &= !(1u32 << index);
        } else {
            self.vertex_buffers_enable_mask |= 1u32 << index;
        }

        let vb = &mut self.vertex_buffers[index];
        if vb.range != range {
            vb.range = range;
            self.vertex_buffers_cached[index].invalidate_range();
            if covering.verified_size != 0
                && !self.vertex_buffers_cached[index].covers_single_range(
                    post_cache_gen,
                    covering.pa,
                    covering.verified_size,
                )
            {
                let pool_buf = inserted_pool_slot
                    .and_then(|slot_idx| self.vb_contiguous_cache.buffers[slot_idx].as_ref());
                if let Some(buf) = pool_buf {
                    self.vertex_buffers_cached[index].seed_buf(
                        buf,
                        covering.pa,
                        covering.verified_size,
                        post_cache_gen,
                        BOUND_KIND_VB,
                    );
                }
            }
            self.vertex_buffers_dirty_mask |= 1u16 << index;
        }
        (
            !self.vertex_buffers[index].range.is_unmapped(),
            post_cache_gen,
        )
    }

    // -----------------------------------------------------------------------
    // Transform feedback buffers
    // -----------------------------------------------------------------------

    /// Set a transform feedback buffer.
    pub fn set_transform_feedback_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        index: usize,
        gpu_va: u64,
        size: u64,
    ) {
        let range = buffer_cache.translate_and_create_multi_buffers(
            memory_manager,
            gpu_va,
            size,
            BufferStage::TransformFeedback,
        );

        self.transform_feedback_buffers[index] =
            BufferBounds::new(range, BufferUsageFlags::empty());
        self.transform_feedback_buffers_dirty = true;
    }

    // -----------------------------------------------------------------------
    // Compute buffers
    // -----------------------------------------------------------------------

    /// Temporary diagnostic helper to read back a compute storage buffer during `frame_dump`.
    pub fn read_compute_storage_buffer_for_dump<R: Renderer>(
        &self,
        renderer: &R,
        buffer_cache: &BufferCache,
        index: usize,
        max_bytes: usize,
    ) -> Vec<u8> {
        let Some(bounds) = self.cp_storage_buffers.buffers.get(index) else {
            return Vec::new();
        };
        if bounds.range.is_unmapped() {
            return Vec::new();
        }
        let br =
            buffer_cache.get_buffer_range_from_multi(&bounds.range, BufferStage::Compute, false);
        if br.handle == ryujinx_graphics_gal::BufferHandle::NULL || br.size == 0 {
            return Vec::new();
        }
        let len = (br.size as usize).min(max_bytes) as i32;
        renderer.get_buffer_data(br.handle, br.offset, len)
    }

    /// Looks up `[gpu_va, req_end)` in the 32-way MRU [`Self::cp_sb_pool`],
    /// promoting any hit in ways `1..` to way `0`, populating
    /// [`Self::cp_sb_region_hash`] for the accessed 64 KiB granule, and
    /// returning `(pa, buf_valid)`. When `require_valid_buf` is `true`, only
    /// entries whose backing host buffer is verified for `cache_gen` match.
    #[inline]
    fn lookup_cp_sb_pool(
        &mut self,
        gpu_va: u64,
        req_end: u64,
        remap_gen: u64,
        cache_gen: u64,
        cur_frame: u64,
        require_valid_buf: bool,
    ) -> Option<(u64, bool)> {
        let matches = |pool: &EnclosingPool| {
            if require_valid_buf {
                pool.contains(gpu_va, req_end, remap_gen, cache_gen)
            } else {
                pool.contains_va(gpu_va, req_end, remap_gen)
            }
        };
        let hit = if matches(&self.cp_sb_pool[0]) {
            true
        } else if let Some(rel) = self.cp_sb_pool[1..].iter().position(matches) {
            self.cp_sb_pool[..=rel + 1].rotate_right(1);
            true
        } else {
            false
        };
        if !hit {
            return None;
        }
        let buf_valid = self.cp_sb_pool[0].cache_gen == cache_gen;
        let pa = if buf_valid {
            self.cp_sb_pool[0].translate(gpu_va, cur_frame)
        } else {
            self.cp_sb_pool[0].pa_base + (gpu_va - self.cp_sb_pool[0].va_base)
        };
        let va_base = self.cp_sb_pool[0].va_base;
        let va_end = self.cp_sb_pool[0].va_end;
        let pa_base = self.cp_sb_pool[0].pa_base;
        let cache_slot = self.cp_sb_pool[0].cache_slot;
        self.cp_sb_last_hit_cache_slot = cache_slot;
        self.ensure_cp_sb_region_hash_gen(remap_gen);
        let frame_tag = if buf_valid {
            (cur_frame & 0x7FFF_FFFF) as u32
        } else {
            UBO_HASH_UNTOUCHED_FRAME
        };
        self.cp_sb_region_hash[cp_sb_region_hash_slot(gpu_va)] = UboHashEntry {
            va_base,
            va_end,
            pa_base,
            last_touch_frame: frame_tag,
            cache_slot,
        };
        Some((pa, buf_valid))
    }

    /// Refreshes a stale `cp_sb` cache hit with live `buf` at `post_cache_gen`,
    /// or evicts/shrinks orphaned or split coalesced entries and re-records the
    /// valid sub-span so `try_lookup_compute_sb_pool_with_frame` hits in O(1) on
    /// the very next dispatch.
    #[allow(clippy::too_many_arguments)]
    fn refresh_or_rerecord_cp_sb_hit(
        &mut self,
        gpu_va: u64,
        size: u64,
        pa: u64,
        hit_va_base: u64,
        hit_va_end: u64,
        hit_pa_base: u64,
        cslot_opt: Option<usize>,
        from_pool: bool,
        buf: &Arc<Buffer>,
        remap_gen: u64,
        post_cache_gen: u64,
        cur_frame: u64,
    ) {
        if let Some(cslot) = cslot_opt {
            if self
                .cp_sb_contiguous_cache
                .refresh_slot_buf(cslot, buf, post_cache_gen, cur_frame)
            {
                if from_pool {
                    if self.cp_sb_pool[0].refresh_buf(buf, post_cache_gen, cur_frame) {
                        self.cp_sb_last_hit_cache_slot =
                            u16::try_from(cslot).unwrap_or(UBO_HASH_NO_SLOT);
                        self.fill_cp_sb_region_hash(cslot, gpu_va, cur_frame);
                        return;
                    }
                } else {
                    self.record_cp_sb_pool(cslot, gpu_va, cur_frame);
                    return;
                }
            }
        }

        // Either `cslot_opt` was `None` (orphaned hash/pool slot whose
        // `cp_sb_contiguous_cache` entry was evicted) OR `buf` is a split/smaller
        // physical buffer that no longer covers the full coalesced `span_len`.
        // Evict/shrink the stale entries and re-record the covered sub-span at
        // `post_cache_gen`.
        self.cp_sb_region_hash[cp_sb_region_hash_slot(gpu_va)] = UboHashEntry::EMPTY;
        let req_end = gpu_va.saturating_add(size);
        let old_pa_end = hit_pa_base.saturating_add(hit_va_end.saturating_sub(hit_va_base));
        let new_pa_start = hit_pa_base.max(buf.address());
        let new_pa_end = old_pa_end.min(buf.end_address());
        let (new_va_base, new_va_end, new_pa_base) =
            if new_pa_start <= pa && pa.saturating_add(size) <= new_pa_end {
                let vb = hit_va_base.saturating_add(new_pa_start - hit_pa_base);
                let ve = hit_va_base.saturating_add(new_pa_end - hit_pa_base);
                (vb, ve, new_pa_start)
            } else {
                (gpu_va, req_end, pa)
            };

        if let Some(cslot) = cslot_opt {
            if self.cp_sb_contiguous_cache.shrink_slot_buf(
                cslot,
                new_va_base,
                new_va_end,
                new_pa_base,
                buf,
                post_cache_gen,
                cur_frame,
            ) {
                if from_pool {
                    self.cp_sb_pool[0].set_from_cache(&self.cp_sb_contiguous_cache, cslot);
                    self.cp_sb_last_hit_cache_slot =
                        u16::try_from(cslot).unwrap_or(UBO_HASH_NO_SLOT);
                    self.fill_cp_sb_region_hash(cslot, gpu_va, cur_frame);
                } else {
                    self.record_cp_sb_pool(cslot, gpu_va, cur_frame);
                }
                return;
            }
        }

        if from_pool {
            self.cp_sb_pool[0] = EnclosingPool::EMPTY;
        } else {
            for pool in &mut self.cp_sb_pool {
                if pool.contains_va(gpu_va, req_end, remap_gen) && pool.cache_gen != post_cache_gen
                {
                    *pool = EnclosingPool::EMPTY;
                }
            }
        }
        let covered_len = new_va_end.saturating_sub(new_va_base).max(size);
        let (ins_va, ins_pa, ins_len) = if new_va_base <= gpu_va && req_end <= new_va_end {
            (new_va_base, new_pa_base, covered_len)
        } else {
            (gpu_va, pa, size)
        };
        if let Some(new_slot) = self.cp_sb_contiguous_cache.insert_with_lookahead(
            ins_va,
            ins_len,
            ins_pa,
            Arc::clone(buf),
            remap_gen,
            post_cache_gen,
            cur_frame,
            None,
            0,
            0,
        ) {
            self.record_cp_sb_pool(new_slot, gpu_va, cur_frame);
        }
    }

    /// Inserts or updates `cp_sb_contiguous_cache[slot_idx]` at MRU way `0` of
    /// [`Self::cp_sb_pool`] and populates [`Self::cp_sb_region_hash`].
    #[inline]
    fn record_cp_sb_pool(&mut self, slot_idx: usize, focus_va: u64, cur_frame: u64) {
        let meta = self.cp_sb_contiguous_cache.hot_meta[slot_idx];
        let remap_gen = self.cp_sb_contiguous_cache.remap_gen;
        if let Some(way) = self.cp_sb_pool.iter().position(|pool| {
            pool.same_linear_va(meta.va_base, meta.va_end, meta.pa_base, remap_gen)
        }) {
            if way != 0 {
                self.cp_sb_pool[..=way].rotate_right(1);
            }
            self.cp_sb_pool[0].set_from_cache(&self.cp_sb_contiguous_cache, slot_idx);
        } else {
            self.cp_sb_pool.rotate_right(1);
            self.cp_sb_pool[0].set_from_cache(&self.cp_sb_contiguous_cache, slot_idx);
        }
        self.cp_sb_last_hit_cache_slot = u16::try_from(slot_idx).unwrap_or(UBO_HASH_NO_SLOT);
        self.fill_cp_sb_region_hash(slot_idx, focus_va, cur_frame);
    }

    /// Resolves `[align_down(gpu_va, align), gpu_va + size)` from the compute
    /// storage-buffer enclosing pool / contiguous region cache without touching
    /// `MappedSizeCache` or `BufferCache`.
    ///
    /// On hit, updates `self.cp_sb_last_hit_cache_slot` / `self.cp_sb_pool[0]`
    /// and returns `Some((aligned_pa, aligned_size, pool_avail_bytes))`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn try_lookup_compute_sb_pool(
        &mut self,
        buffer_cache: &BufferCache,
        memory_manager: &MemoryManager,
        capabilities: &Capabilities,
        gpu_va: u64,
        size: u64,
        remap_gen: u64,
        cache_gen: u64,
    ) -> Option<(u64, u64, u64)> {
        self.try_lookup_compute_sb_pool_with_frame(
            memory_manager,
            capabilities.storage_buffer_offset_alignment as u64,
            gpu_va,
            size,
            remap_gen,
            cache_gen,
            buffer_cache.frame_number(),
        )
    }

    /// Same as [`Self::try_lookup_compute_sb_pool`] with caller-hoisted
    /// `(alignment, cur_frame)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn try_lookup_compute_sb_pool_with_frame(
        &mut self,
        memory_manager: &MemoryManager,
        alignment: u64,
        gpu_va: u64,
        size: u64,
        remap_gen: u64,
        cache_gen: u64,
        cur_frame: u64,
    ) -> Option<(u64, u64, u64)> {
        if gpu_va == 0 || size == 0 {
            return None;
        }
        let align_delta = gpu_va & (alignment - 1);
        let aligned_va = bit_utils::align_down_u64(gpu_va, alignment);
        let aligned_size = size.checked_add(align_delta)?;
        let req_end = aligned_va.checked_add(aligned_size)?;
        if let Some((pa, va_end, _, _)) = self
            .lookup_cp_sb_region_hash(aligned_va, req_end, remap_gen, cache_gen, cur_frame, true)
        {
            return Some((pa, aligned_size, va_end.saturating_sub(gpu_va)));
        }
        let pa = self
            .lookup_cp_sb_pool(aligned_va, req_end, remap_gen, cache_gen, cur_frame, true)
            .map(|(pa, _)| pa)
            .or_else(|| {
                self.cp_sb_contiguous_cache
                    .lookup_with_index(aligned_va, req_end, remap_gen, cache_gen, cur_frame)
                    .filter(|&(_, slot_idx)| {
                        self.cp_sb_contiguous_cache.hot_meta[slot_idx].buf_gen == cache_gen
                    })
                    .or_else(|| {
                        self.cp_sb_contiguous_cache.try_extend_with_index(
                            memory_manager,
                            aligned_va,
                            req_end,
                            remap_gen,
                            cache_gen,
                            cur_frame,
                        )
                    })
                    .map(|(pa, slot_idx)| {
                        self.record_cp_sb_pool(slot_idx, aligned_va, cur_frame);
                        pa
                    })
            })?;
        let avail = self.cp_sb_pool[0].va_end.saturating_sub(gpu_va);
        Some((pa, aligned_size, avail))
    }

    /// Binds a compute storage buffer whose aligned physical range
    /// `(aligned_pa, aligned_size)` was already verified by
    /// [`Self::try_lookup_compute_sb_pool`], pre-warming the slot's cached
    /// [`Buffer`] when needed.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn set_compute_storage_buffer_resolved(
        &mut self,
        capabilities: &Capabilities,
        index: usize,
        raw_gpu_va: u64,
        raw_size: u64,
        aligned_pa: u64,
        aligned_size: u64,
        flags: BufferUsageFlags,
        remap_gen: u64,
        cache_gen: u64,
    ) {
        let key = (raw_gpu_va, raw_size, remap_gen, cache_gen);
        if self.cp_storage_buffers.last_ubo_va[index] == key {
            self.cp_storage_buffers.set_flags(index, flags);
            return;
        }
        let alignment = capabilities.storage_buffer_offset_alignment as u64;
        record_storage_alignment(
            &mut self.unaligned_storage_buffers,
            &mut self.cp_storage_buffers,
            index,
            raw_gpu_va,
            alignment,
        );
        self.cp_storage_buffers.last_ubo_va[index] = key;
        self.cp_storage_buffers
            .set_bounds_single_ssbo(index, aligned_pa, aligned_size, flags);
        self.seed_cp_sb_slot_from_last_hit(index, aligned_pa, aligned_size, cache_gen);
    }

    /// Set a compute storage buffer.
    ///
    /// Returns `true` when the resolved binding is genuinely non-contiguous
    /// (`range.count() > 1`), allowing callers to distinguish multi-range
    /// buffers from contiguous pool-cache misses.
    #[allow(clippy::too_many_arguments)]
    pub fn set_compute_storage_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        capabilities: &Capabilities,
        index: usize,
        mut gpu_va: u64,
        mut size: u64,
        flags: BufferUsageFlags,
    ) -> bool {
        let raw_gpu_va = gpu_va;
        let raw_size = size;
        let remap_gen = memory_manager.remap_generation();
        let cache_gen = buffer_cache.removal_generation();
        let key = (raw_gpu_va, raw_size, remap_gen, cache_gen);
        if self.cp_storage_buffers.last_ubo_va[index] == key {
            self.cp_storage_buffers.set_flags(index, flags);
            return self.cp_storage_buffers.buffers[index].range.count() > 1;
        }

        let alignment = capabilities.storage_buffer_offset_alignment as u64;
        size += gpu_va & (alignment - 1);

        record_storage_alignment(
            &mut self.unaligned_storage_buffers,
            &mut self.cp_storage_buffers,
            index,
            gpu_va,
            alignment,
        );

        gpu_va = bit_utils::align_down_u64(gpu_va, alignment);

        if size == 0 {
            self.cp_storage_buffers.last_ubo_va[index] = key;
            self.cp_storage_buffers
                .set_bounds(index, MultiRange::single(PTE_UNMAPPED, 0), flags);
            return false;
        }
        if gpu_va == 0 {
            self.cp_storage_buffers.last_ubo_va[index] = key;
            self.cp_storage_buffers.set_bounds(
                index,
                MultiRange::single(PTE_UNMAPPED, size),
                flags,
            );
            return false;
        }

        if let Some(req_end) = gpu_va.checked_add(size) {
            let cur_frame = buffer_cache.frame_number();
            let mut from_pool = false;
            let hit = if let Some((pa, va_end, cslot_opt, buf_valid)) = self
                .lookup_cp_sb_region_hash(gpu_va, req_end, remap_gen, cache_gen, cur_frame, false)
            {
                let e = self.cp_sb_region_hash[cp_sb_region_hash_slot(gpu_va)];
                Some((pa, e.va_base, va_end, e.pa_base, cslot_opt, buf_valid))
            } else if let Some((pa, buf_valid)) =
                self.lookup_cp_sb_pool(gpu_va, req_end, remap_gen, cache_gen, cur_frame, false)
            {
                from_pool = true;
                let (p_va, p_end, p_pa, p_cslot) = {
                    let p = &self.cp_sb_pool[0];
                    (p.va_base, p.va_end, p.pa_base, usize::from(p.cache_slot))
                };
                let cslot_opt = Self::region_cache_slot_matches_va(
                    &self.cp_sb_contiguous_cache,
                    p_cslot,
                    gpu_va,
                    req_end,
                    p_va,
                    p_pa,
                    remap_gen,
                )
                .then_some(p_cslot);
                Some((pa, p_va, p_end, p_pa, cslot_opt, buf_valid))
            } else if let Some((pa, slot_idx)) = self
                .cp_sb_contiguous_cache
                .lookup_with_index(gpu_va, req_end, remap_gen, cache_gen, cur_frame)
                .or_else(|| {
                    self.cp_sb_contiguous_cache.try_extend_with_index(
                        memory_manager,
                        gpu_va,
                        req_end,
                        remap_gen,
                        cache_gen,
                        cur_frame,
                    )
                })
            {
                self.record_cp_sb_pool(slot_idx, gpu_va, cur_frame);
                let meta = self.cp_sb_contiguous_cache.hot_meta[slot_idx];
                let buf_valid = meta.buf_gen == cache_gen;
                Some((
                    pa,
                    meta.va_base,
                    meta.va_end,
                    meta.pa_base,
                    Some(slot_idx),
                    buf_valid,
                ))
            } else {
                None
            };
            if let Some((pa, hit_va_base, hit_va_end, hit_pa_base, cslot_opt, mut buf_valid)) = hit
            {
                let mut post_cache_gen = cache_gen;
                let mut live_buf: Option<Arc<Buffer>> = None;
                if !buf_valid {
                    let cached_hit = self.cp_storage_buffers.cached[index]
                        .covers_single_range(cache_gen, pa, size);
                    if cached_hit {
                        self.cp_storage_buffers.cached[index].touch_used_frame(cur_frame);
                    }
                    if cached_hit
                        || self.cp_storage_buffers.cached[index]
                            .try_reuse_live_way0(pa, size, cache_gen, cur_frame)
                    {
                        live_buf = self.cp_storage_buffers.cached[index].bufs[0].clone();
                        buf_valid = true;
                    } else if self.last_cache_generation == cache_gen {
                        if let Some(buf) = self.phys_buf_cache.find(pa, size).cloned() {
                            buf.touch_used_frame(cur_frame);
                            live_buf = Some(buf);
                            buf_valid = true;
                        }
                    }
                    if !buf_valid {
                        let (rgen, rbuf) = self.refresh_va_hit_buffer(
                            buffer_cache,
                            pa,
                            size,
                            BufferStage::Compute,
                        );
                        post_cache_gen = rgen;
                        live_buf = rbuf;
                    }
                    if let Some(ref buf) = live_buf {
                        self.refresh_or_rerecord_cp_sb_hit(
                            gpu_va,
                            size,
                            pa,
                            hit_va_base,
                            hit_va_end,
                            hit_pa_base,
                            cslot_opt,
                            from_pool,
                            buf,
                            remap_gen,
                            post_cache_gen,
                            cur_frame,
                        );
                    } else {
                        self.cp_sb_region_hash[cp_sb_region_hash_slot(gpu_va)] =
                            UboHashEntry::EMPTY;
                        if from_pool {
                            self.cp_sb_pool[0] = EnclosingPool::EMPTY;
                        }
                    }
                }
                self.cp_storage_buffers.last_ubo_va[index] =
                    (raw_gpu_va, raw_size, remap_gen, post_cache_gen);
                self.cp_storage_buffers
                    .set_bounds_single_ssbo(index, pa, size, flags);
                if let Some(ref buf) = live_buf {
                    if !self.cp_storage_buffers.cached[index].covers_single_range(
                        post_cache_gen,
                        pa,
                        size,
                    ) {
                        self.cp_storage_buffers.cached[index].seed_buf(
                            buf,
                            pa,
                            size,
                            post_cache_gen,
                            BOUND_KIND_SSBO,
                        );
                    }
                } else {
                    self.seed_cp_sb_slot_from_last_hit(index, pa, size, post_cache_gen);
                }
                return false;
            }
        }

        let mslot = cp_sb_multi_va_slot(gpu_va, size);
        if let Some(ref entry) = self.cp_sb_multi_va_cache[mslot] {
            if entry.gpu_va == gpu_va
                && entry.size == size
                && entry.remap_gen == remap_gen
                && entry.cache_gen == cache_gen
            {
                let range = entry.range.clone();
                let is_multi = range.count() > 1;
                self.cp_storage_buffers.last_ubo_va[index] = key;
                self.cp_storage_buffers.set_bounds(index, range, flags);
                return is_multi;
            }
        }

        let contiguous_pa = usize::try_from(size)
            .ok()
            .and_then(|sz| memory_manager.translate_contiguous(gpu_va, sz));
        if let Some(pa) = contiguous_pa {
            let buf = self.ensure_physical_buffer_arc(buffer_cache, pa, size, BufferStage::Compute);
            let post_cache_gen = buffer_cache.removal_generation();
            let cur_frame = buffer_cache.frame_number();
            self.cp_storage_buffers.last_ubo_va[index] =
                (raw_gpu_va, raw_size, remap_gen, post_cache_gen);
            self.cp_storage_buffers
                .set_bounds_single_ssbo(index, pa, size, flags);
            if let Some(buf) = buf {
                if let Some(slot_idx) = self.cp_sb_contiguous_cache.insert_with_lookahead(
                    gpu_va,
                    size,
                    pa,
                    buf,
                    remap_gen,
                    post_cache_gen,
                    cur_frame,
                    Some(memory_manager),
                    IB_INSERT_LOOKAHEAD_MIN_BUF,
                    IB_INSERT_LOOKAHEAD_MAX,
                ) {
                    self.record_cp_sb_pool(slot_idx, gpu_va, cur_frame);
                    if !self.cp_storage_buffers.cached[index].covers_single_range(
                        post_cache_gen,
                        pa,
                        size,
                    ) {
                        if let Some(ref pool_buf) = self.cp_sb_contiguous_cache.buffers[slot_idx] {
                            self.cp_storage_buffers.cached[index].seed_buf(
                                pool_buf,
                                pa,
                                size,
                                post_cache_gen,
                                BOUND_KIND_SSBO,
                            );
                        }
                    }
                }
            }
            return false;
        }

        let range = buffer_cache.translate_and_create_multi_buffers(
            memory_manager,
            gpu_va,
            size,
            BufferStage::Compute,
        );
        let post_cache_gen = buffer_cache.removal_generation();
        let is_multi = range.count() > 1;
        if is_multi {
            self.cp_sb_multi_va_cache[mslot] = Some(MultiVaCacheEntry {
                gpu_va,
                size,
                remap_gen,
                cache_gen: post_cache_gen,
                range: range.clone(),
            });
        }
        self.cp_storage_buffers.last_ubo_va[index] =
            (raw_gpu_va, raw_size, remap_gen, post_cache_gen);
        self.cp_storage_buffers.set_bounds(index, range, flags);
        is_multi
    }

    /// Resolves the current UBO L0 remap epoch for `remap_gen` so callers
    /// binding multiple compute UBO slots in one dispatch can hoist it once,
    /// performing surgical per-L0 invalidation when only
    /// `1..=SURGICAL_L0_MAX_CHANGED` tracked UBO L0 slots changed.
    #[inline]
    pub fn resolve_ubo_epoch(&mut self, memory_manager: &MemoryManager, remap_gen: u64) -> u64 {
        if let Some(ep) = self.ubo_l0.peek_verified_epoch(remap_gen) {
            return ep;
        }
        let allow_surgical = self.ubo_contiguous_cache.len <= SURGICAL_L0_MAX_CACHE_LEN
            && usize::from(self.ubo_contiguous_cache.tombstone_count)
                <= UBO_CONTIGUOUS_CACHE_LEN / 4;
        match self
            .ubo_l0
            .resolve_epoch_surgical(memory_manager, remap_gen, allow_surgical)
        {
            L0ResolveOutcome::Unchanged(epoch) | L0ResolveOutcome::FullReset(epoch) => epoch,
            L0ResolveOutcome::Surgical {
                epoch,
                changed,
                count,
            } => {
                self.invalidate_ubo_l0_slots(epoch, &changed[..usize::from(count)]);
                epoch
            }
        }
    }

    /// Set a compute uniform buffer.
    pub fn set_compute_uniform_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        index: usize,
        gpu_va: u64,
        size: u64,
    ) {
        let remap_gen = memory_manager.remap_generation();
        let cache_gen = buffer_cache.removal_generation();
        let ubo_epoch = self.resolve_ubo_epoch(memory_manager, remap_gen);
        let _ = self.set_compute_uniform_buffer_with_gens(
            buffer_cache,
            memory_manager,
            index,
            gpu_va,
            size,
            remap_gen,
            cache_gen,
            ubo_epoch,
        );
    }

    /// Set a compute uniform buffer using caller-hoisted
    /// `(remap_gen, cache_gen, ubo_epoch)` generations, returning the updated
    /// `(post_cache_gen, post_ubo_epoch)` so subsequent slots in the same
    /// dispatch stay synchronized without reloading atomic generations.
    #[allow(clippy::too_many_arguments)]
    pub fn set_compute_uniform_buffer_with_gens(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        index: usize,
        gpu_va: u64,
        size: u64,
        remap_gen: u64,
        cache_gen: u64,
        ubo_epoch: u64,
    ) -> (u64, u64) {
        let key = (gpu_va, size, ubo_epoch, cache_gen);
        if self.cp_uniform_buffers.last_ubo_va[index] == key {
            return (cache_gen, ubo_epoch);
        }
        let (prev_va, prev_sz, prev_epoch, _) = self.cp_uniform_buffers.last_ubo_va[index];
        if prev_va == gpu_va
            && prev_sz == size
            && prev_epoch == ubo_epoch
            && gpu_va != 0
            && size != 0
        {
            let range = &self.cp_uniform_buffers.buffers[index].range;
            if range.count() == 1 {
                let sub = range.get_sub_range(0);
                let pa = sub.address();
                if pa != PTE_UNMAPPED
                    && sub.size() == size
                    && self.cp_uniform_buffers.cached[index].try_reuse_live_way0(
                        pa,
                        size,
                        cache_gen,
                        buffer_cache.frame_number(),
                    )
                {
                    self.cp_uniform_buffers.last_ubo_va[index] = key;
                    return (cache_gen, ubo_epoch);
                }
            }
        }
        if gpu_va != 0 && size != 0 {
            if let Some(req_end) = gpu_va.checked_add(size) {
                self.ensure_ubo_region_hash_gen(ubo_epoch);
                let cur_frame = buffer_cache.frame_number();
                let frame_tag = (cur_frame & 0x7FFF_FFFF) as u32;
                let mut hash_cslot: Option<usize> = None;
                let mut used_pool = false;
                let mut has_valid_buf = false;
                let fast_pa = if self.cp_ubo_pool[index].contains_va(gpu_va, req_end) {
                    used_pool = true;
                    let (pa, p_va, p_pa, p_cslot, p_gen, p_touch) = {
                        let pool = &self.cp_ubo_pool[index];
                        (
                            pool.pa_base + (gpu_va - pool.va_base),
                            pool.va_base,
                            pool.pa_base,
                            usize::from(pool.cache_slot),
                            pool.cache_gen,
                            pool.last_touch_frame,
                        )
                    };
                    if p_gen == cache_gen {
                        has_valid_buf = true;
                        if p_touch != frame_tag {
                            if self.ubo_cache_slot_matches_va(
                                p_cslot, gpu_va, req_end, p_va, p_pa, ubo_epoch,
                            ) {
                                hash_cslot = Some(p_cslot);
                                if self.ubo_contiguous_cache.hot_meta[p_cslot].buf_gen == cache_gen
                                {
                                    self.ubo_contiguous_cache
                                        .touch_entry(p_cslot, cache_gen, cur_frame);
                                    self.cp_ubo_pool[index].last_touch_frame = frame_tag;
                                }
                            } else if self.cp_uniform_buffers.cached[index]
                                .covers_single_range(cache_gen, pa, size)
                            {
                                self.cp_uniform_buffers.cached[index].touch_used_frame(cur_frame);
                                self.cp_ubo_pool[index].last_touch_frame = frame_tag;
                            } else if self.last_cache_generation == cache_gen {
                                if let Some(buf) = self.phys_buf_cache.peek(pa, size) {
                                    buf.touch_used_frame(cur_frame);
                                    self.cp_ubo_pool[index].last_touch_frame = frame_tag;
                                }
                            }
                        }
                    } else if self
                        .ubo_cache_slot_matches_va(p_cslot, gpu_va, req_end, p_va, p_pa, ubo_epoch)
                    {
                        hash_cslot = Some(p_cslot);
                        if self.ubo_contiguous_cache.hot_meta[p_cslot].buf_gen == cache_gen {
                            has_valid_buf = true;
                            self.cp_ubo_pool[index].cache_gen = cache_gen;
                            if p_touch != frame_tag {
                                self.ubo_contiguous_cache
                                    .touch_entry(p_cslot, cache_gen, cur_frame);
                                self.cp_ubo_pool[index].last_touch_frame = frame_tag;
                            }
                        }
                    }
                    Some(pa)
                } else {
                    let hset = ubo_region_hash_set(gpu_va);
                    let hash_hit = lookup_compact_hash_set(
                        &mut self.ubo_region_hash[hset],
                        gpu_va,
                        req_end,
                        frame_tag,
                    );
                    if let Some((pa, e_va, e_pa, e_end, cslot, need_touch)) = hash_hit {
                        let matched_slot = self.ubo_cache_slot_matches_va(
                            cslot, gpu_va, req_end, e_va, e_pa, ubo_epoch,
                        );
                        if matched_slot {
                            has_valid_buf =
                                self.ubo_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen;
                            if need_touch && has_valid_buf {
                                self.ubo_contiguous_cache
                                    .touch_entry(cslot, cache_gen, cur_frame);
                            }
                            self.cp_ubo_pool[index]
                                .set_meta_from_cache(&self.ubo_contiguous_cache, cslot);
                            hash_cslot = Some(cslot);
                        } else {
                            let mut touched_frame = frame_tag;
                            let mut pool_gen = NO_CACHE_GEN;
                            if self.cp_uniform_buffers.cached[index]
                                .covers_single_range(cache_gen, pa, size)
                            {
                                has_valid_buf = true;
                                if need_touch {
                                    self.cp_uniform_buffers.cached[index]
                                        .touch_used_frame(cur_frame);
                                }
                                if self.cp_uniform_buffers.cached[index].bufs[0]
                                    .as_deref()
                                    .is_some_and(|b| {
                                        b.fully_contains(e_pa, e_end.saturating_sub(e_va))
                                    })
                                {
                                    pool_gen = cache_gen;
                                }
                            } else if self.last_cache_generation == cache_gen {
                                if let Some(buf) = self.phys_buf_cache.peek(pa, size) {
                                    has_valid_buf = true;
                                    if need_touch {
                                        buf.touch_used_frame(cur_frame);
                                    }
                                    if buf.fully_contains(e_pa, e_end.saturating_sub(e_va)) {
                                        pool_gen = cache_gen;
                                    }
                                } else if need_touch {
                                    touched_frame = UBO_HASH_UNTOUCHED_FRAME;
                                }
                            } else if need_touch {
                                touched_frame = UBO_HASH_UNTOUCHED_FRAME;
                            }
                            self.cp_ubo_pool[index].set_meta_raw(
                                e_va,
                                e_end,
                                e_pa,
                                pool_gen,
                                touched_frame,
                            );
                        }
                        Some(pa)
                    } else {
                        None
                    }
                };
                if let Some(pa) = fast_pa {
                    if !has_valid_buf {
                        if self.cp_uniform_buffers.cached[index]
                            .covers_single_range(cache_gen, pa, size)
                        {
                            self.cp_uniform_buffers.cached[index].touch_used_frame(cur_frame);
                            has_valid_buf = true;
                        } else if self.cp_uniform_buffers.cached[index]
                            .try_reuse_live_way0(pa, size, cache_gen, cur_frame)
                        {
                            if used_pool {
                                if let Some(ref buf) = self.cp_uniform_buffers.cached[index].bufs[0]
                                {
                                    self.cp_ubo_pool[index].refresh_buf(buf, cache_gen, frame_tag);
                                }
                            }
                            has_valid_buf = true;
                        } else if self.last_cache_generation == cache_gen
                            && self.phys_buf_cache.peek(pa, size).is_some()
                        {
                            has_valid_buf = true;
                        }
                    }
                    let mut post_cache_gen = cache_gen;
                    let mut refreshed_buf: Option<Arc<Buffer>> = None;
                    if !has_valid_buf {
                        let (rgen, rbuf) = self.refresh_va_hit_buffer(
                            buffer_cache,
                            pa,
                            size,
                            BufferStage::Compute,
                        );
                        post_cache_gen = rgen;
                        if let Some(ref buf) = rbuf {
                            if let Some(cslot) = hash_cslot {
                                let _ = self.ubo_contiguous_cache.refresh_slot_buf(
                                    cslot,
                                    buf,
                                    post_cache_gen,
                                    cur_frame,
                                );
                                self.cp_ubo_pool[index]
                                    .set_meta_from_cache(&self.ubo_contiguous_cache, cslot);
                            } else if used_pool {
                                self.cp_ubo_pool[index].refresh_buf(buf, post_cache_gen, frame_tag);
                            }
                        }
                        refreshed_buf = rbuf;
                    }
                    self.cp_uniform_buffers.last_ubo_va[index] =
                        (gpu_va, size, ubo_epoch, post_cache_gen);
                    if self
                        .cp_uniform_buffers
                        .set_bounds_single_ubo(index, pa, size)
                    {
                        self.cp_uniform_generation += 1;
                        self.cp_uniform_slot_gen[index] =
                            self.cp_uniform_slot_gen[index].wrapping_add(1);
                    }
                    if !self.cp_uniform_buffers.cached[index].covers_single_range(
                        post_cache_gen,
                        pa,
                        size,
                    ) {
                        let src_buf = refreshed_buf
                            .as_ref()
                            .or_else(|| {
                                if let Some(cslot) = hash_cslot {
                                    self.ubo_contiguous_cache.buf_for_gen(cslot, post_cache_gen)
                                } else if used_pool {
                                    let pool = &self.cp_ubo_pool[index];
                                    let cslot = usize::from(pool.cache_slot);
                                    if Self::region_cache_slot_matches(
                                        &self.ubo_contiguous_cache,
                                        cslot,
                                        gpu_va,
                                        req_end,
                                        pool.va_base,
                                        pool.pa_base,
                                        ubo_epoch,
                                        post_cache_gen,
                                    ) {
                                        self.ubo_contiguous_cache.buf_for_gen(cslot, post_cache_gen)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            })
                            .or_else(|| {
                                (self.last_cache_generation == post_cache_gen)
                                    .then(|| self.phys_buf_cache.find(pa, size))
                                    .flatten()
                            });
                        if let Some(buf) = src_buf {
                            self.cp_uniform_buffers.cached[index].seed_buf(
                                buf,
                                pa,
                                size,
                                post_cache_gen,
                                BOUND_KIND_UBO,
                            );
                        }
                    }
                    #[cfg(test)]
                    {
                        self.ubo_contiguous_cache.hits += 1;
                    }
                    return (post_cache_gen, ubo_epoch);
                }
            }
        }
        let (range, post_cache_gen, post_ubo_epoch, cached_hit) = self
            .translate_buffer_range_with_gens_and_slot(
                buffer_cache,
                memory_manager,
                gpu_va,
                size,
                BufferStage::Compute,
                remap_gen,
                ubo_epoch,
                cache_gen,
            );
        self.cp_uniform_buffers.last_ubo_va[index] = (gpu_va, size, post_ubo_epoch, post_cache_gen);

        let changed = if let Some((pa, _, _)) = cached_hit {
            self.cp_uniform_buffers
                .set_bounds_single_ubo(index, pa, size)
        } else {
            self.cp_uniform_buffers
                .set_bounds(index, range, BufferUsageFlags::empty())
        };
        if changed {
            self.cp_uniform_generation += 1;
            self.cp_uniform_slot_gen[index] = self.cp_uniform_slot_gen[index].wrapping_add(1);
        }
        if let Some((pa, slot_idx, _was_new_or_ext)) = cached_hit {
            self.ensure_ubo_region_hash_gen(post_ubo_epoch);
            self.cp_ubo_pool[index].set_meta_from_cache(&self.ubo_contiguous_cache, slot_idx);
            let frame_tag = (buffer_cache.frame_number() & 0x7FFF_FFFF) as u32;
            let meta = self.ubo_contiguous_cache.hot_meta[slot_idx];
            let slot_u16 = u16::try_from(slot_idx).unwrap_or(UBO_HASH_NO_SLOT);
            fill_ubo_hash_window(
                &mut self.ubo_region_hash,
                meta.va_base,
                meta.va_end,
                meta.pa_base,
                gpu_va,
                frame_tag,
                slot_u16,
            );
            if !self.cp_uniform_buffers.cached[index].covers_single_range(post_cache_gen, pa, size)
            {
                let src_buf = self
                    .ubo_contiguous_cache
                    .buf_for_gen(slot_idx, post_cache_gen)
                    .or_else(|| {
                        (self.last_cache_generation == post_cache_gen)
                            .then(|| self.phys_buf_cache.find(pa, size))
                            .flatten()
                    });
                if let Some(buf) = src_buf {
                    self.cp_uniform_buffers.cached[index].seed_buf(
                        buf,
                        pa,
                        size,
                        post_cache_gen,
                        BOUND_KIND_UBO,
                    );
                }
            }
        }
        (post_cache_gen, post_ubo_epoch)
    }

    // -----------------------------------------------------------------------
    // Graphics buffers
    // -----------------------------------------------------------------------

    /// Set a graphics storage buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn set_graphics_storage_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        capabilities: &Capabilities,
        stage: usize,
        index: usize,
        mut gpu_va: u64,
        mut size: u64,
        flags: BufferUsageFlags,
    ) {
        let raw_gpu_va = gpu_va;
        let raw_size = size;
        let remap_gen = memory_manager.remap_generation();
        let cache_gen = buffer_cache.removal_generation();
        let key = (raw_gpu_va, raw_size, remap_gen, cache_gen);
        if self.gp_storage_buffers[stage].last_ubo_va[index] == key {
            if self.gp_storage_buffers[stage].set_flags(index, flags) {
                self.gp_storage_dirty_stages |= 1u8 << stage;
                self.gp_storage_buffers_dirty = true;
            }
            return;
        }

        let alignment = capabilities.storage_buffer_offset_alignment as u64;
        size += gpu_va & (alignment - 1);

        record_storage_alignment(
            &mut self.unaligned_storage_buffers,
            &mut self.gp_storage_buffers[stage],
            index,
            gpu_va,
            alignment,
        );

        gpu_va = bit_utils::align_down_u64(gpu_va, alignment);

        let range = self.translate_storage_buffer_range(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            BufferStage::from_graphics_stage_index(stage),
        );
        self.gp_storage_buffers[stage].last_ubo_va[index] = (
            raw_gpu_va,
            raw_size,
            remap_gen,
            buffer_cache.removal_generation(),
        );

        if self.gp_storage_buffers[stage].set_bounds(index, range, flags) {
            self.gp_storage_dirty_stages |= 1u8 << stage;
            self.gp_storage_buffers_dirty = true;
        }
    }

    #[inline]
    fn record_gp_ubo_shared_pool(&mut self, slot_idx: usize) {
        let meta = self.ubo_contiguous_cache.hot_meta[slot_idx];
        // Admit ONLY multi-granule UBO spans (spanning more than one 128 KiB
        // `ubo_region_hash` granule) so small single-granule UBOs never evict
        // multi-MiB streaming UBO arenas while keeping
        // `UBO_REGION_HASH_FILL_GRANULES = 1`.
        if meta.va_end <= meta.va_base
            || ((meta.va_end - 1) >> UBO_REGION_HASH_SHIFT)
                <= (meta.va_base >> UBO_REGION_HASH_SHIFT)
        {
            return;
        }
        if let Some(way) = self
            .gp_ubo_shared_pools
            .iter()
            .position(|pool| pool.same_linear_va(meta.va_base, meta.va_end, meta.pa_base))
        {
            if way != 0 {
                self.gp_ubo_shared_pools[..=way].rotate_right(1);
            }
            self.gp_ubo_shared_pools[0].set_meta_from_cache(&self.ubo_contiguous_cache, slot_idx);
            return;
        }
        self.gp_ubo_shared_pools.rotate_right(1);
        self.gp_ubo_shared_pools[0].set_meta_from_cache(&self.ubo_contiguous_cache, slot_idx);
    }

    /// Enables lazy GPU-VA -> CPU-PA resolution for
    /// [`Self::set_graphics_uniform_buffer`], deferring translation until
    /// `resolve_*_pending_gp_ubos` is invoked at draw/reader boundaries.
    #[inline]
    pub const fn enable_lazy_gp_ubos(&mut self) {
        self.lazy_gp_ubos = true;
    }

    /// Reconciles `gp_uniform_buffers[stage].use_mask`'s `index` bit with the
    /// actual mapped state of `buffers[index]` after a lazy flush, bumping
    /// `gp_uniform_enable_mask_gen` if the bit differed from the optimistic
    /// `gpu_va != 0` prediction.
    #[inline]
    fn reconcile_gp_ubo_use_mask(&mut self, stage: usize, index: usize) {
        let bit = 1u32 << index;
        let mapped = !self.gp_uniform_buffers[stage].buffers[index].is_unmapped();
        let old_use_mask = self.gp_uniform_buffers[stage].use_mask;
        let new_use_mask = if mapped {
            old_use_mask | bit
        } else {
            old_use_mask & !bit
        };
        if new_use_mask != old_use_mask {
            self.gp_uniform_buffers[stage].use_mask = new_use_mask;
            self.gp_uniform_enable_mask_gen += 1;
        }
    }

    /// Resolves graphics uniform buffer `(stage, index)` for `(gpu_va, size)`
    /// against `(remap_gen, ubo_epoch, cache_gen, cur_frame)` and returns
    /// `(post_cache_gen, post_ubo_epoch)`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn resolve_gp_ubo_slot_inner(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        stage: usize,
        index: usize,
        gpu_va: u64,
        size: u64,
        remap_gen: u64,
        ubo_epoch: u64,
        cache_gen: u64,
        cur_frame: u64,
        frame_tag: u32,
        hash_gen_ensured: bool,
        is_lazy_flush: bool,
    ) -> (u64, u64) {
        let key = (gpu_va, size, ubo_epoch, cache_gen);
        if self.gp_uniform_buffers[stage].last_ubo_va[index] == key {
            if is_lazy_flush {
                if self.diag_ib_vb.enabled {
                    self.diag_ib_vb.ubo_resolve_pp += 1;
                }
                self.reconcile_gp_ubo_use_mask(stage, index);
            }
            return (cache_gen, ubo_epoch);
        }
        let (prev_va, prev_sz, prev_epoch, _) = self.gp_uniform_buffers[stage].last_ubo_va[index];
        if prev_va == gpu_va
            && prev_sz == size
            && prev_epoch == ubo_epoch
            && gpu_va != 0
            && size != 0
        {
            let range = &self.gp_uniform_buffers[stage].buffers[index].range;
            if range.count() == 1 {
                let sub = range.get_sub_range(0);
                let pa = sub.address();
                if pa != PTE_UNMAPPED
                    && sub.size() == size
                    && self.gp_uniform_buffers[stage].cached[index]
                        .try_reuse_live_way0(pa, size, cache_gen, cur_frame)
                {
                    self.gp_uniform_buffers[stage].last_ubo_va[index] = key;
                    if is_lazy_flush {
                        if self.diag_ib_vb.enabled {
                            self.diag_ib_vb.ubo_resolve_pp += 1;
                        }
                        self.reconcile_gp_ubo_use_mask(stage, index);
                    }
                    return (cache_gen, ubo_epoch);
                }
            }
        }
        if gpu_va == 0 {
            self.gp_uniform_buffers[stage].last_ubo_va[index] = key;
            let old_use_mask = self.gp_uniform_buffers[stage].use_mask;
            if self.gp_uniform_buffers[stage].set_bounds_single_ubo(index, PTE_UNMAPPED, size) {
                self.gp_uniform_dirty_stages |= 1u8 << stage;
                self.gp_uniform_buffers_dirty = true;
                if !is_lazy_flush {
                    self.gp_uniform_generation += 1;
                    self.graphics_ubo_slot_gen[stage][index] =
                        self.graphics_ubo_slot_gen[stage][index].wrapping_add(1);
                }
                if self.gp_uniform_buffers[stage].use_mask != old_use_mask {
                    self.gp_uniform_enable_mask_gen += 1;
                }
            } else if is_lazy_flush {
                self.reconcile_gp_ubo_use_mask(stage, index);
            }
            return (cache_gen, ubo_epoch);
        }
        if size != 0 {
            if let Some(req_end) = gpu_va.checked_add(size) {
                if !hash_gen_ensured {
                    self.ensure_ubo_region_hash_gen(ubo_epoch);
                }
                let mut hit_src = 0u8;
                let mut resolved_cslot: Option<usize> = None;
                let mut has_valid_buf = false;
                let fast_pa = if self.gp_ubo_pools[stage][index].contains_va(gpu_va, req_end) {
                    let (pa, p_va, p_pa, p_cslot, p_gen, p_touch) = {
                        let pool = &self.gp_ubo_pools[stage][index];
                        (
                            pool.pa_base + (gpu_va - pool.va_base),
                            pool.va_base,
                            pool.pa_base,
                            usize::from(pool.cache_slot),
                            pool.cache_gen,
                            pool.last_touch_frame,
                        )
                    };
                    if p_gen == cache_gen {
                        has_valid_buf = true;
                        if p_touch != frame_tag {
                            if self.ubo_cache_slot_matches_va(
                                p_cslot, gpu_va, req_end, p_va, p_pa, ubo_epoch,
                            ) {
                                resolved_cslot = Some(p_cslot);
                                if self.ubo_contiguous_cache.hot_meta[p_cslot].buf_gen == cache_gen
                                {
                                    self.ubo_contiguous_cache
                                        .touch_entry(p_cslot, cache_gen, cur_frame);
                                    self.gp_ubo_pools[stage][index].last_touch_frame = frame_tag;
                                }
                            } else if self.last_cache_generation == cache_gen {
                                if let Some(buf) = self.phys_buf_cache.peek(pa, size) {
                                    buf.touch_used_frame(cur_frame);
                                    self.gp_ubo_pools[stage][index].last_touch_frame = frame_tag;
                                }
                            }
                        }
                    } else if self
                        .ubo_cache_slot_matches_va(p_cslot, gpu_va, req_end, p_va, p_pa, ubo_epoch)
                    {
                        resolved_cslot = Some(p_cslot);
                        if self.ubo_contiguous_cache.hot_meta[p_cslot].buf_gen == cache_gen {
                            has_valid_buf = true;
                            self.gp_ubo_pools[stage][index].cache_gen = cache_gen;
                            if p_touch != frame_tag {
                                self.ubo_contiguous_cache
                                    .touch_entry(p_cslot, cache_gen, cur_frame);
                                self.gp_ubo_pools[stage][index].last_touch_frame = frame_tag;
                            }
                        }
                    }
                    #[cfg(test)]
                    {
                        self.ubo_contiguous_cache.hits += 1;
                    }
                    Some(pa)
                } else {
                    let hset = ubo_region_hash_set(gpu_va);
                    if let Some((pa, e_va, e_pa, e_end, cslot, need_touch)) =
                        lookup_compact_hash_set(
                            &mut self.ubo_region_hash[hset],
                            gpu_va,
                            req_end,
                            frame_tag,
                        )
                    {
                        hit_src = 1;
                        if self.gp_uniform_buffers[stage].cached[index]
                            .covers_single_range(cache_gen, pa, size)
                        {
                            has_valid_buf = true;
                            if need_touch {
                                self.gp_uniform_buffers[stage].cached[index]
                                    .touch_used_frame(cur_frame);
                            }
                            let pool_gen = if self.gp_uniform_buffers[stage].cached[index].bufs[0]
                                .as_deref()
                                .is_some_and(|b| b.fully_contains(e_pa, e_end.saturating_sub(e_va)))
                            {
                                cache_gen
                            } else {
                                NO_CACHE_GEN
                            };
                            self.gp_ubo_pools[stage][index].set_meta_raw_with_slot(
                                e_va,
                                e_end,
                                e_pa,
                                pool_gen,
                                frame_tag,
                                u16::try_from(cslot).unwrap_or(UBO_HASH_NO_SLOT),
                            );
                        } else if self.ubo_cache_slot_matches_va(
                            cslot, gpu_va, req_end, e_va, e_pa, ubo_epoch,
                        ) {
                            has_valid_buf =
                                self.ubo_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen;
                            if need_touch && has_valid_buf {
                                self.ubo_contiguous_cache
                                    .touch_entry(cslot, cache_gen, cur_frame);
                            }
                            self.gp_ubo_pools[stage][index]
                                .set_meta_from_cache(&self.ubo_contiguous_cache, cslot);
                            resolved_cslot = Some(cslot);
                        } else {
                            let mut touched_frame = frame_tag;
                            let mut pool_gen = NO_CACHE_GEN;
                            if self.last_cache_generation == cache_gen {
                                if let Some(buf) = self.phys_buf_cache.peek(pa, size) {
                                    has_valid_buf = true;
                                    if need_touch {
                                        buf.touch_used_frame(cur_frame);
                                    }
                                    if buf.fully_contains(e_pa, e_end.saturating_sub(e_va)) {
                                        pool_gen = cache_gen;
                                    }
                                } else if need_touch {
                                    touched_frame = UBO_HASH_UNTOUCHED_FRAME;
                                }
                            } else if need_touch {
                                touched_frame = UBO_HASH_UNTOUCHED_FRAME;
                            }
                            self.gp_ubo_pools[stage][index].set_meta_raw(
                                e_va,
                                e_end,
                                e_pa,
                                pool_gen,
                                touched_frame,
                            );
                        }
                        #[cfg(test)]
                        {
                            self.ubo_contiguous_cache.hits += 1;
                        }
                        Some(pa)
                    } else if let Some(way) = self
                        .gp_ubo_shared_pools
                        .iter()
                        .position(|pool| pool.contains_va(gpu_va, req_end))
                    {
                        if way != 0 {
                            self.gp_ubo_shared_pools[..=way].rotate_right(1);
                        }
                        let (pa, p_va, p_end, p_pa, p_slot, p_gen, p_touch) = {
                            let pool = &self.gp_ubo_shared_pools[0];
                            (
                                pool.pa_base + (gpu_va - pool.va_base),
                                pool.va_base,
                                pool.va_end,
                                pool.pa_base,
                                pool.cache_slot,
                                pool.cache_gen,
                                pool.last_touch_frame,
                            )
                        };
                        let cslot = usize::from(p_slot);
                        if p_gen == cache_gen {
                            has_valid_buf = true;
                            if p_touch != frame_tag {
                                if self.ubo_cache_slot_matches_va(
                                    cslot, gpu_va, req_end, p_va, p_pa, ubo_epoch,
                                ) {
                                    resolved_cslot = Some(cslot);
                                    if self.ubo_contiguous_cache.hot_meta[cslot].buf_gen
                                        == cache_gen
                                    {
                                        self.ubo_contiguous_cache
                                            .touch_entry(cslot, cache_gen, cur_frame);
                                        self.gp_ubo_shared_pools[0].last_touch_frame = frame_tag;
                                    }
                                } else if self.last_cache_generation == cache_gen {
                                    if let Some(buf) = self.phys_buf_cache.peek(pa, size) {
                                        buf.touch_used_frame(cur_frame);
                                        self.gp_ubo_shared_pools[0].last_touch_frame = frame_tag;
                                    }
                                }
                            }
                        } else if self.ubo_cache_slot_matches_va(
                            cslot, gpu_va, req_end, p_va, p_pa, ubo_epoch,
                        ) {
                            resolved_cslot = Some(cslot);
                            if self.ubo_contiguous_cache.hot_meta[cslot].buf_gen == cache_gen {
                                has_valid_buf = true;
                                self.ubo_contiguous_cache
                                    .touch_entry(cslot, cache_gen, cur_frame);
                                self.gp_ubo_shared_pools[0]
                                    .set_meta_from_cache(&self.ubo_contiguous_cache, cslot);
                            }
                        }
                        insert_ubo_hash_entry(
                            &mut self.ubo_region_hash[hset],
                            p_va,
                            p_end,
                            p_pa,
                            frame_tag,
                            p_slot,
                        );
                        self.gp_ubo_pools[stage][index]
                            .set_meta_from_pool(&self.gp_ubo_shared_pools[0]);
                        hit_src = 2;
                        #[cfg(test)]
                        {
                            self.ubo_contiguous_cache.hits += 1;
                        }
                        Some(pa)
                    } else {
                        None
                    }
                };

                if let Some(pa) = fast_pa {
                    if is_lazy_flush && self.diag_ib_vb.enabled {
                        if hit_src == 1 {
                            self.diag_ib_vb.ubo_resolve_hash += 1;
                        } else {
                            self.diag_ib_vb.ubo_resolve_pool += 1;
                        }
                    }
                    let mut slot_covers = self.gp_uniform_buffers[stage].cached[index]
                        .covers_single_range(cache_gen, pa, size);
                    if !has_valid_buf {
                        if slot_covers {
                            self.gp_uniform_buffers[stage].cached[index]
                                .touch_used_frame(cur_frame);
                            has_valid_buf = true;
                        } else if self.gp_uniform_buffers[stage].cached[index]
                            .try_reuse_live_way0(pa, size, cache_gen, cur_frame)
                        {
                            slot_covers = true;
                            if let Some(ref buf) =
                                self.gp_uniform_buffers[stage].cached[index].bufs[0]
                            {
                                if hit_src == 2 {
                                    self.gp_ubo_shared_pools[0]
                                        .refresh_buf(buf, cache_gen, frame_tag);
                                    self.gp_ubo_pools[stage][index]
                                        .set_meta_from_pool(&self.gp_ubo_shared_pools[0]);
                                } else {
                                    self.gp_ubo_pools[stage][index]
                                        .refresh_buf(buf, cache_gen, frame_tag);
                                }
                            }
                            has_valid_buf = true;
                        } else if self.last_cache_generation == cache_gen
                            && self.phys_buf_cache.peek(pa, size).is_some()
                        {
                            has_valid_buf = true;
                        }
                    }
                    let mut post_cache_gen = cache_gen;
                    let mut refreshed_buf: Option<Arc<Buffer>> = None;
                    if !has_valid_buf {
                        let (rgen, rbuf) = self.refresh_va_hit_buffer(
                            buffer_cache,
                            pa,
                            size,
                            BufferStage::from_graphics_stage_index(stage),
                        );
                        post_cache_gen = rgen;
                        if let Some(ref buf) = rbuf {
                            let refreshed_cslot = resolved_cslot.filter(|&cslot| {
                                self.ubo_contiguous_cache.refresh_slot_buf(
                                    cslot,
                                    buf,
                                    post_cache_gen,
                                    cur_frame,
                                )
                            });
                            if hit_src == 2 {
                                if let Some(cslot) = refreshed_cslot {
                                    self.gp_ubo_shared_pools[0]
                                        .set_meta_from_cache(&self.ubo_contiguous_cache, cslot);
                                } else {
                                    self.gp_ubo_shared_pools[0].refresh_buf(
                                        buf,
                                        post_cache_gen,
                                        frame_tag,
                                    );
                                }
                                self.gp_ubo_pools[stage][index]
                                    .set_meta_from_pool(&self.gp_ubo_shared_pools[0]);
                            } else if let Some(cslot) = refreshed_cslot {
                                self.gp_ubo_pools[stage][index]
                                    .set_meta_from_cache(&self.ubo_contiguous_cache, cslot);
                            } else {
                                self.gp_ubo_pools[stage][index].refresh_buf(
                                    buf,
                                    post_cache_gen,
                                    frame_tag,
                                );
                            }
                        }
                        refreshed_buf = rbuf;
                    }
                    let ubo_stage = &mut self.gp_uniform_buffers[stage];
                    ubo_stage.last_ubo_va[index] = (gpu_va, size, ubo_epoch, post_cache_gen);
                    let old_use_mask = ubo_stage.use_mask;
                    if ubo_stage.set_bounds_single_ubo(index, pa, size) {
                        self.gp_uniform_dirty_stages |= 1u8 << stage;
                        self.gp_uniform_buffers_dirty = true;
                        if !is_lazy_flush {
                            self.gp_uniform_generation += 1;
                            self.graphics_ubo_slot_gen[stage][index] =
                                self.graphics_ubo_slot_gen[stage][index].wrapping_add(1);
                        }
                        if ubo_stage.use_mask != old_use_mask {
                            self.gp_uniform_enable_mask_gen += 1;
                        }
                    } else if is_lazy_flush
                        && (old_use_mask & (1u32 << index)) == 0
                        && pa != PTE_UNMAPPED
                    {
                        ubo_stage.use_mask = old_use_mask | (1u32 << index);
                        self.gp_uniform_enable_mask_gen += 1;
                    }
                    let pa_end = pa.saturating_add(size);
                    let need_seed = if slot_covers && post_cache_gen == cache_gen {
                        false
                    } else {
                        let cached_slot = &mut ubo_stage.cached[index];
                        let way0_hit = cached_slot.cache_gen == post_cache_gen && {
                            let (s0, e0) = cached_slot.buf_ranges[0];
                            s0 <= pa && pa_end <= e0
                        };
                        !way0_hit
                            && (cached_slot.cache_gen != post_cache_gen
                                || !cached_slot.promote_matching(pa, size))
                    };
                    if need_seed {
                        let non_phys_buf = refreshed_buf.as_ref().or_else(|| {
                            if let Some(cslot) = resolved_cslot {
                                self.ubo_contiguous_cache.buf_for_gen(cslot, post_cache_gen)
                            } else {
                                let pool = if hit_src == 2 {
                                    &self.gp_ubo_shared_pools[0]
                                } else {
                                    &self.gp_ubo_pools[stage][index]
                                };
                                let cslot = usize::from(pool.cache_slot);
                                if Self::region_cache_slot_matches(
                                    &self.ubo_contiguous_cache,
                                    cslot,
                                    gpu_va,
                                    req_end,
                                    pool.va_base,
                                    pool.pa_base,
                                    ubo_epoch,
                                    post_cache_gen,
                                ) {
                                    self.ubo_contiguous_cache.buf_for_gen(cslot, post_cache_gen)
                                } else {
                                    None
                                }
                            }
                        });
                        if let Some(buf) = non_phys_buf {
                            self.gp_uniform_buffers[stage].cached[index].seed_buf_after_miss(
                                buf,
                                pa,
                                size,
                                post_cache_gen,
                                BOUND_KIND_UBO,
                            );
                        } else if self.last_cache_generation == post_cache_gen {
                            if let Some(buf) = self.phys_buf_cache.find(pa, size) {
                                self.gp_uniform_buffers[stage].cached[index].seed_buf_after_miss(
                                    buf,
                                    pa,
                                    size,
                                    post_cache_gen,
                                    BOUND_KIND_UBO,
                                );
                            }
                        }
                    }
                    return (post_cache_gen, ubo_epoch);
                }
            }
        }
        self.resolve_gp_ubo_slot_miss(
            buffer_cache,
            memory_manager,
            stage,
            index,
            gpu_va,
            size,
            remap_gen,
            ubo_epoch,
            cache_gen,
            cur_frame,
            is_lazy_flush,
        )
    }

    /// Cold miss tail for [`Self::resolve_gp_ubo_slot_inner`], outlined so the
    /// hot UBO pool/hash path stays compact in I-cache.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn resolve_gp_ubo_slot_miss(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        stage: usize,
        index: usize,
        gpu_va: u64,
        size: u64,
        remap_gen: u64,
        ubo_epoch: u64,
        cache_gen: u64,
        cur_frame: u64,
        is_lazy_flush: bool,
    ) -> (u64, u64) {
        let (range, post_cache_gen, post_ubo_epoch, cached_hit) = self
            .translate_buffer_range_with_gens_and_slot(
                buffer_cache,
                memory_manager,
                gpu_va,
                size,
                BufferStage::from_graphics_stage_index(stage),
                remap_gen,
                ubo_epoch,
                cache_gen,
            );
        if is_lazy_flush && self.diag_ib_vb.enabled {
            if cached_hit.is_some() {
                self.diag_ib_vb.ubo_resolve_cache += 1;
            } else {
                self.diag_ib_vb.ubo_resolve_slow += 1;
            }
        }
        let ubo_stage = &mut self.gp_uniform_buffers[stage];
        ubo_stage.last_ubo_va[index] = (gpu_va, size, post_ubo_epoch, post_cache_gen);

        let old_use_mask = ubo_stage.use_mask;
        if let Some((pa, slot_idx, _was_new_or_ext)) = cached_hit {
            if ubo_stage.set_bounds_single_ubo(index, pa, size) {
                self.gp_uniform_dirty_stages |= 1u8 << stage;
                self.gp_uniform_buffers_dirty = true;
                if !is_lazy_flush {
                    self.gp_uniform_generation += 1;
                    self.graphics_ubo_slot_gen[stage][index] =
                        self.graphics_ubo_slot_gen[stage][index].wrapping_add(1);
                }
                if ubo_stage.use_mask != old_use_mask {
                    self.gp_uniform_enable_mask_gen += 1;
                }
            } else if is_lazy_flush && (old_use_mask & (1u32 << index)) == 0 && pa != PTE_UNMAPPED {
                ubo_stage.use_mask = old_use_mask | (1u32 << index);
                self.gp_uniform_enable_mask_gen += 1;
            }
            self.ensure_ubo_region_hash_gen(post_ubo_epoch);
            self.gp_ubo_pools[stage][index]
                .set_meta_from_cache(&self.ubo_contiguous_cache, slot_idx);
            self.record_gp_ubo_shared_pool(slot_idx);
            let frame_tag = (cur_frame & 0x7FFF_FFFF) as u32;
            let meta = self.ubo_contiguous_cache.hot_meta[slot_idx];
            let slot_u16 = u16::try_from(slot_idx).unwrap_or(UBO_HASH_NO_SLOT);
            fill_ubo_hash_window(
                &mut self.ubo_region_hash,
                meta.va_base,
                meta.va_end,
                meta.pa_base,
                gpu_va,
                frame_tag,
                slot_u16,
            );
            if !self.gp_uniform_buffers[stage].cached[index].covers_single_range(
                post_cache_gen,
                pa,
                size,
            ) {
                if let Some(buf) = self
                    .ubo_contiguous_cache
                    .buf_for_gen(slot_idx, post_cache_gen)
                {
                    self.gp_uniform_buffers[stage].cached[index].seed_buf(
                        buf,
                        pa,
                        size,
                        post_cache_gen,
                        BOUND_KIND_UBO,
                    );
                } else if self.last_cache_generation == post_cache_gen {
                    if let Some(buf) = self.phys_buf_cache.find(pa, size) {
                        self.gp_uniform_buffers[stage].cached[index].seed_buf(
                            buf,
                            pa,
                            size,
                            post_cache_gen,
                            BOUND_KIND_UBO,
                        );
                    }
                }
            }
        } else if ubo_stage.set_bounds(index, range, BufferUsageFlags::empty()) {
            self.gp_uniform_dirty_stages |= 1u8 << stage;
            self.gp_uniform_buffers_dirty = true;
            if !is_lazy_flush {
                self.gp_uniform_generation += 1;
                self.graphics_ubo_slot_gen[stage][index] =
                    self.graphics_ubo_slot_gen[stage][index].wrapping_add(1);
            }
            if ubo_stage.use_mask != old_use_mask {
                self.gp_uniform_enable_mask_gen += 1;
            }
        } else if is_lazy_flush {
            self.reconcile_gp_ubo_use_mask(stage, index);
        }
        (post_cache_gen, post_ubo_epoch)
    }

    /// Resolves a single pending lazy graphics uniform buffer `(stage, index)`,
    /// if unresolved.
    #[inline]
    pub fn resolve_pending_gp_ubo_slot(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        stage: usize,
        index: usize,
    ) {
        if stage >= constants::SHADER_STAGES || index >= constants::TOTAL_GP_UNIFORM_BUFFERS {
            return;
        }
        let bit = 1u32 << index;
        if (self.gp_ubo_pending_mask[stage] & bit) == 0 {
            return;
        }
        self.gp_ubo_pending_mask[stage] &= !bit;
        if self.gp_ubo_pending_mask[stage] == 0 {
            self.gp_ubo_pending_stages &= !(1u8 << stage);
        }
        let (gpu_va, size) = self.gp_ubo_pending_va[stage][index];
        let remap_gen = memory_manager.remap_generation();
        let ubo_epoch = self.resolve_ubo_epoch(memory_manager, remap_gen);
        let cache_gen = buffer_cache.removal_generation();
        let cur_frame = buffer_cache.frame_number();
        let frame_tag = (cur_frame & 0x7FFF_FFFF) as u32;
        if self.diag_ib_vb.enabled {
            self.diag_ib_vb.ubo_resolve += 1;
        }
        let _ = self.resolve_gp_ubo_slot_inner(
            buffer_cache,
            memory_manager,
            stage,
            index,
            gpu_va,
            size,
            remap_gen,
            ubo_epoch,
            cache_gen,
            cur_frame,
            frame_tag,
            false,
            true,
        );
    }

    /// Resolves only the pending lazy graphics uniform buffer slots selected by
    /// `slot_masks[stage]` across all graphics stages.
    #[inline]
    pub fn resolve_pending_gp_ubo_masks(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        slot_masks: &[u32; constants::SHADER_STAGES],
    ) {
        let mut stages = self.gp_ubo_pending_stages;
        if stages == 0 {
            return;
        }
        let mut todo_stages = 0u8;
        while stages != 0 {
            let stage = stages.trailing_zeros() as usize;
            stages &= stages - 1;
            if (self.gp_ubo_pending_mask[stage] & slot_masks[stage]) != 0 {
                todo_stages |= 1u8 << stage;
            }
        }
        if todo_stages == 0 {
            return;
        }
        let remap_gen = memory_manager.remap_generation();
        let mut ubo_epoch = self.resolve_ubo_epoch(memory_manager, remap_gen);
        self.ensure_ubo_region_hash_gen(ubo_epoch);
        let mut cache_gen = buffer_cache.removal_generation();
        let cur_frame = buffer_cache.frame_number();
        let frame_tag = (cur_frame & 0x7FFF_FFFF) as u32;
        while todo_stages != 0 {
            let stage = todo_stages.trailing_zeros() as usize;
            todo_stages &= todo_stages - 1;
            let mut todo = self.gp_ubo_pending_mask[stage] & slot_masks[stage];
            self.gp_ubo_pending_mask[stage] &= !todo;
            if self.gp_ubo_pending_mask[stage] == 0 {
                self.gp_ubo_pending_stages &= !(1u8 << stage);
            }
            while todo != 0 {
                let index = todo.trailing_zeros() as usize;
                todo &= todo - 1;
                if index >= constants::TOTAL_GP_UNIFORM_BUFFERS {
                    break;
                }
                let (gpu_va, size) = self.gp_ubo_pending_va[stage][index];
                if self.diag_ib_vb.enabled {
                    self.diag_ib_vb.ubo_resolve += 1;
                }
                let (post_cache_gen, post_ubo_epoch) = self.resolve_gp_ubo_slot_inner(
                    buffer_cache,
                    memory_manager,
                    stage,
                    index,
                    gpu_va,
                    size,
                    remap_gen,
                    ubo_epoch,
                    cache_gen,
                    cur_frame,
                    frame_tag,
                    true,
                    true,
                );
                cache_gen = post_cache_gen;
                if post_ubo_epoch != ubo_epoch {
                    ubo_epoch = post_ubo_epoch;
                    self.ensure_ubo_region_hash_gen(ubo_epoch);
                }
            }
        }
    }

    /// Resolves only the pending lazy graphics uniform buffer slots actively
    /// referenced by the currently installed graphics shader program.
    #[inline]
    pub fn resolve_active_pending_gp_ubos(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
    ) {
        let mut stages = self.gp_uniform_nonempty_stages & self.gp_ubo_pending_stages;
        if stages == 0 {
            return;
        }
        let mut sampled: Option<(u64, u64, u64, u64, u32)> = None;
        while stages != 0 {
            let stage = stages.trailing_zeros() as usize;
            stages &= stages - 1;
            let mut todo =
                self.gp_ubo_pending_mask[stage] & self.gp_uniform_buffers[stage].active_slot_mask;
            if todo == 0 {
                continue;
            }
            self.gp_ubo_pending_mask[stage] &= !todo;
            if self.gp_ubo_pending_mask[stage] == 0 {
                self.gp_ubo_pending_stages &= !(1u8 << stage);
            }
            let (remap_gen, mut ubo_epoch, mut cache_gen, cur_frame, frame_tag) =
                if let Some(meta) = sampled {
                    meta
                } else {
                    let remap_gen = memory_manager.remap_generation();
                    let ubo_epoch = self.resolve_ubo_epoch(memory_manager, remap_gen);
                    self.ensure_ubo_region_hash_gen(ubo_epoch);
                    let cache_gen = buffer_cache.removal_generation();
                    let cur_frame = buffer_cache.frame_number();
                    let frame_tag = (cur_frame & 0x7FFF_FFFF) as u32;
                    (remap_gen, ubo_epoch, cache_gen, cur_frame, frame_tag)
                };
            while todo != 0 {
                let index = todo.trailing_zeros() as usize;
                todo &= todo - 1;
                if index >= constants::TOTAL_GP_UNIFORM_BUFFERS {
                    break;
                }
                let (gpu_va, size) = self.gp_ubo_pending_va[stage][index];
                if self.diag_ib_vb.enabled {
                    self.diag_ib_vb.ubo_resolve += 1;
                }
                let (post_cache_gen, post_ubo_epoch) = self.resolve_gp_ubo_slot_inner(
                    buffer_cache,
                    memory_manager,
                    stage,
                    index,
                    gpu_va,
                    size,
                    remap_gen,
                    ubo_epoch,
                    cache_gen,
                    cur_frame,
                    frame_tag,
                    true,
                    true,
                );
                cache_gen = post_cache_gen;
                if post_ubo_epoch != ubo_epoch {
                    ubo_epoch = post_ubo_epoch;
                    self.ensure_ubo_region_hash_gen(ubo_epoch);
                }
            }
            sampled = Some((remap_gen, ubo_epoch, cache_gen, cur_frame, frame_tag));
        }
    }

    /// Resolves all pending lazy graphics uniform buffer slots across every
    /// graphics stage (used ahead of shader compilation and trace dumps).
    #[inline]
    pub fn resolve_all_pending_gp_ubos(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
    ) {
        self.resolve_pending_gp_ubo_masks(
            buffer_cache,
            memory_manager,
            &[u32::MAX; constants::SHADER_STAGES],
        );
    }

    /// Set a graphics uniform buffer.
    #[inline]
    pub fn set_graphics_uniform_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        stage: usize,
        index: usize,
        gpu_va: u64,
        size: u64,
    ) {
        if self.lazy_gp_ubos {
            let bit = 1u32 << index;
            if self.gp_ubo_pending_va[stage][index] == (gpu_va, size) {
                if (self.gp_ubo_pending_mask[stage] & bit) != 0 {
                    if self.diag_ib_vb.enabled {
                        self.diag_ib_vb.ubo_lazy_skip += 1;
                    }
                    return;
                }
                if self.gp_uniform_buffers[stage].last_ubo_va[index].2 != u64::MAX {
                    let cur_remap = memory_manager.remap_generation();
                    let ubo_epoch = if let Some(ep) = self.ubo_l0.peek_verified_epoch(cur_remap) {
                        ep
                    } else {
                        self.resolve_ubo_epoch(memory_manager, cur_remap)
                    };
                    // Re-read after `resolve_ubo_epoch`, which may surgically
                    // invalidate `last_ubo_va[index]` on an overlapping L0 remap.
                    let (_, _, last_remap, last_cache) =
                        self.gp_uniform_buffers[stage].last_ubo_va[index];
                    if last_remap == ubo_epoch {
                        let cur_cache = buffer_cache.removal_generation();
                        if last_cache == cur_cache {
                            if self.diag_ib_vb.enabled {
                                self.diag_ib_vb.ubo_lazy_skip += 1;
                            }
                            return;
                        }
                        if gpu_va != 0 && size != 0 {
                            let range = &self.gp_uniform_buffers[stage].buffers[index].range;
                            if range.count() == 1 {
                                let sub = range.get_sub_range(0);
                                let pa = sub.address();
                                if pa != PTE_UNMAPPED
                                    && sub.size() == size
                                    && self.gp_uniform_buffers[stage].cached[index]
                                        .try_reuse_live_way0(
                                            pa,
                                            size,
                                            cur_cache,
                                            buffer_cache.frame_number(),
                                        )
                                {
                                    self.gp_uniform_buffers[stage].last_ubo_va[index] =
                                        (gpu_va, size, ubo_epoch, cur_cache);
                                    if self.diag_ib_vb.enabled {
                                        self.diag_ib_vb.ubo_lazy_skip += 1;
                                    }
                                    return;
                                }
                            }
                        }
                    }
                }
            }
            self.gp_ubo_pending_va[stage][index] = (gpu_va, size);
            self.gp_ubo_pending_mask[stage] |= bit;
            self.gp_ubo_pending_stages |= 1u8 << stage;
            let old_use_mask = self.gp_uniform_buffers[stage].use_mask;
            let new_use_mask = if gpu_va != 0 {
                old_use_mask | bit
            } else {
                old_use_mask & !bit
            };
            self.gp_uniform_buffers[stage].use_mask = new_use_mask;
            self.gp_uniform_buffers[stage].dirty_slots |= bit;
            self.gp_uniform_buffers[stage].all_active_synced_seq = i32::MIN;
            self.gp_uniform_dirty_stages |= 1u8 << stage;
            self.gp_uniform_buffers_dirty = true;
            self.gp_uniform_generation += 1;
            self.graphics_ubo_slot_gen[stage][index] =
                self.graphics_ubo_slot_gen[stage][index].wrapping_add(1);
            if new_use_mask != old_use_mask {
                self.gp_uniform_enable_mask_gen += 1;
            }
            if self.diag_ib_vb.enabled {
                self.diag_ib_vb.ubo_lazy_defer += 1;
            }
            return;
        }

        self.gp_ubo_pending_va[stage][index] = (gpu_va, size);
        let remap_gen = memory_manager.remap_generation();
        let ubo_epoch = self.resolve_ubo_epoch(memory_manager, remap_gen);
        let cache_gen = buffer_cache.removal_generation();
        let cur_frame = buffer_cache.frame_number();
        let frame_tag = (cur_frame & 0x7FFF_FFFF) as u32;
        let _ = self.resolve_gp_ubo_slot_inner(
            buffer_cache,
            memory_manager,
            stage,
            index,
            gpu_va,
            size,
            remap_gen,
            ubo_epoch,
            cache_gen,
            cur_frame,
            frame_tag,
            false,
            false,
        );
    }

    // -----------------------------------------------------------------------
    // Instance draw + rebind helpers
    // -----------------------------------------------------------------------

    /// Set instanced draw vertex count (for transform feedback emulation).
    pub fn set_instanced_draw_vertex_count<R: Renderer>(
        &self,
        context: &crate::gpu_context::GpuContext<R>,
        vertex_count: i32,
    ) {
        let caps = context.capabilities();
        if !caps.supports_transform_feedback && self.has_transform_feedback_outputs {
            let mut support = context.support_buffer_updater().lock();
            support.set_tfe_vertex_count(vertex_count);
            support.commit(context.renderer());
        }
    }

    /// Force transform feedback and storage buffers dirty.
    pub fn force_transform_feedback_and_storage_buffers_dirty(&mut self) {
        self.transform_feedback_buffers_dirty = true;
        self.gp_storage_buffers_dirty = true;
        self.gp_storage_dirty_stages = (1u8 << constants::SHADER_STAGES) - 1;
        for stage in &mut self.gp_storage_buffers {
            stage.dirty_slots = u32::MAX;
        }
    }

    // -----------------------------------------------------------------------
    // Binding configuration
    // -----------------------------------------------------------------------

    /// Set compute buffer binding descriptors.
    pub fn set_compute_buffer_bindings(&mut self, bindings: &CachedShaderBindings) {
        self.last_compute_program = None;
        self.last_compute_sizes = None;
        self.last_cp_buf_layout_hash = (0, 0);
        self.set_compute_buffer_bindings_inner(bindings, None);
    }

    /// Set compute buffer binding descriptors of `program`, skipping the
    /// per-binding comparison when `program` (or its buffer layout) matches the
    /// last compute program installed on this channel.
    pub fn set_compute_program_buffer_bindings(&mut self, program: &Arc<CachedShaderProgram>) {
        self.set_compute_program_buffer_bindings_with_sizes(program, None);
    }

    /// Set compute buffer binding descriptors of `program` with optional
    /// per-binding static uniform-buffer synchronization byte limits from
    /// SPIR-V analysis, skipping `BuffersPerStage::set_bindings` in O(1) when
    /// the layout hash matches the currently installed compute bindings.
    pub fn set_compute_program_buffer_bindings_with_sizes(
        &mut self,
        program: &Arc<CachedShaderProgram>,
        ubo_used_sizes: Option<&[u32]>,
    ) {
        let sizes = ubo_used_sizes.map_or((0, 0), |s| (s.as_ptr() as usize, s.len()));
        let host_sizes = program
            .host_program
            .ubo_used_sizes()
            .map_or((0, 0), |s| (s.as_ptr() as usize, s.len()));
        let sizes_stable = sizes == (0, 0) || sizes == host_sizes;
        let prog_ptr = Arc::as_ptr(program);
        if sizes_stable && self.last_compute_sizes == Some(sizes) {
            if let Some(ref prev) = self.last_compute_program {
                if prev.strong_count() > 0 && std::ptr::eq(prev.as_ptr(), prog_ptr) {
                    return;
                }
            }
        }
        const { assert!(RECENT_COMPUTE_PROGRAMS == 64) };
        let layout_hash = if sizes_stable {
            let slot = (((prog_ptr as usize as u64) >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58)
                as usize;
            let cached_hash = self.recent_compute_programs[slot]
                .as_ref()
                .filter(|r| {
                    r.program.strong_count() > 0
                        && std::ptr::eq(r.program.as_ptr(), prog_ptr)
                        && r.sizes_key == sizes
                })
                .map(|r| r.layout_hash);
            if let Some(h) = cached_hash {
                h
            } else {
                let h = compute_cp_buf_layout_hash(&program.bindings, ubo_used_sizes);
                self.recent_compute_programs[slot] = Some(RecentComputeProgram {
                    program: Arc::downgrade(program),
                    sizes_key: sizes,
                    layout_hash: h,
                });
                h
            }
        } else {
            compute_cp_buf_layout_hash(&program.bindings, ubo_used_sizes)
        };
        if layout_hash != (0, 0) && self.last_cp_buf_layout_hash == layout_hash {
            self.last_compute_program = Some(Arc::downgrade(program));
            self.last_compute_sizes = sizes_stable.then_some(sizes);
            return;
        }
        self.set_compute_buffer_bindings_inner(&program.bindings, ubo_used_sizes);
        self.last_compute_program = Some(Arc::downgrade(program));
        self.last_compute_sizes = sizes_stable.then_some(sizes);
        self.last_cp_buf_layout_hash = layout_hash;
    }

    #[inline]
    fn set_compute_buffer_bindings_inner(
        &mut self,
        bindings: &CachedShaderBindings,
        ubo_used_sizes: Option<&[u32]>,
    ) {
        self.cp_storage_buffers
            .set_bindings(&bindings.storage_buffer_bindings[0]);
        self.cp_uniform_buffers
            .set_bindings_with_sizes(&bindings.constant_buffer_bindings[0], ubo_used_sizes);
    }

    /// Set graphics buffer binding descriptors.
    pub fn set_graphics_buffer_bindings(&mut self, bindings: &CachedShaderBindings) {
        self.set_graphics_buffer_bindings_with_sizes(bindings, None);
    }

    /// Set the graphics buffer binding descriptors of `program` using its
    /// precomputed per-stage hashes and pre-resolved `(BufferDescriptor, u64)`
    /// uniform slices, avoiding `host_program.ubo_used_sizes()` vtable calls
    /// and skipping unchanged stages in one `u64` compare.
    #[inline]
    pub fn set_graphics_program_buffer_bindings_precomputed(
        &mut self,
        program: &Arc<CachedShaderProgram>,
    ) {
        let pre = &program.gp_buf_bindings;
        if pre.layout_hash == (0, 0) {
            let sizes = if program.switch_summary.is_compute_emulated_graphics {
                None
            } else {
                program.host_program.ubo_used_sizes()
            };
            self.set_graphics_program_buffer_bindings(program, sizes);
            return;
        }
        if self.last_gp_buf_layout_hash == pre.layout_hash {
            return;
        }
        self.set_graphics_stage_bindings_precomputed(program);
        self.last_graphics_program = None;
        self.set_graphics_sizes = None;
        self.last_gp_buf_layout_hash = pre.layout_hash;
    }

    /// Set the graphics buffer binding descriptors of `program`, like
    /// [`Self::set_graphics_buffer_bindings_with_sizes`] does.
    ///
    /// They are not compared one by one if they are the last ones that were set. The ones
    /// of any other program have to be, even if it was used recently, because those set
    /// in between replaced them. Just the stages without any do not have to be looked at.
    pub fn set_graphics_program_buffer_bindings(
        &mut self,
        program: &Arc<CachedShaderProgram>,
        ubo_used_sizes: Option<&[u32]>,
    ) {
        let sizes = ubo_used_sizes.map_or((0, 0), |sizes| (sizes.as_ptr() as usize, sizes.len()));
        let prog_ptr = Arc::as_ptr(program);
        if self.set_graphics_sizes == Some(sizes) {
            if let Some(ref prev) = self.last_graphics_program {
                if prev.strong_count() > 0 && std::ptr::eq(prev.as_ptr(), prog_ptr) {
                    return;
                }
            }
        }
        let pre = &program.gp_buf_bindings;
        if pre.layout_hash != (0, 0) {
            let matches_precomputed = if pre.uses_no_sizes {
                sizes == (0, 0)
            } else {
                let host_sizes = program
                    .host_program
                    .ubo_used_sizes()
                    .map_or((0, 0), |s| (s.as_ptr() as usize, s.len()));
                sizes == host_sizes
            };
            if matches_precomputed {
                if self.last_gp_buf_layout_hash == pre.layout_hash {
                    self.last_graphics_program = Some(Arc::downgrade(program));
                    self.set_graphics_sizes = Some(sizes);
                    return;
                }
                self.set_graphics_stage_bindings_precomputed(program);
                self.last_graphics_program = Some(Arc::downgrade(program));
                self.set_graphics_sizes = Some(sizes);
                self.last_gp_buf_layout_hash = pre.layout_hash;
                return;
            }
        }
        let nonempty = NonemptyStages::of(&program.bindings);
        self.set_graphics_stage_bindings(&program.bindings, ubo_used_sizes, nonempty);
        self.last_graphics_program = Some(Arc::downgrade(program));
        self.set_graphics_sizes = Some(sizes);
        self.last_gp_buf_layout_hash = (0, 0);
    }

    /// Installs graphics buffer binding descriptors using `program.gp_buf_bindings`,
    /// skipping unchanged stages in a single `u64` compare.
    #[inline]
    fn set_graphics_stage_bindings_precomputed(&mut self, program: &CachedShaderProgram) {
        let pre = &program.gp_buf_bindings;
        let mut s_mask = 0u8;
        let mut visit = pre.nonempty.storage | self.gp_storage_nonempty_stages;
        while visit != 0 {
            let i = visit.trailing_zeros() as usize;
            visit &= visit - 1;
            if self.gp_storage_buffers[i].set_storage_bindings_precomputed(
                &program.bindings.storage_buffer_bindings[i],
                pre.storage_active_slot_mask[i],
                pre.storage_stage_hashes[i],
            ) {
                s_mask |= 1u8 << i;
            }
        }
        let mut u_mask = 0u8;
        let mut visit = pre.nonempty.uniform | self.gp_uniform_nonempty_stages;
        while visit != 0 {
            let i = visit.trailing_zeros() as usize;
            visit &= visit - 1;
            if self.gp_uniform_buffers[i].set_uniform_bindings_precomputed(
                &pre.resolved_uniforms[i],
                pre.uniform_active_slot_mask[i],
                pre.uniform_stage_hashes[i],
            ) {
                u_mask |= 1u8 << i;
            }
        }
        self.gp_storage_nonempty_stages = pre.nonempty.storage;
        self.gp_uniform_nonempty_stages = pre.nonempty.uniform;

        if s_mask != 0 {
            self.gp_storage_dirty_stages |= s_mask;
            self.gp_storage_buffers_dirty = true;
        }
        if u_mask != 0 {
            self.gp_uniform_dirty_stages |= u_mask;
            self.gp_uniform_buffers_dirty = true;
        }
    }

    /// Set graphics buffer binding descriptors with optional per-binding static
    /// uniform-buffer synchronization byte limits from SPIR-V analysis.
    pub fn set_graphics_buffer_bindings_with_sizes(
        &mut self,
        bindings: &CachedShaderBindings,
        ubo_used_sizes: Option<&[u32]>,
    ) {
        self.last_graphics_program = None;
        self.set_graphics_sizes = None;
        self.last_gp_buf_layout_hash = (0, 0);
        self.set_graphics_stage_bindings(bindings, ubo_used_sizes, NonemptyStages::of(bindings));
    }

    /// Sets the descriptors of all stages that have any, which are the `nonempty` ones, or
    /// that had some before.
    fn set_graphics_stage_bindings(
        &mut self,
        bindings: &CachedShaderBindings,
        ubo_used_sizes: Option<&[u32]>,
        nonempty: NonemptyStages,
    ) {
        let mut s_mask = 0u8;
        let mut visit = nonempty.storage | self.gp_storage_nonempty_stages;
        while visit != 0 {
            let i = visit.trailing_zeros() as usize;
            visit &= visit - 1;
            if self.gp_storage_buffers[i].set_bindings(&bindings.storage_buffer_bindings[i]) {
                s_mask |= 1u8 << i;
            }
        }
        let mut u_mask = 0u8;
        let mut visit = nonempty.uniform | self.gp_uniform_nonempty_stages;
        while visit != 0 {
            let i = visit.trailing_zeros() as usize;
            visit &= visit - 1;
            let descs = &bindings.constant_buffer_bindings[i];
            if self.gp_uniform_buffers[i].set_bindings_with_sizes(descs, ubo_used_sizes) {
                u_mask |= 1u8 << i;
            }
        }
        self.gp_storage_nonempty_stages = nonempty.storage;
        self.gp_uniform_nonempty_stages = nonempty.uniform;

        if s_mask != 0 {
            self.gp_storage_dirty_stages |= s_mask;
            self.gp_storage_buffers_dirty = true;
        }
        if u_mask != 0 {
            self.gp_uniform_dirty_stages |= u_mask;
            self.gp_uniform_buffers_dirty = true;
        }
    }

    // -----------------------------------------------------------------------
    // Uniform buffer queries
    // -----------------------------------------------------------------------

    /// Get compute uniform buffer use mask.
    #[inline]
    #[must_use]
    pub const fn get_compute_uniform_buffer_use_mask(&self) -> u32 {
        self.cp_uniform_buffers.use_mask
    }

    /// Get graphics uniform buffer use mask for a stage.
    #[inline]
    #[must_use]
    pub fn get_graphics_uniform_buffer_use_mask(&self, stage: usize) -> u32 {
        self.gp_uniform_buffers[stage].use_mask
    }

    /// Get compute uniform buffer address at index.
    #[must_use]
    pub fn get_compute_uniform_buffer_address(&self, index: usize) -> u64 {
        self.cp_uniform_buffers.buffers[index]
            .range
            .get_sub_range(0)
            .address()
    }

    /// Get compute uniform buffer size at index.
    #[must_use]
    pub fn get_compute_uniform_buffer_size(&self, index: usize) -> i32 {
        self.cp_uniform_buffers.buffers[index]
            .range
            .get_sub_range(0)
            .size() as i32
    }

    /// Get graphics uniform buffer address.
    #[must_use]
    pub fn get_graphics_uniform_buffer_address(&self, stage: usize, index: usize) -> u64 {
        self.gp_uniform_buffers[stage].buffers[index]
            .range
            .get_sub_range(0)
            .address()
    }

    /// Get graphics storage buffer address.
    #[cfg(test)]
    pub fn get_graphics_storage_buffer_address(&self, stage: usize, index: usize) -> u64 {
        self.gp_storage_buffers[stage].buffers[index]
            .range
            .get_sub_range(0)
            .address()
    }

    /// Generation of the graphics uniform buffer bindings. As long as it stays
    /// the same, so does what [`Self::get_graphics_uniform_buffer_address`] returns.
    #[must_use]
    pub const fn graphics_uniform_buffer_generation(&self) -> u64 {
        self.gp_uniform_generation
    }

    /// Per-slot generation of graphics uniform buffer `(stage, slot)`, bumped
    /// only when that slot's bound range changes (or on channel rebind).
    #[inline]
    #[must_use]
    pub const fn graphics_uniform_slot_generation(&self, stage: usize, slot: usize) -> u64 {
        if stage < constants::SHADER_STAGES && slot < constants::TOTAL_GP_UNIFORM_BUFFERS {
            self.graphics_ubo_slot_gen[stage][slot]
        } else {
            self.gp_uniform_generation
        }
    }

    /// Generation bumped only when a graphics uniform buffer slot transitions
    /// between unmapped/empty and mapped/non-empty (changing any stage's
    /// `use_mask`).
    #[inline]
    #[must_use]
    pub const fn graphics_ubo_enable_mask_gen(&self) -> u64 {
        self.gp_uniform_enable_mask_gen
    }

    /// Signature mixing only the per-slot generations of graphics uniform
    /// buffer slots whose bit is set in `slot_masks[stage]` (plus
    /// `channel_rebind_gen`, so compute-only `rebind_compute()` dispatches and
    /// host-only `check_cache_generation()` rebinds do not invalidate graphics
    /// settled Tier-1 caches).
    #[inline]
    #[must_use]
    pub fn graphics_ubo_slots_signature(
        &self,
        slot_masks: &[u32; constants::SHADER_STAGES],
    ) -> u64 {
        let mut h =
            0x517C_C1B7_2722_0A95u64 ^ self.channel_rebind_gen.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for (stage, &stage_mask) in slot_masks.iter().enumerate() {
            let mut mask = stage_mask;
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if slot < constants::TOTAL_GP_UNIFORM_BUFFERS {
                    let g = self.graphics_ubo_slot_gen[stage][slot];
                    let tag = ((stage as u64) << 8) | (slot as u64);
                    h = (h ^ g.wrapping_add(tag.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
                        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    h ^= h >> 27;
                }
            }
        }
        h
    }

    /// Generation of the compute uniform buffer bindings. As long as it stays the same,
    /// so do the bounds that [`Self::get_uniform_buffer_bounds`] returns for them.
    #[must_use]
    pub const fn compute_uniform_buffer_generation(&self) -> u64 {
        self.cp_uniform_generation
    }

    /// Per-slot generation of compute uniform buffer `slot`, bumped only when
    /// that slot's bound range changes (or on channel rebind).
    #[inline]
    #[must_use]
    pub const fn compute_uniform_slot_generation(&self, slot: usize) -> u64 {
        if slot < constants::TOTAL_CP_UNIFORM_BUFFERS {
            self.cp_uniform_slot_gen[slot]
        } else {
            self.cp_uniform_generation
        }
    }

    /// Signature mixing only the per-slot generations of compute uniform buffer
    /// slots whose bit is set in `slot_mask`.
    #[inline]
    #[must_use]
    pub const fn compute_ubo_slots_signature(&self, slot_mask: u32) -> u64 {
        let mut h = 0x517C_C1B7_2722_0A95u64;
        let mut mask = slot_mask;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if slot < constants::TOTAL_CP_UNIFORM_BUFFERS {
                let g = self.cp_uniform_slot_gen[slot];
                h = (h ^ g.wrapping_add((slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h ^= h >> 27;
            }
        }
        h
    }

    /// Get graphics uniform buffer size.
    #[must_use]
    pub fn get_graphics_uniform_buffer_size(&self, stage: usize, index: usize) -> i32 {
        self.gp_uniform_buffers[stage].buffers[index]
            .range
            .get_sub_range(0)
            .size() as i32
    }

    /// Get uniform buffer bounds.
    #[must_use]
    pub fn get_uniform_buffer_bounds(
        &self,
        is_compute: bool,
        stage: usize,
        index: usize,
    ) -> &BufferBounds {
        if is_compute {
            &self.cp_uniform_buffers.buffers[index]
        } else {
            &self.gp_uniform_buffers[stage].buffers[index]
        }
    }

    // -----------------------------------------------------------------------
    // Cached state shared by the graphics and compute commits
    // -----------------------------------------------------------------------

    /// Materializes any deferred direct multi-range IB slice into
    /// `self.index_buffer.range` before clearing `self.ib_direct_multi`,
    /// ensuring fallback resolution after a `cache_gen` change binds the exact
    /// sub-mesh slice.
    #[inline]
    fn materialize_ib_direct_multi(&mut self) {
        if let Some((entry, rel_off, direct_take)) = self.ib_direct_multi.take() {
            self.index_buffer.range =
                slice_multi_range_trimmed(&entry.range, entry.mapped_size, rel_off, direct_take);
        }
    }

    /// Drop cached [`Arc<Buffer>`] and host-binding references resolved against
    /// an older `BufferCache::removal_generation` and force a host rebind, while
    /// preserving verified GPU-VA -> CPU-PA region mappings (which depend solely
    /// on per-L0 `remap_gen`).
    fn check_cache_generation(&mut self, cache_gen: u64) {
        if self.last_cache_generation == cache_gen {
            return;
        }
        self.last_cache_generation = cache_gen;
        self.last_cp_cache_gen = u64::MAX;
        self.phys_buf_cache.clear();
        self.multi_buf_cache.fill(None);
        self.recent_multi_bufs.fill_with(|| None);
        self.write_multi_buf_cache.clear();
        self.multi_va_cache.fill_with(|| None);
        let multi_live = usize::from(self.ib_multi_pool_count);
        if multi_live != 0 {
            for slot in &mut self.ib_multi_pools[..multi_live] {
                if let Some(entry) = slot.as_ref() {
                    if entry.cache_gen != cache_gen {
                        *slot = Some(Arc::new(entry.without_host_buf()));
                    }
                }
            }
            for slot in &mut *self.ib_multi_hash {
                if slot
                    .as_ref()
                    .is_some_and(|entry| entry.cache_gen != cache_gen)
                {
                    *slot = None;
                }
            }
        }
        self.materialize_ib_direct_multi();
        self.index_buffer_multi_covering = (0, 0, u64::MAX, u64::MAX);
        // Preserve verified VA->PA region tables across `removal_generation`,
        // dropping only stale `Arc<Buffer>` references.
        self.ubo_contiguous_cache.drop_buffers_except(cache_gen);
        self.ib_contiguous_cache.drop_buffers_except(cache_gen);
        self.vb_contiguous_cache.drop_buffers_except(cache_gen);
        self.cp_sb_contiguous_cache.drop_buffers_except(cache_gen);
        self.cp_sb_last_hit_cache_slot = UBO_HASH_NO_SLOT;
        self.cp_sb_multi_va_cache.fill_with(|| None);
        for pool in &mut self.index_buffer_pools {
            pool.drop_buf_except(cache_gen);
        }
        for pool in &mut self.vertex_buffers_pool {
            pool.drop_buf_except(cache_gen);
        }
        for pool in &mut self.vb_shared_pools {
            pool.drop_buf_except(cache_gen);
        }
        for pool in &mut self.cp_sb_pool {
            pool.drop_buf_except(cache_gen);
        }
        for pool in &mut self.cp_ubo_pool {
            pool.drop_buf_except(cache_gen);
        }
        for stage_pools in &mut self.gp_ubo_pools {
            for pool in stage_pools {
                pool.drop_buf_except(cache_gen);
            }
        }
        for pool in &mut self.gp_ubo_shared_pools {
            pool.drop_buf_except(cache_gen);
        }
        self.index_buffer_cached.invalidate_except(cache_gen);
        for slot in &mut self.vertex_buffers_cached {
            slot.invalidate_except(cache_gen);
        }
        for stage in &mut self.gp_storage_buffers {
            stage.invalidate_cache_except(cache_gen);
        }
        for stage in &mut self.gp_uniform_buffers {
            stage.invalidate_cache_except(cache_gen);
        }
        self.cp_storage_buffers
            .invalidate_cache_preserving_host(cache_gen);
        self.cp_uniform_buffers
            .invalidate_cache_preserving_host(cache_gen);
        self.rebind_host_buffers();
    }

    /// Create the buffers again that are bound for graphics, but were evicted because no
    /// draw used them for a while.
    ///
    /// Setting a buffer creates it, but what does not change is not set again. This has
    /// to happen before the BDA page table is synchronized for the draw, so that it gets
    /// to know about them as well.
    pub fn restore_evicted_graphics_buffers(&mut self, buffer_cache: &mut BufferCache) {
        let generation = buffer_cache.eviction_generation();
        if self.graphics_eviction_generation == generation {
            return;
        }
        self.graphics_eviction_generation = generation;
        buffer_cache.without_evictions(|cache| {
            let mut restore = |range: &MultiRange, stage: BufferStage| {
                if !range.is_unmapped() {
                    cache.create_buffer_from_range(range, stage);
                }
            };
            if let Some((ref entry, _, _)) = self.ib_direct_multi {
                restore(&entry.range, BufferStage::IndexBuffer);
            } else {
                restore(&self.index_buffer.range, BufferStage::IndexBuffer);
            }
            for (index, vb) in self.vertex_buffers.iter().enumerate() {
                if self.vertex_buffers_enable_mask & (1 << index) != 0 {
                    restore(&vb.range, BufferStage::VertexBuffer);
                }
            }
            for tfb in &self.transform_feedback_buffers {
                restore(&tfb.range, BufferStage::TransformFeedback);
            }
            for (index, storage) in self.gp_storage_buffers.iter().enumerate() {
                let stage = BufferStage::from_graphics_stage_index(index);
                storage.for_each_used(|bounds| restore(&bounds.range, stage));
            }
            // A later shader may use the others without them being set again.
            for (index, uniform) in self.gp_uniform_buffers.iter().enumerate() {
                let stage = BufferStage::from_graphics_stage_index(index);
                for bounds in &uniform.buffers {
                    restore(&bounds.range, stage);
                }
            }
        });
    }

    /// [`Self::restore_evicted_graphics_buffers`] for the buffers bound for compute.
    fn restore_evicted_compute_buffers(&mut self, buffer_cache: &mut BufferCache) {
        let generation = buffer_cache.eviction_generation();
        if self.compute_eviction_generation == generation {
            return;
        }
        self.compute_eviction_generation = generation;
        buffer_cache.without_evictions(|cache| {
            for buffers in [&self.cp_storage_buffers, &self.cp_uniform_buffers] {
                buffers.for_each_used(|bounds| {
                    if !bounds.is_unmapped() {
                        cache.create_buffer_from_range(&bounds.range, BufferStage::Compute);
                    }
                });
            }
        });
    }

    /// Bind the graphics buffers again whose host bindings a compute commit just
    /// replaced by `storage` and `uniform`, and those that depend on what the
    /// dispatch does.
    ///
    /// Buffers bound for graphics only have to be synchronized again when the
    /// dispatch `may_modify_buffers`.
    fn restore_graphics_after_compute(
        &mut self,
        storage: &HostBindingSet,
        uniform: &HostBindingSet,
        may_modify_buffers: bool,
    ) {
        self.dispatched |= may_modify_buffers;
        for (i, stage) in self.gp_storage_buffers.iter_mut().enumerate() {
            if stage.dirty_volatile_slots() | stage.forget_host_bindings(storage) {
                self.gp_storage_dirty_stages |= 1u8 << i;
                self.gp_storage_buffers_dirty = true;
            }
        }
        for (i, stage) in self.gp_uniform_buffers.iter_mut().enumerate() {
            if stage.dirty_volatile_slots() | stage.forget_host_bindings(uniform) {
                self.gp_uniform_dirty_stages |= 1u8 << i;
                self.gp_uniform_buffers_dirty = true;
            }
        }
        if self.ib_direct_multi.is_some() || self.index_buffer.range.count() > 1 {
            self.index_buffer_dirty = true;
        }
        let vb_mask = self.vertex_buffers_enable_mask;
        for (i, vb) in self.vertex_buffers.iter().enumerate() {
            if (vb_mask >> i) & 1 != 0 && vb.range.count() > 1 {
                self.vertex_buffers_dirty_mask |= 1u16 << i;
            }
        }
    }

    /// Applies accumulated compute host-binding clobbers to the graphics
    /// binding state once before the next graphics commit.
    #[inline]
    fn flush_pending_compute_restore_gfx(&mut self) {
        if !self.pending_cp_restore_gfx {
            return;
        }
        self.pending_cp_restore_gfx = false;
        let storage = std::mem::take(&mut self.pending_cp_clobber_storage);
        let uniform = std::mem::take(&mut self.pending_cp_clobber_uniform);
        self.restore_graphics_after_compute(&storage, &uniform, false);
    }

    /// Bind all compute buffers again on the next dispatch.
    ///
    /// Has to be called after assigning uniform or storage buffers directly on
    /// the host pipeline, unless [`Self::rebind`] is called anyway.
    pub const fn rebind_compute(&mut self) {
        self.rebind_compute = true;
        self.cp_storage_live_binding_mask = 0;
        self.cp_uniform_live_binding_mask = 0;
        self.rebind_gen = self.rebind_gen.wrapping_add(1);
        let mut i = 0;
        while i < constants::TOTAL_CP_UNIFORM_BUFFERS {
            self.cp_uniform_slot_gen[i] = self.cp_uniform_slot_gen[i].wrapping_add(1);
            i += 1;
        }
    }

    /// Monotonic generation bumped on [`Self::rebind`] and [`Self::rebind_compute`]
    /// so external channel caches can invalidate on channel switches / resets.
    #[inline]
    #[must_use]
    pub const fn rebind_generation(&self) -> u64 {
        self.rebind_gen
    }

    /// Monotonic generation bumped only on full channel [`Self::rebind`]
    /// (unchanged across compute-only [`Self::rebind_compute`]).
    #[inline]
    #[must_use]
    pub const fn channel_rebind_generation(&self) -> u64 {
        self.channel_rebind_gen
    }

    /// Bind the buffers again that a compute-emulated mesh draw replaced, which
    /// are those at the host uniform buffer binding `cb_binding` and the host
    /// storage buffer bindings `sb_bindings`, and the index buffer.
    ///
    /// All other graphics bindings are still in place. The compute ones share the
    /// binding tables, but are not tracked against them, so all of those are bound
    /// again on the next dispatch.
    pub fn forget_host_bindings_for_mesh(&mut self, cb_binding: i32, sb_bindings: &[i32]) {
        let uniform = HostBindingSet::from_bindings([cb_binding]);
        let storage = HostBindingSet::from_bindings(sb_bindings.iter().copied());
        for (i, stage) in self.gp_storage_buffers.iter_mut().enumerate() {
            if stage.forget_host_bindings(&storage) {
                self.gp_storage_dirty_stages |= 1u8 << i;
                self.gp_storage_buffers_dirty = true;
            }
        }
        for (i, stage) in self.gp_uniform_buffers.iter_mut().enumerate() {
            if stage.forget_host_bindings(&uniform) {
                self.gp_uniform_dirty_stages |= 1u8 << i;
                self.gp_uniform_buffers_dirty = true;
            }
        }
        self.last_bound_ib = None;
        self.index_buffer_dirty = true;
        self.rebind_compute = true;
        self.cp_storage_live_binding_mask = 0;
        self.cp_uniform_live_binding_mask = 0;
    }

    // -----------------------------------------------------------------------
    // Commit compute bindings
    // -----------------------------------------------------------------------

    /// Commit compute bindings to the host pipeline (and flush `SupportBuffer` UBO).
    ///
    /// `may_modify_buffers` is whether the program can write to buffers, other
    /// than through buffer images: those are checked here.
    pub fn commit_compute_bindings<R: Renderer>(
        &mut self,
        renderer: &R,
        buffer_cache: &mut BufferCache,
        support_buffer_updater: &mut super::support_buffer_updater::SupportBufferUpdater,
        may_modify_buffers: bool,
    ) {
        let mut cache_gen = buffer_cache.removal_generation();
        if cache_gen != self.last_cp_cache_gen {
            self.restore_evicted_compute_buffers(buffer_cache);
            cache_gen = buffer_cache.removal_generation();
            self.check_cache_generation(cache_gen);
            self.last_cp_cache_gen = cache_gen;
        }
        let buffer_cache = &*buffer_cache;
        if std::mem::take(&mut self.rebind_compute) {
            self.cp_storage_buffers.clear_last_bound_host();
            self.cp_uniform_buffers.clear_last_bound_host();
            self.cp_storage_live_binding_mask = 0;
            self.cp_uniform_live_binding_mask = 0;
        }
        let cur_seq = buffer_cache.sequence_number();
        let cur_cpu_gen = compact_cpu_gen(buffer_cache.guest_cpu_write_gen());
        let (_, _, fdg_ssbo, fdg_ubo, _) = super::buffer::global_buffer_fdg_by_kind();
        let cur_vmod = buffer_cache.virtual_modified_sequence();
        let cur_frame = buffer_cache.frame_number();
        let seq_key = (cur_seq, cache_gen, cur_vmod);
        let ssbo_seq_unchanged =
            self.last_cp_ssbo_sync_key == seq_key && self.last_cp_ssbo_touch_frame == cur_frame;
        let ssbo_fdg_unchanged = self.last_cp_ssbo_fdg == fdg_ssbo;
        let ubo_seq_unchanged = self.last_cp_ubo_sync_key == seq_key
            && self.last_cp_ubo_touch_frame == cur_frame
            && (cur_cpu_gen == 0 || self.last_cp_ubo_cpu_gen == cur_cpu_gen);
        let ubo_fdg_unchanged = self.last_cp_ubo_fdg == fdg_ubo;

        let pipeline = renderer.pipeline();
        let ssbo_skip = self.cp_storage_buffers.count == 0
            || (ssbo_seq_unchanged
                && ssbo_fdg_unchanged
                && ((self.cp_storage_buffers.dirty_slots
                    | self.cp_storage_buffers.volatile_slots)
                    & self.cp_storage_buffers.active_slot_mask)
                    == 0);
        if ssbo_skip {
            self.storage_ranges.clear();
        } else {
            Self::bind_buffers_single(
                &mut self.storage_ranges,
                buffer_cache,
                &mut self.phys_buf_cache,
                &mut self.multi_buf_cache,
                &mut self.recent_multi_bufs,
                Some(&mut self.write_multi_buf_cache),
                &mut self.cp_storage_buffers,
                true,
                cache_gen,
                cur_seq,
                ssbo_seq_unchanged,
                ssbo_fdg_unchanged,
                (None, 0, 0),
            );
            if !self.storage_ranges.is_empty() {
                self.pending_cp_clobber_storage
                    .insert_assignments(&self.storage_ranges);
                self.cp_storage_live_binding_mask |= assignments_binding_mask(&self.storage_ranges);
            }
            self.last_cp_ssbo_sync_key = seq_key;
            self.last_cp_ssbo_fdg = fdg_ssbo;
            self.last_cp_ssbo_touch_frame = cur_frame;
        }

        let ubo_skip = self.cp_uniform_buffers.count == 0
            || (ubo_seq_unchanged
                && ubo_fdg_unchanged
                && ((self.cp_uniform_buffers.dirty_slots
                    | self.cp_uniform_buffers.volatile_slots)
                    & self.cp_uniform_buffers.active_slot_mask)
                    == 0);
        if ubo_skip {
            self.ranges.clear();
        } else {
            let ubo_dirty_bloom = if ubo_seq_unchanged && !ubo_fdg_unchanged {
                super::buffer::ubo_dirty_uid_bloom_since(self.last_cp_ubo_fdg, fdg_ubo)
            } else {
                None
            };
            let ubo_bloom_ctx = (ubo_dirty_bloom, self.last_cp_ubo_fdg, fdg_ubo);
            Self::bind_buffers_single(
                &mut self.ranges,
                buffer_cache,
                &mut self.phys_buf_cache,
                &mut self.multi_buf_cache,
                &mut self.recent_multi_bufs,
                None,
                &mut self.cp_uniform_buffers,
                false,
                cache_gen,
                cur_seq,
                ubo_seq_unchanged,
                ubo_fdg_unchanged,
                ubo_bloom_ctx,
            );
            if !self.ranges.is_empty() {
                self.pending_cp_clobber_uniform
                    .insert_assignments(&self.ranges);
                self.cp_uniform_live_binding_mask |= assignments_binding_mask(&self.ranges);
            }
            self.last_cp_ubo_sync_key = seq_key;
            self.last_cp_ubo_fdg = fdg_ubo;
            self.last_cp_ubo_touch_frame = cur_frame;
            self.last_cp_ubo_cpu_gen = cur_cpu_gen;
        }

        support_buffer_updater.commit_graphics_returning_assignments(renderer, &mut self.ranges);
        if !self.storage_ranges.is_empty() || !self.ranges.is_empty() {
            pipeline.commit_graphics_draw_buffers(None, None, &self.storage_ranges, &self.ranges);
        }

        let may_modify_buffers = may_modify_buffers || self.stores_to_buffer_images();
        if !self.buffer_textures.is_empty()
            || !self.buffer_texture_arrays.is_empty()
            || !self.buffer_image_arrays.is_empty()
        {
            self.commit_buffer_texture_bindings(buffer_cache);
        }

        self.dispatched |= may_modify_buffers;
        self.pending_cp_restore_gfx = true;
    }

    /// Whether any of the queued buffer texture bindings is written.
    fn stores_to_buffer_images(&self) -> bool {
        let is_store =
            |info: &TextureBindingInfo| info.flags.contains(TextureUsageFlags::IMAGE_STORE);
        self.buffer_textures
            .iter()
            .any(|b| is_store(&b.binding_info))
            || self
                .buffer_image_arrays
                .iter()
                .any(|b| is_store(&b.binding_info))
    }

    // -----------------------------------------------------------------------
    // Commit graphics bindings
    // -----------------------------------------------------------------------

    /// Resolve the vertex buffers that changed, or all of them on a `rebind`, and
    /// only synchronize the others if `need_sync`.
    ///
    /// Returns how many of `last_bound_vbs` to send to the host, or `None` if it
    /// already has them.
    fn update_vertex_buffers(
        &mut self,
        buffer_cache: &BufferCache,
        cache_gen: u64,
        cur_seq: i32,
        rebind: bool,
        need_sync: bool,
    ) -> Option<usize> {
        let dirty = std::mem::take(&mut self.vertex_buffers_dirty_mask);
        let dirty = u32::from(if rebind { u16::MAX } else { dirty });
        if !need_sync && dirty == 0 {
            return None;
        }
        let enabled = self.vertex_buffers_enable_mask;
        let mut changed = false;
        if dirty != 0 && !self.last_bound_vbs_valid {
            self.last_bound_vbs_valid = true;
            changed = true;
        }

        let frame = buffer_cache.frame_number();
        let mut deferred_dirty = 0u32;
        let mut deferred_sync = 0u32;

        // Pass 1: resolve clean single-range VB slots directly without
        // constructing `SyncBatch` or scanning `is_synced_for_seq` twice.
        let mut remaining = if need_sync { dirty | enabled } else { dirty };
        while remaining != 0 {
            let index = remaining.trailing_zeros() as usize;
            let bit = 1u32 << index;
            remaining &= !bit;

            if dirty & bit == 0 {
                let vb = &self.vertex_buffers[index];
                let slot = &mut self.vertex_buffers_cached[index];
                if slot
                    .try_resolve_clean(
                        &vb.range,
                        &mut self.phys_buf_cache,
                        false,
                        false,
                        BOUND_KIND_VB,
                        cache_gen,
                        cur_seq,
                        0,
                        u64::MAX,
                    )
                    .is_some()
                {
                    slot.touch_used_frame(frame);
                } else {
                    deferred_sync |= bit;
                }
                continue;
            }
            if enabled & bit == 0 {
                if self.last_bound_vbs[index] != NO_VERTEX_BUFFER {
                    self.last_bound_vbs[index] = NO_VERTEX_BUFFER;
                    changed = true;
                }
                continue;
            }
            let vb = &self.vertex_buffers[index];
            let slot = &mut self.vertex_buffers_cached[index];
            if let Some(buffer) = slot.try_resolve_clean(
                &vb.range,
                &mut self.phys_buf_cache,
                false,
                false,
                BOUND_KIND_VB,
                cache_gen,
                cur_seq,
                0,
                u64::MAX,
            ) {
                slot.touch_used_frame(frame);
                let desc = VertexBufferDescriptor {
                    buffer,
                    stride: vb.stride,
                    divisor: vb.divisor,
                };
                if self.last_bound_vbs[index] != desc {
                    self.last_bound_vbs[index] = desc;
                    changed = true;
                }
            } else {
                deferred_dirty |= bit;
            }
        }

        // Pass 2: batch-synchronize only when multiple VB slots need CPU
        // synchronization, pre-seeding cold single-range buffers so every dirty
        // VB coalesces into one `ReprotectBatch`.
        let read = deferred_dirty | deferred_sync;
        if read != 0 {
            if read.count_ones() > 1 {
                let mut seed_rem = read;
                while seed_rem != 0 {
                    let index = seed_rem.trailing_zeros() as usize;
                    seed_rem &= seed_rem - 1;
                    let range = &self.vertex_buffers[index].range;
                    if range.count() == 1 {
                        let sub = range.get_sub_range(0);
                        let addr = sub.address();
                        let sz = sub.size();
                        if addr != PTE_UNMAPPED
                            && sz != 0
                            && !self.vertex_buffers_cached[index]
                                .covers_single_range(cache_gen, addr, sz)
                            && self.phys_buf_cache.peek(addr, sz).is_none()
                        {
                            if let Some(found) = buffer_cache
                                .find_buffer_arc(addr, sz)
                                .filter(|b| b.fully_contains(addr, sz))
                            {
                                self.vertex_buffers_cached[index].seed_buf(
                                    &found,
                                    addr,
                                    sz,
                                    cache_gen,
                                    BOUND_KIND_VB,
                                );
                            }
                        }
                    }
                }
                let mut batch = SyncBatch::default();
                let mut batch_rem = read;
                while batch_rem != 0 {
                    let index = batch_rem.trailing_zeros() as usize;
                    batch_rem &= batch_rem - 1;
                    let pending = self.vertex_buffers_cached[index].pending_sync(
                        &self.vertex_buffers[index].range,
                        Some(&self.phys_buf_cache),
                        false,
                        BOUND_KIND_VB,
                        cache_gen,
                        cur_seq,
                        0,
                        u64::MAX,
                    );
                    batch.push(pending, BOUND_KIND_VB);
                }
                let _ = batch.synchronize();
            }

            let mut sync_rem = deferred_sync;
            while sync_rem != 0 {
                let index = sync_rem.trailing_zeros() as usize;
                sync_rem &= sync_rem - 1;
                let vb = &self.vertex_buffers[index];
                let slot = &mut self.vertex_buffers_cached[index];
                slot.sync_only_with_multi_cache(
                    &vb.range,
                    buffer_cache,
                    Some(&mut self.multi_buf_cache),
                    BOUND_KIND_VB,
                    cache_gen,
                    cur_seq,
                    0,
                    u64::MAX,
                );
                slot.touch_used_frame(frame);
            }

            let mut dirty_rem = deferred_dirty;
            while dirty_rem != 0 {
                let index = dirty_rem.trailing_zeros() as usize;
                dirty_rem &= dirty_rem - 1;
                let vb = &self.vertex_buffers[index];
                let slot = &mut self.vertex_buffers_cached[index];
                let buffer = slot.resolve_with_multi_and_recent(
                    &vb.range,
                    buffer_cache,
                    &mut self.phys_buf_cache,
                    Some(&mut self.multi_buf_cache),
                    Some(&mut self.recent_multi_bufs),
                    None,
                    BufferStage::VertexBuffer,
                    false,
                    false,
                    BOUND_KIND_VB,
                    cache_gen,
                    cur_seq,
                    0,
                    u64::MAX,
                );
                slot.touch_used_frame(frame);
                let desc = VertexBufferDescriptor {
                    buffer,
                    stride: vb.stride,
                    divisor: vb.divisor,
                };
                if self.last_bound_vbs[index] != desc {
                    self.last_bound_vbs[index] = desc;
                    changed = true;
                }
            }
        }

        if !changed {
            return None;
        }
        // Those that were just disabled are sent as empty once.
        let enabled_len = (u32::BITS - enabled.leading_zeros()) as usize;
        let send_len = self.last_bound_vbs_len.max(enabled_len);
        self.last_bound_vbs_len = enabled_len;
        Some(send_len)
    }

    /// Commit graphics bindings to the host pipeline (and flush `SupportBuffer` UBO).
    pub fn commit_graphics_bindings<R: Renderer>(
        &mut self,
        renderer: &R,
        buffer_cache: &mut BufferCache,
        capabilities: &Capabilities,
        indexed: bool,
        support_buffer_updater: &mut super::support_buffer_updater::SupportBufferUpdater,
    ) {
        self.restore_evicted_graphics_buffers(buffer_cache);
        let buffer_cache = &*buffer_cache;
        let cache_gen = buffer_cache.removal_generation();
        self.check_cache_generation(cache_gen);
        let rebind = self.rebind;
        if rebind {
            self.pending_cp_restore_gfx = false;
            self.pending_cp_clobber_storage.clear();
            self.pending_cp_clobber_uniform.clear();
            self.last_bound_ib = None;
            self.last_bound_vbs_valid = false;
            for stage in &mut self.gp_storage_buffers {
                stage.clear_last_bound_host();
            }
            for stage in &mut self.gp_uniform_buffers {
                stage.clear_last_bound_host();
            }
        } else {
            self.flush_pending_compute_restore_gfx();
        }
        let cur_seq = buffer_cache.sequence_number();
        let cur_cpu_gen = compact_cpu_gen(buffer_cache.guest_cpu_write_gen());
        let (fdg_ib, fdg_vb, fdg_ssbo, fdg_ubo, fdg_tf) =
            super::buffer::global_buffer_fdg_by_kind();
        let dispatched = std::mem::take(&mut self.dispatched);
        if dispatched {
            // Also covers an indexed draw that only follows after others.
            self.last_synced_seq_ib = cur_seq.wrapping_sub(1);
        }
        let seq_changed = rebind || dispatched || self.last_synced_seq != cur_seq;
        let cpu_gen_changed = cur_cpu_gen != 0 && self.last_synced_cpu_gen != cur_cpu_gen;
        let need_sync_ib =
            rebind || self.last_synced_seq_ib != cur_seq || self.last_synced_fdg_ib != fdg_ib;
        let need_sync_vb = seq_changed || self.last_synced_fdg_vb != fdg_vb;
        let need_sync_ssbo = seq_changed || self.last_synced_fdg_ssbo != fdg_ssbo;
        let need_sync_ubo = seq_changed || cpu_gen_changed || self.last_synced_fdg_ubo != fdg_ubo;
        let need_sync_tf = seq_changed || self.last_synced_fdg_tf != fdg_tf;
        // When buffers received `force_dirty` inside the same sequence number, only
        // the slots that belong to them have to be looked at. The host bindings of
        // all others are known to be in place.
        let skip_unchanged = !seq_changed;
        let skip_unchanged_ubo = !seq_changed && !cpu_gen_changed;
        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        if prof {
            CBUF_PROF_COMMITS.fetch_add(1, Ordering::Relaxed);
            if seq_changed {
                CBUF_PROF_SYNC_ALL.fetch_add(1, Ordering::Relaxed);
            }
        }
        let diag_cbuf = self.diag_ib_vb.enabled;
        let pipeline = renderer.pipeline();
        // -- Index buffer --
        let t_ib = diag_cbuf.then(std::time::Instant::now);
        let mut ib_assign = None;
        if indexed {
            let mut direct_multi_handled = false;
            if let Some((ref entry, rel_off, direct_take)) = self.ib_direct_multi {
                if entry.cache_gen == cache_gen {
                    let cur_frame = buffer_cache.frame_number();
                    let vmod = buffer_cache.virtual_modified_sequence();
                    let resolved_mb = if let Some(pair) = entry.enclosing_mb.get() {
                        Some(pair)
                    } else if let Some((base_range, mb)) = buffer_cache
                        .get_buffer_range_multi_cached(
                            &entry.range,
                            BufferStage::IndexBuffer,
                            false,
                            BOUND_KIND_IB,
                            cur_seq,
                        )
                    {
                        let base_off = base_range.offset as u64;
                        let mod_seq = mb.modification_sequence_number();
                        entry.sync_seq.store(cur_seq, Ordering::Relaxed);
                        entry.kind_fdg.store(fdg_ib, Ordering::Relaxed);
                        entry.mod_seq.store(mod_seq, Ordering::Relaxed);
                        entry.virtual_mod_seq.store(vmod, Ordering::Relaxed);
                        entry.last_touched_frame.store(cur_frame, Ordering::Relaxed);
                        let _ = entry.enclosing_mb.set((mb, base_off));
                        entry.enclosing_mb.get()
                    } else {
                        None
                    };
                    if let Some((mb, base_off)) = resolved_mb {
                        if self.index_buffer_dirty || rebind || need_sync_ib {
                            let cur_mod_seq = mb.modification_sequence_number();
                            let clean = entry.sync_seq.load(Ordering::Relaxed) == cur_seq
                                && entry.kind_fdg.load(Ordering::Relaxed) == fdg_ib
                                && entry.mod_seq.load(Ordering::Relaxed) == cur_mod_seq
                                && entry.virtual_mod_seq.load(Ordering::Relaxed) == vmod;
                            if !clean {
                                let _ = buffer_cache.synchronize_multi_range_for_seq(
                                    &entry.range,
                                    cur_seq,
                                    BOUND_KIND_IB,
                                );
                                entry.sync_seq.store(cur_seq, Ordering::Relaxed);
                                entry.kind_fdg.store(fdg_ib, Ordering::Relaxed);
                                entry.mod_seq.store(cur_mod_seq, Ordering::Relaxed);
                                entry.virtual_mod_seq.store(vmod, Ordering::Relaxed);
                            }
                        }
                        if entry.last_touched_frame.load(Ordering::Relaxed) != cur_frame {
                            entry.last_touched_frame.store(cur_frame, Ordering::Relaxed);
                            buffer_cache.touch_multi_range_buffer(mb);
                        }
                        if self.index_buffer_dirty || rebind {
                            self.index_buffer_dirty = false;
                            let buffer = BufferRange::new(
                                mb.handle(),
                                (base_off + rel_off) as i32,
                                direct_take as i32,
                            );
                            let key = Some((buffer, self.index_buffer.index_type));
                            if self.last_bound_ib != key {
                                self.last_bound_ib = key;
                                ib_assign = key;
                            }
                        }
                        direct_multi_handled = true;
                    }
                }
            }
            if !direct_multi_handled {
                self.materialize_ib_direct_multi();
                if self.index_buffer_dirty || rebind {
                    self.index_buffer_dirty = false;

                    if !self.index_buffer.range.is_unmapped() {
                        let buffer = self
                            .index_buffer_cached
                            .try_resolve_clean(
                                &self.index_buffer.range,
                                &mut self.phys_buf_cache,
                                false,
                                false,
                                BOUND_KIND_IB,
                                cache_gen,
                                cur_seq,
                                0,
                                u64::MAX,
                            )
                            .unwrap_or_else(|| {
                                self.index_buffer_cached.resolve_with_multi_and_recent(
                                    &self.index_buffer.range,
                                    buffer_cache,
                                    &mut self.phys_buf_cache,
                                    Some(&mut self.multi_buf_cache),
                                    Some(&mut self.recent_multi_bufs),
                                    None,
                                    BufferStage::IndexBuffer,
                                    false,
                                    false,
                                    BOUND_KIND_IB,
                                    cache_gen,
                                    cur_seq,
                                    0,
                                    u64::MAX,
                                )
                            });
                        let key = Some((buffer, self.index_buffer.index_type));
                        if self.last_bound_ib != key {
                            self.last_bound_ib = key;
                            ib_assign = key;
                        }
                    }
                } else if need_sync_ib
                    && !self.index_buffer.range.is_unmapped()
                    && self
                        .index_buffer_cached
                        .try_resolve_clean(
                            &self.index_buffer.range,
                            &mut self.phys_buf_cache,
                            false,
                            false,
                            BOUND_KIND_IB,
                            cache_gen,
                            cur_seq,
                            0,
                            u64::MAX,
                        )
                        .is_none()
                {
                    self.index_buffer_cached.sync_only_with_multi_cache(
                        &self.index_buffer.range,
                        buffer_cache,
                        Some(&mut self.multi_buf_cache),
                        BOUND_KIND_IB,
                        cache_gen,
                        cur_seq,
                        0,
                        u64::MAX,
                    );
                }
                self.index_buffer_cached
                    .touch_used_frame(buffer_cache.frame_number());
            }
            self.last_synced_seq_ib = cur_seq;
            self.last_synced_fdg_ib = fdg_ib;
        } else if rebind {
            self.index_buffer_dirty = true;
        }
        if let Some(t) = t_ib {
            self.diag_ib_vb.cbuf_ib_ns += u64::try_from(t.elapsed().as_nanos()).unwrap_or(0);
        }

        // -- Vertex buffers --
        let t_vb = diag_cbuf.then(std::time::Instant::now);
        let vb_len =
            self.update_vertex_buffers(buffer_cache, cache_gen, cur_seq, rebind, need_sync_vb);
        if let Some(t) = t_vb {
            self.diag_ib_vb.cbuf_vb_ns += u64::try_from(t.elapsed().as_nanos()).unwrap_or(0);
        }

        // -- Transform feedback buffers --
        self.transform_feedback_written |= dispatched;
        if self.transform_feedback_buffers_dirty
            || rebind
            || (self.transform_feedback_written && self.has_transform_feedback_outputs)
        {
            self.transform_feedback_buffers_dirty = false;
            self.transform_feedback_written = false;

            if capabilities.supports_transform_feedback {
                let mut tfbs = [BufferRange::EMPTY; constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS];

                for index in 0..constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS {
                    let tfb = &self.transform_feedback_buffers[index];
                    if tfb.is_unmapped() {
                        continue;
                    }
                    if tfb.range.count() == 1 {
                        let sub = tfb.range.get_sub_range(0);
                        if let Some(b) = buffer_cache.find_buffer_arc(sub.address(), sub.size()) {
                            b.mark_bound_kind(BOUND_KIND_TF);
                        }
                    }
                    tfbs[index] = buffer_cache.get_buffer_range_from_multi(
                        &tfb.range,
                        BufferStage::TransformFeedback,
                        true,
                    );
                }

                pipeline.set_transform_feedback_buffers(&tfbs);
            } else if self.has_transform_feedback_outputs {
                let alignment = capabilities.storage_buffer_offset_alignment as u64;

                let mut buffers =
                    std::array::from_fn::<_, { constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS }, _>(
                        |_| BufferAssignment::new(0, BufferRange::EMPTY),
                    );

                for index in 0..constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS {
                    let tfb = &self.transform_feedback_buffers[index];
                    if tfb.is_unmapped() {
                        buffers[index] = BufferAssignment::new(index as i32, BufferRange::EMPTY);
                        continue;
                    }

                    let range = &tfb.range;
                    let address0 = range.get_sub_range(0).address();
                    let address = bit_utils::align_down_u64(address0, alignment);

                    let adjusted_range = if range.count() == 1 {
                        MultiRange::single(
                            address,
                            range.get_sub_range(0).size() + (address0 - address),
                        )
                    } else {
                        let mut sub_ranges = Vec::with_capacity(range.count());
                        sub_ranges.push(MemoryRange::new(
                            address,
                            range.get_sub_range(0).size() + (address0 - address),
                        ));
                        for i in 1..range.count() {
                            sub_ranges.push(range.get_sub_range(i));
                        }
                        MultiRange::new(sub_ranges)
                    };

                    let tfe_offset = ((address0 as i32) & (alignment as i32 - 1)) / 4;
                    support_buffer_updater.set_tfe_offset(index, tfe_offset);

                    buffers[index] = BufferAssignment::new(
                        index as i32,
                        buffer_cache.get_buffer_range_from_multi(
                            &adjusted_range,
                            BufferStage::TransformFeedback,
                            true,
                        ),
                    );
                }

                pipeline.set_storage_buffers(&buffers);
                if self.cp_storage_live_binding_mask != 0
                    && (assignments_binding_mask(&buffers) & self.cp_storage_live_binding_mask) != 0
                {
                    self.cp_storage_live_binding_mask =
                        self.cp_storage_buffers.forget_host_bindings_and_live_mask(
                            &HostBindingSet::from_assignments(&buffers),
                        );
                }
            }
        } else if need_sync_tf {
            for index in 0..constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS {
                let tfb = &self.transform_feedback_buffers[index];
                if tfb.is_unmapped() {
                    continue;
                }
                buffer_cache.synchronize_buffer_range_from_multi(&tfb.range);
            }
        }

        // -- Storage buffers --
        let t_ssbo = diag_cbuf.then(std::time::Instant::now);
        self.storage_ranges.clear();
        if self.gp_storage_buffers_dirty || rebind {
            let stage_mask = if rebind || need_sync_ssbo {
                self.gp_storage_nonempty_stages
            } else {
                self.gp_storage_dirty_stages & self.gp_storage_nonempty_stages
            };
            self.gp_storage_buffers_dirty = false;
            self.gp_storage_dirty_stages = 0;
            if stage_mask != 0 {
                Self::bind_buffers_multi(
                    &mut self.storage_ranges,
                    buffer_cache,
                    &mut self.phys_buf_cache,
                    &mut self.multi_buf_cache,
                    &mut self.recent_multi_bufs,
                    Some(&mut self.write_multi_buf_cache),
                    &mut self.gp_storage_buffers,
                    true,
                    cache_gen,
                    cur_seq,
                    stage_mask,
                    need_sync_ssbo,
                    skip_unchanged,
                    (None, 0, 0),
                    None,
                );
                if !self.storage_ranges.is_empty()
                    && self.cp_storage_live_binding_mask != 0
                    && (assignments_binding_mask(&self.storage_ranges)
                        & self.cp_storage_live_binding_mask)
                        != 0
                {
                    self.cp_storage_live_binding_mask =
                        self.cp_storage_buffers.forget_host_bindings_and_live_mask(
                            &HostBindingSet::from_assignments(&self.storage_ranges),
                        );
                }
            }
        } else if need_sync_ssbo && self.gp_storage_nonempty_stages != 0 {
            Self::update_buffers(
                buffer_cache,
                &mut self.multi_buf_cache,
                &mut self.gp_storage_buffers,
                self.gp_storage_nonempty_stages,
                BOUND_KIND_SSBO,
                cache_gen,
                cur_seq,
                skip_unchanged,
                (None, 0, 0),
            );
        }
        if let Some(t) = t_ssbo {
            self.diag_ib_vb.cbuf_ssbo_ns += u64::try_from(t.elapsed().as_nanos()).unwrap_or(0);
        }

        let t_ubo = (prof || diag_cbuf).then(std::time::Instant::now);
        let mut ubo_was_bind = false;
        let ubo_dirty_bloom = if skip_unchanged_ubo && need_sync_ubo {
            super::buffer::ubo_dirty_uid_bloom_since(self.last_synced_fdg_ubo, fdg_ubo)
        } else {
            None
        };
        let ubo_bloom_ctx = (ubo_dirty_bloom, self.last_synced_fdg_ubo, fdg_ubo);
        // -- Uniform buffers --
        self.ranges.clear();
        if self.gp_uniform_buffers_dirty || rebind {
            ubo_was_bind = true;
            let stage_mask = if rebind || need_sync_ubo {
                self.gp_uniform_nonempty_stages
            } else {
                self.gp_uniform_dirty_stages & self.gp_uniform_nonempty_stages
            };
            self.gp_uniform_buffers_dirty = false;
            self.gp_uniform_dirty_stages = 0;
            if stage_mask != 0 {
                let ubo_diag = diag_cbuf.then_some(&mut self.diag_ib_vb);
                Self::bind_buffers_multi(
                    &mut self.ranges,
                    buffer_cache,
                    &mut self.phys_buf_cache,
                    &mut self.multi_buf_cache,
                    &mut self.recent_multi_bufs,
                    None,
                    &mut self.gp_uniform_buffers,
                    false,
                    cache_gen,
                    cur_seq,
                    stage_mask,
                    need_sync_ubo,
                    skip_unchanged_ubo,
                    ubo_bloom_ctx,
                    ubo_diag,
                );
                if !self.ranges.is_empty()
                    && self.cp_uniform_live_binding_mask != 0
                    && (assignments_binding_mask(&self.ranges) & self.cp_uniform_live_binding_mask)
                        != 0
                {
                    self.cp_uniform_live_binding_mask =
                        self.cp_uniform_buffers.forget_host_bindings_and_live_mask(
                            &HostBindingSet::from_assignments(&self.ranges),
                        );
                }
            }
        } else if need_sync_ubo && self.gp_uniform_nonempty_stages != 0 {
            Self::update_buffers(
                buffer_cache,
                &mut self.multi_buf_cache,
                &mut self.gp_uniform_buffers,
                self.gp_uniform_nonempty_stages,
                BOUND_KIND_UBO,
                cache_gen,
                cur_seq,
                skip_unchanged_ubo,
                ubo_bloom_ctx,
            );
        }

        if let Some(t) = t_ubo {
            let elapsed = u64::try_from(t.elapsed().as_nanos()).unwrap_or(0);
            if prof {
                CBUF_PROF_UBO_NS.fetch_add(elapsed, Ordering::Relaxed);
            }
            if diag_cbuf {
                if ubo_was_bind {
                    self.diag_ib_vb.cbuf_ubo_bind_ns += elapsed;
                } else {
                    self.diag_ib_vb.cbuf_ubo_sync_ns += elapsed;
                }
            }
        }

        let t_vk = diag_cbuf.then(std::time::Instant::now);
        support_buffer_updater.commit_graphics_returning_assignments(renderer, &mut self.ranges);
        let vb_slice = vb_len.map(|len| &self.last_bound_vbs[..len]);
        let ssbo_ranges = &self.storage_ranges;
        let ubo_ranges = &self.ranges;
        if ib_assign.is_some()
            || vb_slice.is_some()
            || !ssbo_ranges.is_empty()
            || !ubo_ranges.is_empty()
        {
            pipeline.commit_graphics_draw_buffers(ib_assign, vb_slice, ssbo_ranges, ubo_ranges);
        }
        if let Some(t) = t_vk {
            self.diag_ib_vb.cbuf_vk_call_ns += u64::try_from(t.elapsed().as_nanos()).unwrap_or(0);
        }
        if !self.buffer_textures.is_empty()
            || !self.buffer_texture_arrays.is_empty()
            || !self.buffer_image_arrays.is_empty()
        {
            let t_tbo = diag_cbuf.then(std::time::Instant::now);
            self.commit_buffer_texture_bindings(buffer_cache);
            if let Some(t) = t_tbo {
                self.diag_ib_vb.cbuf_tbo_ns += u64::try_from(t.elapsed().as_nanos()).unwrap_or(0);
            }
        }

        self.last_synced_seq = cur_seq;
        self.last_synced_fdg_vb = fdg_vb;
        self.last_synced_fdg_ssbo = fdg_ssbo;
        self.last_synced_fdg_ubo = fdg_ubo;
        self.last_synced_fdg_tf = fdg_tf;
        self.last_synced_cpu_gen = cur_cpu_gen;
        self.rebind = false;
    }

    // -----------------------------------------------------------------------
    // Internal: bind buffers (multi-stage)
    // -----------------------------------------------------------------------

    /// Collects changed multi-stage buffer assignments into `ranges_buf`.
    #[allow(clippy::too_many_arguments)]
    fn bind_buffers_multi(
        ranges_buf: &mut Vec<BufferAssignment>,
        buffer_cache: &BufferCache,
        phys_buf_cache: &mut PhysBufCache,
        multi_buf_cache: &mut [Option<CachedMultiSlot>; MULTI_BUF_CACHE_LEN],
        recent_multi_bufs: &mut [Option<CachedMultiBuf>; RECENT_MULTI_BUFS],
        mut write_multi_buf_cache: Option<&mut WriteMultiBufCache>,
        bindings: &mut [BuffersPerStage],
        is_storage: bool,
        cache_gen: u64,
        cur_seq: i32,
        stage_mask: u8,
        need_sync_all: bool,
        skip_unchanged: bool,
        ubo_bloom_ctx: (Option<u64>, u64, u64),
        mut ubo_diag: Option<&mut IbVbUboDiag>,
    ) {
        const MAX_DEFERRED: usize = 16;
        ranges_buf.clear();
        let bound_kind = if is_storage {
            BOUND_KIND_SSBO
        } else {
            BOUND_KIND_UBO
        };
        let cur_cpu_gen = if is_storage {
            0
        } else {
            compact_cpu_gen(buffer_cache.guest_cpu_write_gen())
        };
        let (ubo_dirty_bloom, prev_fdg_ubo, cur_fdg_ubo) = ubo_bloom_ctx;
        let frame = buffer_cache.frame_number();
        let mut deferred = [(0u8, 0u8, 0u8); MAX_DEFERRED];
        let mut deferred_count = 0usize;
        let mut deferred_overflow: Vec<(usize, usize)> = Vec::new();
        let mut visited_ubo_stages = 0u8;
        let t_p1 = ubo_diag.is_some().then(std::time::Instant::now);

        // Pass 1: resolve clean and volatile-only single-range slots directly
        // in one pass, deferring only non-volatile tracked-dirty, writable,
        // multi-range, or unmapped/uncached slots to Pass 2.
        let mut mask = stage_mask;
        while mask != 0 {
            let stage_idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if stage_idx >= bindings.len() {
                break;
            }
            let buffers = &mut bindings[stage_idx];
            let raw_dirty = buffers.dirty_slots;
            buffers.dirty_slots = 0;
            if buffers.count == 0 || (!need_sync_all && (raw_dirty & buffers.active_slot_mask) == 0)
            {
                continue;
            }
            if !is_storage
                && skip_unchanged
                && (raw_dirty & buffers.active_slot_mask) == 0
                && buffers.all_active_synced_seq == cur_seq
                && buffers.all_active_synced_cache_gen == cache_gen
                && buffers.all_active_synced_fdg_ubo == prev_fdg_ubo
            {
                if let Some(bloom) = ubo_dirty_bloom {
                    if (buffers.bound_ubo_uid_mask & bloom) == 0 {
                        buffers.all_active_synced_fdg_ubo = cur_fdg_ubo;
                        if let Some(diag) = ubo_diag.as_deref_mut() {
                            diag.ubo_bind_unchanged_skips += buffers.count as u64;
                        }
                        continue;
                    }
                }
            }
            if !is_storage {
                visited_ubo_stages |= 1u8 << stage_idx;
            }

            for i in 0..buffers.count {
                let binding_info = &buffers.bindings[i];
                let slot_idx = binding_info.slot as usize;
                let is_slot_dirty = slot_idx >= 32 || (raw_dirty & (1u32 << slot_idx)) != 0;
                if !need_sync_all && !is_slot_dirty {
                    continue;
                }
                let Some(bounds) = buffers.buffers.get(slot_idx) else {
                    continue;
                };
                if bounds.is_unmapped() {
                    continue;
                }
                let sync_limit = buffers.sync_limits[i];
                if skip_unchanged && !is_slot_dirty {
                    let slot = &mut buffers.cached[slot_idx];
                    if !is_storage {
                        if let Some(bloom) = ubo_dirty_bloom {
                            if slot.cache_gen == cache_gen
                                && slot.last_addr != u64::MAX
                                && slot.sync_seq == cur_seq
                                && slot.synced_ubo_fdg == prev_fdg_ubo
                                && slot.last_sync_size >= slot.last_size.min(sync_limit)
                                && slot.cached_buf_uid != 0
                                && ((1u64 << (slot.cached_buf_uid & 63)) & bloom) == 0
                            {
                                slot.synced_ubo_fdg = cur_fdg_ubo;
                                if let Some(diag) = ubo_diag.as_deref_mut() {
                                    diag.ubo_bind_unchanged_skips += 1;
                                }
                                continue;
                            }
                        }
                    }
                    let status = slot.unchanged_status(cache_gen, cur_seq, sync_limit);
                    if status != 0 {
                        if !is_storage {
                            slot.synced_ubo_fdg = cur_fdg_ubo;
                        }
                        if let Some(diag) = ubo_diag.as_deref_mut() {
                            diag.ubo_bind_unchanged_skips += 1;
                            if status == 2 {
                                diag.ubo_bind_sfdg_hits += 1;
                            }
                        }
                        continue;
                    }
                }
                let is_write = is_storage && bounds.flags.contains(BufferUsageFlags::WRITE);
                let mut res = buffers.cached[slot_idx].try_resolve_clean_with_flags(
                    &bounds.range,
                    phys_buf_cache,
                    is_write,
                    is_storage,
                    bound_kind,
                    cache_gen,
                    cur_seq,
                    cur_cpu_gen,
                    sync_limit,
                );
                if matches!(res, Err(CachedSlot::P2_WHY_SLOT_MISS)) {
                    let sub = bounds.range.get_sub_range(0);
                    let addr = sub.address();
                    let sz = sub.size();
                    if let Some(found) = buffer_cache
                        .find_buffer_arc(addr, sz)
                        .filter(|b| b.fully_contains(addr, sz))
                    {
                        phys_buf_cache.insert(addr, &found);
                        res = buffers.cached[slot_idx].try_resolve_clean_with_flags(
                            &bounds.range,
                            phys_buf_cache,
                            is_write,
                            is_storage,
                            bound_kind,
                            cache_gen,
                            cur_seq,
                            cur_cpu_gen,
                            sync_limit,
                        );
                    }
                }
                match res {
                    Ok((range, flags)) => {
                        if !is_storage {
                            buffers.cached[slot_idx].synced_ubo_fdg = cur_fdg_ubo;
                        }
                        if let Some(diag) = ubo_diag.as_deref_mut() {
                            if (flags & 1) != 0 {
                                diag.ubo_bind_sfdg_hits += 1;
                            }
                            if (flags & 2) != 0 {
                                diag.ubo_bind_p1_dirty_syncs += 1;
                            }
                            if (flags & 4) != 0 {
                                diag.ubo_bind_p1_vol_syncs += 1;
                            }
                        }
                        buffers.cached[slot_idx].touch_used_frame(frame);
                        let key = (binding_info.binding, range);
                        if buffers.last_bound_host[i] != key {
                            buffers.last_bound_host[i] = key;
                            ranges_buf.push(BufferAssignment::new(binding_info.binding, range));
                        }
                    }
                    Err(why) => {
                        if let Some(diag) = ubo_diag.as_deref_mut() {
                            match why {
                                CachedSlot::P2_WHY_MULTI => diag.ubo_p2_multi += 1,
                                CachedSlot::P2_WHY_SLOT_MISS => diag.ubo_p2_slot_miss += 1,
                                CachedSlot::P2_WHY_VDEPS => diag.ubo_p2_vdeps += 1,
                                CachedSlot::P2_WHY_DIRTY_RANGE => diag.ubo_p2_dirty_range += 1,
                                CachedSlot::P2_WHY_NON_GRAN => diag.ubo_p2_non_gran += 1,
                                _ => {}
                            }
                        }
                        if deferred_count < MAX_DEFERRED
                            && u8::try_from(stage_idx).is_ok()
                            && u8::try_from(i).is_ok()
                        {
                            deferred[deferred_count] = (stage_idx as u8, i as u8, why);
                            deferred_count += 1;
                        } else {
                            deferred_overflow.push((stage_idx, i));
                        }
                    }
                }
            }
        }

        if let Some(t) = t_p1 {
            if let Some(diag) = ubo_diag.as_deref_mut() {
                diag.ubo_bind_p1_ns += u64::try_from(t.elapsed().as_nanos()).unwrap_or(0);
            }
        }

        // Pass 2: batch-synchronize only when multiple slots deferred (a
        // single deferred slot gains nothing from `SyncBatch`), then run full
        // resolution for all deferred slots.
        let total_deferred = deferred_count + deferred_overflow.len();
        if total_deferred != 0 {
            let t_p2 = ubo_diag.is_some().then(std::time::Instant::now);
            let mut single_resident_done = false;
            if total_deferred == 1
                && !is_storage
                && deferred_count == 1
                && (deferred[0].2 == CachedSlot::P2_WHY_NON_GRAN
                    || deferred[0].2 == CachedSlot::P2_WHY_DIRTY_RANGE)
            {
                let (stage_u8, idx_u8, why) = deferred[0];
                let stage_idx = usize::from(stage_u8);
                let i = usize::from(idx_u8);
                let buffers = &mut bindings[stage_idx];
                let binding = buffers.bindings[i].binding;
                let slot_idx = buffers.bindings[i].slot as usize;
                let bounds = &buffers.buffers[slot_idx];
                let sync_limit = buffers.sync_limits[i];
                if let Some(range) = buffers.cached[slot_idx].try_sync_single_resident_ubo(
                    &bounds.range,
                    cache_gen,
                    cur_seq,
                    cur_cpu_gen,
                    sync_limit,
                    why == CachedSlot::P2_WHY_DIRTY_RANGE,
                ) {
                    buffers.cached[slot_idx].synced_ubo_fdg = cur_fdg_ubo;
                    buffers.cached[slot_idx].touch_used_frame(frame);
                    let key = (binding, range);
                    if buffers.last_bound_host[i] != key {
                        buffers.last_bound_host[i] = key;
                        ranges_buf.push(BufferAssignment::new(binding, range));
                    }
                    single_resident_done = true;
                }
            }
            if !single_resident_done {
                let mut batched_mask = 0u32;
                let mut batch_ran = false;
                if total_deferred > 1 {
                    // Pre-seed cold single-range deferred slots (including
                    // writable single-range SSBOs) before collecting `SyncBatch`
                    // so every dirty buffer coalesces into one `ReprotectBatch`.
                    for &(stage_u8, idx_u8, _) in &deferred[..deferred_count] {
                        let stage_idx = usize::from(stage_u8);
                        let i = usize::from(idx_u8);
                        let buffers = &mut bindings[stage_idx];
                        let slot_idx = buffers.bindings[i].slot as usize;
                        let bounds = &buffers.buffers[slot_idx];
                        if bounds.range.count() == 1 {
                            let sub = bounds.range.get_sub_range(0);
                            let addr = sub.address();
                            let sz = sub.size();
                            if addr != PTE_UNMAPPED
                                && sz != 0
                                && !buffers.cached[slot_idx]
                                    .covers_single_range(cache_gen, addr, sz)
                                && phys_buf_cache.peek(addr, sz).is_none()
                            {
                                if let Some(found) = buffer_cache
                                    .find_buffer_arc(addr, sz)
                                    .filter(|b| b.fully_contains(addr, sz))
                                {
                                    buffers.cached[slot_idx]
                                        .seed_buf(&found, addr, sz, cache_gen, bound_kind);
                                }
                            }
                        }
                    }
                    for &(stage_idx, i) in &deferred_overflow {
                        let buffers = &mut bindings[stage_idx];
                        let slot_idx = buffers.bindings[i].slot as usize;
                        let bounds = &buffers.buffers[slot_idx];
                        if bounds.range.count() == 1 {
                            let sub = bounds.range.get_sub_range(0);
                            let addr = sub.address();
                            let sz = sub.size();
                            if addr != PTE_UNMAPPED
                                && sz != 0
                                && !buffers.cached[slot_idx]
                                    .covers_single_range(cache_gen, addr, sz)
                                && phys_buf_cache.peek(addr, sz).is_none()
                            {
                                if let Some(found) = buffer_cache
                                    .find_buffer_arc(addr, sz)
                                    .filter(|b| b.fully_contains(addr, sz))
                                {
                                    buffers.cached[slot_idx]
                                        .seed_buf(&found, addr, sz, cache_gen, bound_kind);
                                }
                            }
                        }
                    }
                    let mut batch = SyncBatch::default();
                    for (d_idx, &(stage_u8, idx_u8, _)) in
                        deferred[..deferred_count].iter().enumerate()
                    {
                        let stage_idx = usize::from(stage_u8);
                        let i = usize::from(idx_u8);
                        let buffers = &bindings[stage_idx];
                        let slot_idx = buffers.bindings[i].slot as usize;
                        let bounds = &buffers.buffers[slot_idx];
                        let is_write = is_storage && bounds.flags.contains(BufferUsageFlags::WRITE);
                        if is_write && bounds.range.count() != 1 {
                            continue;
                        }
                        let pending = buffers.cached[slot_idx].pending_sync(
                            &bounds.range,
                            Some(phys_buf_cache),
                            is_storage,
                            bound_kind,
                            cache_gen,
                            cur_seq,
                            cur_cpu_gen,
                            buffers.sync_limits[i],
                        );
                        if pending.is_some() && !is_write {
                            batched_mask |= 1u32 << d_idx;
                        }
                        batch.push(pending, bound_kind);
                    }
                    for &(stage_idx, i) in &deferred_overflow {
                        let buffers = &bindings[stage_idx];
                        let slot_idx = buffers.bindings[i].slot as usize;
                        let bounds = &buffers.buffers[slot_idx];
                        let is_write = is_storage && bounds.flags.contains(BufferUsageFlags::WRITE);
                        if is_write && bounds.range.count() != 1 {
                            continue;
                        }
                        let pending = buffers.cached[slot_idx].pending_sync(
                            &bounds.range,
                            Some(phys_buf_cache),
                            is_storage,
                            bound_kind,
                            cache_gen,
                            cur_seq,
                            cur_cpu_gen,
                            buffers.sync_limits[i],
                        );
                        batch.push(pending, bound_kind);
                    }
                    batch_ran = batch.synchronize();
                }

                for (d_idx, &(stage_u8, idx_u8, why)) in
                    deferred[..deferred_count].iter().enumerate()
                {
                    let stage_idx = usize::from(stage_u8);
                    let i = usize::from(idx_u8);
                    let buffers = &mut bindings[stage_idx];
                    let stage = BufferStage::from_graphics_stage_index(stage_idx);
                    let binding = buffers.bindings[i].binding;
                    let slot_idx = buffers.bindings[i].slot as usize;
                    let bounds = &buffers.buffers[slot_idx];
                    let is_write = is_storage && bounds.flags.contains(BufferUsageFlags::WRITE);
                    let sync_limit = buffers.sync_limits[i];
                    let fast_range = if !is_write
                        && (why == CachedSlot::P2_WHY_NON_GRAN
                            || why == CachedSlot::P2_WHY_DIRTY_RANGE)
                    {
                        if batch_ran && (batched_mask & (1u32 << d_idx)) != 0 {
                            buffers.cached[slot_idx].try_finish_batched_resident(
                                &bounds.range,
                                is_storage,
                                cache_gen,
                                cur_seq,
                                cur_cpu_gen,
                                sync_limit,
                            )
                        } else if !is_storage && !batch_ran {
                            buffers.cached[slot_idx].try_sync_single_resident_ubo(
                                &bounds.range,
                                cache_gen,
                                cur_seq,
                                cur_cpu_gen,
                                sync_limit,
                                why == CachedSlot::P2_WHY_DIRTY_RANGE,
                            )
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let range = fast_range.unwrap_or_else(|| {
                        buffers.cached[slot_idx].resolve_with_multi_and_recent(
                            &bounds.range,
                            buffer_cache,
                            phys_buf_cache,
                            Some(multi_buf_cache),
                            Some(recent_multi_bufs),
                            write_multi_buf_cache.as_deref_mut(),
                            stage,
                            is_write,
                            is_storage,
                            bound_kind,
                            cache_gen,
                            cur_seq,
                            cur_cpu_gen,
                            sync_limit,
                        )
                    });
                    if !is_storage {
                        buffers.cached[slot_idx].synced_ubo_fdg = cur_fdg_ubo;
                    }
                    buffers.cached[slot_idx].touch_used_frame(frame);
                    let key = (binding, range);
                    if buffers.last_bound_host[i] != key {
                        buffers.last_bound_host[i] = key;
                        ranges_buf.push(BufferAssignment::new(binding, range));
                    }
                }
                for &(stage_idx, i) in &deferred_overflow {
                    let buffers = &mut bindings[stage_idx];
                    let stage = BufferStage::from_graphics_stage_index(stage_idx);
                    let binding = buffers.bindings[i].binding;
                    let slot_idx = buffers.bindings[i].slot as usize;
                    let bounds = &buffers.buffers[slot_idx];
                    let is_write = is_storage && bounds.flags.contains(BufferUsageFlags::WRITE);
                    let sync_limit = buffers.sync_limits[i];
                    let range = buffers.cached[slot_idx].resolve_with_multi_and_recent(
                        &bounds.range,
                        buffer_cache,
                        phys_buf_cache,
                        Some(multi_buf_cache),
                        Some(recent_multi_bufs),
                        write_multi_buf_cache.as_deref_mut(),
                        stage,
                        is_write,
                        is_storage,
                        bound_kind,
                        cache_gen,
                        cur_seq,
                        cur_cpu_gen,
                        sync_limit,
                    );
                    if !is_storage {
                        buffers.cached[slot_idx].synced_ubo_fdg = cur_fdg_ubo;
                    }
                    buffers.cached[slot_idx].touch_used_frame(frame);
                    let key = (binding, range);
                    if buffers.last_bound_host[i] != key {
                        buffers.last_bound_host[i] = key;
                        ranges_buf.push(BufferAssignment::new(binding, range));
                    }
                }
            }
            if let Some(t) = t_p2 {
                if let Some(diag) = ubo_diag {
                    diag.ubo_bind_p2_ns += u64::try_from(t.elapsed().as_nanos()).unwrap_or(0);
                    diag.ubo_bind_p2_cnt += (deferred_count + deferred_overflow.len()) as u64;
                }
            }
        }
        if !is_storage {
            let mut m = visited_ubo_stages;
            while m != 0 {
                let stage_idx = m.trailing_zeros() as usize;
                m &= m - 1;
                if stage_idx < bindings.len() {
                    bindings[stage_idx].refresh_ubo_bloom_stamp(cache_gen, cur_seq, cur_fdg_ubo);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Internal: bind buffers (single stage)
    // -----------------------------------------------------------------------

    /// Collects changed compute buffer assignments into `ranges_buf`.
    ///
    /// When `seq_unchanged && fdg_unchanged`, only dirtied or volatile slots
    /// are inspected. When `seq_unchanged && !fdg_unchanged` (e.g., an
    /// unrelated graphics inline UBO bumped the global force-dirty generation
    /// on channel 0), each slot checks its own buffer's `force_dirty_gen` so
    /// untouched read-only and single-range writable slots skip `SyncBatch` and
    /// `resolve_with_multi_cache`.
    #[allow(clippy::too_many_arguments)]
    fn bind_buffers_single(
        ranges_buf: &mut Vec<BufferAssignment>,
        buffer_cache: &BufferCache,
        phys_buf_cache: &mut PhysBufCache,
        multi_buf_cache: &mut [Option<CachedMultiSlot>; MULTI_BUF_CACHE_LEN],
        recent_multi_bufs: &mut [Option<CachedMultiBuf>; RECENT_MULTI_BUFS],
        mut write_multi_buf_cache: Option<&mut WriteMultiBufCache>,
        buffers: &mut BuffersPerStage,
        is_storage: bool,
        cache_gen: u64,
        cur_seq: i32,
        seq_unchanged: bool,
        fdg_unchanged: bool,
        ubo_bloom_ctx: (Option<u64>, u64, u64),
    ) {
        ranges_buf.clear();
        if buffers.count == 0 {
            return;
        }
        let (ubo_dirty_bloom, prev_fdg_ubo, cur_fdg_ubo) = ubo_bloom_ctx;
        if !is_storage
            && seq_unchanged
            && !fdg_unchanged
            && (buffers.dirty_slots & buffers.active_slot_mask) == 0
            && buffers.all_active_synced_seq == cur_seq
            && buffers.all_active_synced_cache_gen == cache_gen
            && buffers.all_active_synced_fdg_ubo == prev_fdg_ubo
        {
            if let Some(bloom) = ubo_dirty_bloom {
                if (buffers.bound_ubo_uid_mask & bloom) == 0 {
                    buffers.all_active_synced_fdg_ubo = cur_fdg_ubo;
                    return;
                }
            }
        }
        let bound_kind = if is_storage {
            BOUND_KIND_SSBO
        } else {
            BOUND_KIND_UBO
        };
        let cur_cpu_gen = if is_storage {
            0
        } else {
            compact_cpu_gen(buffer_cache.guest_cpu_write_gen())
        };
        let dirty_mask = std::mem::take(&mut buffers.dirty_slots);
        let active_mask = if seq_unchanged && fdg_unchanged {
            dirty_mask | buffers.volatile_slots
        } else if !seq_unchanged
            || (buffers.buffers.len() > 32 && buffers.active_slot_mask == u32::MAX)
        {
            u32::MAX
        } else {
            // Only `fdg_ssbo`/`fdg_ubo` changed within the same sequence.
            // Keep dirty/volatile slots plus only active non-volatile slots
            // whose own backing buffer may have changed `force_dirty_gen` or
            // `granular_fdg` (using the lock-free UBO dirty-UID bloom when
            // available so untouched UBO slots skip without dereferencing
            // `Arc<Buffer>`).
            let mut mask = dirty_mask | buffers.volatile_slots;
            for i in 0..buffers.count {
                let slot_idx = buffers.bindings[i].slot as usize;
                if slot_idx < 32 && (mask & (1u32 << slot_idx)) != 0 {
                    continue;
                }
                let Some(bounds) = buffers.buffers.get(slot_idx) else {
                    continue;
                };
                if bounds.is_unmapped() {
                    continue;
                }
                let sync_limit = if is_storage {
                    u64::MAX
                } else {
                    buffers.sync_limits[i]
                };
                let slot = &mut buffers.cached[slot_idx];
                if !is_storage {
                    if let Some(bloom) = ubo_dirty_bloom {
                        if slot.cache_gen == cache_gen
                            && slot.last_addr != u64::MAX
                            && slot.sync_seq == cur_seq
                            && slot.synced_ubo_fdg == prev_fdg_ubo
                            && slot.last_sync_size >= slot.last_size.min(sync_limit)
                            && slot.cached_buf_uid != 0
                            && ((1u64 << (slot.cached_buf_uid & 63)) & bloom) == 0
                        {
                            slot.synced_ubo_fdg = cur_fdg_ubo;
                            continue;
                        }
                    }
                }
                let slot_clean = slot.cache_gen == cache_gen
                    && slot.last_addr != u64::MAX
                    && slot.sync_seq == cur_seq
                    && slot.last_sync_size >= slot.last_size.min(sync_limit)
                    && slot.bufs[0].as_ref().is_some_and(|buf| {
                        !buf.has_pending_virtual_writes_fast()
                            && buf.force_dirty_gen() == slot.force_dirty_gen
                            && buf.granular_fdg() == slot.granular_fdg
                    });
                if slot_clean {
                    if !is_storage {
                        slot.synced_ubo_fdg = cur_fdg_ubo;
                    }
                } else if slot_idx < 32 {
                    mask |= 1u32 << slot_idx;
                }
            }
            mask
        };
        if (active_mask & buffers.active_slot_mask) == 0 {
            if !is_storage {
                buffers.refresh_ubo_bloom_stamp(cache_gen, cur_seq, cur_fdg_ubo);
            }
            return;
        }

        let frame = buffer_cache.frame_number();
        let mut deferred = [0u8; 32];
        let mut deferred_count = 0usize;
        let mut deferred_overflow: Vec<usize> = Vec::new();

        // Pass 1: resolve clean read-only slots and unchanged writable SSBOs
        // directly without running `SyncBatch` or `resolve_with_multi_cache`.
        for i in 0..buffers.count {
            let binding_info = &buffers.bindings[i];
            let slot_idx = binding_info.slot as usize;
            if slot_idx < 32 && (active_mask & (1u32 << slot_idx)) == 0 {
                continue;
            }
            if slot_idx >= buffers.buffers.len() {
                continue;
            }
            let bounds = &buffers.buffers[slot_idx];
            if bounds.is_unmapped() {
                continue;
            }

            let is_write = is_storage && bounds.flags.contains(BufferUsageFlags::WRITE);
            let is_slot_dirty = slot_idx >= 32 || (dirty_mask & (1u32 << slot_idx)) != 0;
            if is_write {
                if bounds.range.count() == 1 {
                    let sub = bounds.range.get_sub_range(0);
                    let pa = sub.address();
                    let sz = sub.size();
                    if pa != PTE_UNMAPPED && sz != 0 {
                        let same_backing =
                            buffers.cached[slot_idx].covers_single_range(cache_gen, pa, sz);
                        let mut covered = same_backing;
                        if !covered
                            && buffers.cached[slot_idx].cache_gen == cache_gen
                            && buffers.cached[slot_idx].promote_matching(pa, sz)
                        {
                            covered = true;
                        }
                        if !covered {
                            if let Some(buf) = phys_buf_cache.find(pa, sz) {
                                buffers.cached[slot_idx]
                                    .seed_buf(buf, pa, sz, cache_gen, bound_kind);
                                covered =
                                    buffers.cached[slot_idx].covers_single_range(cache_gen, pa, sz);
                            }
                        }
                        if covered {
                            let same_binding_bound = !is_slot_dirty
                                && buffers.last_bound_host[i].0 == binding_info.binding
                                && buffers.last_bound_host[i].1 != BufferRange::EMPTY;
                            let slot_fdg = buffers.cached[slot_idx].force_dirty_gen;
                            let slot_gfdg = buffers.cached[slot_idx].granular_fdg;
                            let whole_clean_tried_seq =
                                buffers.cached[slot_idx].whole_clean_tried_seq;
                            let fast_result = if let Some(ref buf) =
                                buffers.cached[slot_idx].bufs[0]
                            {
                                buf.mark_bound_kind(bound_kind);
                                // Sample buffer generations BEFORE checking dirty state
                                // (see `Buffer::publish_force_dirty`).
                                let cur_fdg = buf.force_dirty_gen();
                                let cur_gfdg = buf.granular_fdg();
                                let no_vdeps = !buf.has_pending_virtual_writes_fast();
                                let fast_whole_clean = no_vdeps && buf.is_whole_buffer_clean_fast();
                                let clean_skip_sync = no_vdeps
                                    && (fast_whole_clean
                                        || (seq_unchanged
                                            && same_binding_bound
                                            && cur_gfdg == slot_gfdg
                                            && (fdg_unchanged || cur_fdg == slot_fdg)));
                                let mut defer_dirty_write = false;
                                let mut did_full_sync = false;
                                if !clean_skip_sync {
                                    let tracking_clean = no_vdeps
                                        && (buf.is_range_granular_clean_fast(pa, sz)
                                            || buf.is_non_granular_clean_fast()
                                            || !buf.has_tracked_writes_for_seq(pa, sz, cur_seq));
                                    if tracking_clean {
                                        if buf.has_dirty() {
                                            buf.sync_inline_dirty_only(pa, sz);
                                        }
                                    } else if buffers.count > 1 {
                                        // Defer non-clean writable compute SSBOs
                                        // to Pass 2 so multiple dirty buffers
                                        // coalesce OS mprotect reprotects in one
                                        // `SyncBatch`.
                                        defer_dirty_write = true;
                                    } else {
                                        did_full_sync = true;
                                        buf.copy_from_dependant_virtual_buffers();
                                        buf.synchronize_memory_exact(pa, sz);
                                    }
                                }
                                if defer_dirty_write {
                                    None
                                } else {
                                    buf.signal_modified(pa, sz, BufferStage::Compute);
                                    // Re-sample generations AFTER any sync and BEFORE
                                    // `try_mark_whole_clean_for_seq` so a concurrent CPU write
                                    // arriving after the clean check is never swallowed.
                                    let (post_fdg, post_gfdg) = if clean_skip_sync {
                                        (cur_fdg, cur_gfdg)
                                    } else {
                                        (buf.force_dirty_gen(), buf.granular_fdg())
                                    };
                                    let tried_arm = no_vdeps
                                        && !fast_whole_clean
                                        && cur_seq != i32::MIN
                                        && buf.size() <= MAX_WHOLE_BUF_CLEAN_SCAN_BYTES
                                        && (whole_clean_tried_seq != cur_seq || did_full_sync);
                                    let armed_whole_clean = if tried_arm {
                                        buf.try_mark_whole_clean_for_seq(
                                            cur_seq,
                                            MAX_WHOLE_BUF_CLEAN_SCAN_BYTES,
                                        )
                                    } else {
                                        false
                                    };
                                    let new_range = if same_binding_bound {
                                        None
                                    } else {
                                        Some(buf.get_range_aligned(pa, sz, true))
                                    };
                                    Some((
                                        post_fdg,
                                        post_gfdg,
                                        new_range,
                                        tried_arm,
                                        armed_whole_clean,
                                    ))
                                }
                            } else {
                                None
                            };
                            if let Some((
                                post_fdg,
                                post_gfdg,
                                new_range,
                                tried_arm,
                                armed_whole_clean,
                            )) = fast_result
                            {
                                if let Some(range) = new_range {
                                    let key = (binding_info.binding, range);
                                    if buffers.last_bound_host[i] != key {
                                        buffers.last_bound_host[i] = key;
                                        ranges_buf.push(BufferAssignment::new(
                                            binding_info.binding,
                                            range,
                                        ));
                                        buffers.cached[slot_idx].invalidate_range();
                                    }
                                    // Preserve `buf_clean_seq` on a same-backing shifting
                                    // writable SSBO ONLY when neither `force_dirty_gen` nor
                                    // `granular_fdg` changed (W21.28 soundness invariant).
                                    if !same_backing
                                        || post_fdg != slot_fdg
                                        || post_gfdg != slot_gfdg
                                    {
                                        buffers.cached[slot_idx].buf_clean_seq = i32::MIN;
                                    }
                                    buffers.cached[slot_idx].last_multi = None;
                                }
                                if armed_whole_clean {
                                    buffers.cached[slot_idx].buf_clean_seq = cur_seq;
                                }
                                if tried_arm {
                                    buffers.cached[slot_idx].whole_clean_tried_seq = cur_seq;
                                }
                                buffers.cached[slot_idx].force_dirty_gen = post_fdg;
                                buffers.cached[slot_idx].granular_fdg = post_gfdg;
                                buffers.cached[slot_idx].touch_used_frame(frame);
                                continue;
                            }
                        }
                    }
                }
            } else {
                let sync_limit = if is_storage {
                    u64::MAX
                } else {
                    buffers.sync_limits[i]
                };
                let slot = &mut buffers.cached[slot_idx];
                if !is_slot_dirty {
                    if seq_unchanged {
                        if !is_storage {
                            if let Some(bloom) = ubo_dirty_bloom {
                                if slot.cache_gen == cache_gen
                                    && slot.last_addr != u64::MAX
                                    && slot.sync_seq == cur_seq
                                    && slot.synced_ubo_fdg == prev_fdg_ubo
                                    && slot.last_sync_size >= slot.last_size.min(sync_limit)
                                    && slot.cached_buf_uid != 0
                                    && ((1u64 << (slot.cached_buf_uid & 63)) & bloom) == 0
                                {
                                    slot.synced_ubo_fdg = cur_fdg_ubo;
                                    slot.touch_used_frame(frame);
                                    continue;
                                }
                            }
                        }
                        if slot.is_unchanged(cache_gen, cur_seq, sync_limit) {
                            if !is_storage {
                                slot.synced_ubo_fdg = cur_fdg_ubo;
                            }
                            slot.touch_used_frame(frame);
                            continue;
                        }
                    }
                    // When `cur_seq` ticked due to interleaved graphics draws,
                    // stay on Pass 1 if the cached backing buffer (or bound
                    // sub-range) is lock-free clean with no pending inline dirties.
                    if slot.cache_gen == cache_gen
                        && slot.last_addr != u64::MAX
                        && slot.last_sync_size >= slot.last_size.min(sync_limit)
                    {
                        let last_addr = slot.last_addr;
                        let sync_sz = slot.last_size.min(sync_limit);
                        let refreshed = slot.bufs[0].as_ref().and_then(|buf| {
                            if buf.has_pending_virtual_writes_fast() {
                                return None;
                            }
                            let whole = buf.is_whole_buffer_clean_fast();
                            let range_clean = whole
                                || (!buf.has_dirty()
                                    && (buf.is_range_granular_clean_fast(last_addr, sync_sz)
                                        || !buf.has_tracked_writes_for_seq(
                                            last_addr, sync_sz, cur_seq,
                                        )));
                            range_clean.then(|| (buf.force_dirty_gen(), buf.granular_fdg(), whole))
                        });
                        if let Some((fdg, gfdg, whole)) = refreshed {
                            slot.sync_seq = cur_seq;
                            if whole && cur_seq != i32::MIN {
                                slot.buf_clean_seq = cur_seq;
                            } else if slot.buf_clean_seq == cur_seq {
                                slot.buf_clean_seq = i32::MIN;
                            }
                            slot.force_dirty_gen = fdg;
                            slot.granular_fdg = gfdg;
                            if !is_storage {
                                slot.synced_ubo_fdg = cur_fdg_ubo;
                            }
                            slot.touch_used_frame(frame);
                            continue;
                        }
                    }
                }
                if let Some(range) = slot.try_resolve_clean(
                    &bounds.range,
                    phys_buf_cache,
                    false,
                    is_storage,
                    bound_kind,
                    cache_gen,
                    cur_seq,
                    cur_cpu_gen,
                    sync_limit,
                ) {
                    if !is_storage {
                        slot.synced_ubo_fdg = cur_fdg_ubo;
                    }
                    slot.touch_used_frame(frame);
                    let key = (binding_info.binding, range);
                    if buffers.last_bound_host[i] != key {
                        buffers.last_bound_host[i] = key;
                        ranges_buf.push(BufferAssignment::new(binding_info.binding, range));
                    }
                    continue;
                }
            }

            if deferred_count < deferred.len() && u8::try_from(i).is_ok() {
                deferred[deferred_count] = i as u8;
                deferred_count += 1;
            } else {
                deferred_overflow.push(i);
            }
        }

        // Pass 2: batch-synchronize only when multiple slots deferred, then
        // resolve all deferred slots.
        let total_deferred = deferred_count + deferred_overflow.len();
        if total_deferred != 0 {
            if total_deferred > 1 {
                for &idx_u8 in &deferred[..deferred_count] {
                    let i = usize::from(idx_u8);
                    let slot_idx = buffers.bindings[i].slot as usize;
                    let bounds = &buffers.buffers[slot_idx];
                    if bounds.range.count() == 1 {
                        let sub = bounds.range.get_sub_range(0);
                        let addr = sub.address();
                        let sz = sub.size();
                        if addr != PTE_UNMAPPED
                            && sz != 0
                            && !buffers.cached[slot_idx].covers_single_range(cache_gen, addr, sz)
                            && phys_buf_cache.peek(addr, sz).is_none()
                        {
                            if let Some(found) = buffer_cache
                                .find_buffer_arc(addr, sz)
                                .filter(|b| b.fully_contains(addr, sz))
                            {
                                buffers.cached[slot_idx]
                                    .seed_buf(&found, addr, sz, cache_gen, bound_kind);
                            }
                        }
                    }
                }
                for &i in &deferred_overflow {
                    let slot_idx = buffers.bindings[i].slot as usize;
                    let bounds = &buffers.buffers[slot_idx];
                    if bounds.range.count() == 1 {
                        let sub = bounds.range.get_sub_range(0);
                        let addr = sub.address();
                        let sz = sub.size();
                        if addr != PTE_UNMAPPED
                            && sz != 0
                            && !buffers.cached[slot_idx].covers_single_range(cache_gen, addr, sz)
                            && phys_buf_cache.peek(addr, sz).is_none()
                        {
                            if let Some(found) = buffer_cache
                                .find_buffer_arc(addr, sz)
                                .filter(|b| b.fully_contains(addr, sz))
                            {
                                buffers.cached[slot_idx]
                                    .seed_buf(&found, addr, sz, cache_gen, bound_kind);
                            }
                        }
                    }
                }
                let mut batch = SyncBatch::default();
                for &idx_u8 in &deferred[..deferred_count] {
                    let i = usize::from(idx_u8);
                    let slot_idx = buffers.bindings[i].slot as usize;
                    let bounds = &buffers.buffers[slot_idx];
                    if is_storage
                        && bounds.flags.contains(BufferUsageFlags::WRITE)
                        && bounds.range.count() != 1
                    {
                        continue;
                    }
                    let sync_limit = if is_storage {
                        u64::MAX
                    } else {
                        buffers.sync_limits[i]
                    };
                    let pending = buffers.cached[slot_idx].pending_sync(
                        &bounds.range,
                        Some(phys_buf_cache),
                        is_storage,
                        bound_kind,
                        cache_gen,
                        cur_seq,
                        cur_cpu_gen,
                        sync_limit,
                    );
                    batch.push(pending, bound_kind);
                }
                for &i in &deferred_overflow {
                    let slot_idx = buffers.bindings[i].slot as usize;
                    let bounds = &buffers.buffers[slot_idx];
                    if is_storage
                        && bounds.flags.contains(BufferUsageFlags::WRITE)
                        && bounds.range.count() != 1
                    {
                        continue;
                    }
                    let sync_limit = if is_storage {
                        u64::MAX
                    } else {
                        buffers.sync_limits[i]
                    };
                    let pending = buffers.cached[slot_idx].pending_sync(
                        &bounds.range,
                        Some(phys_buf_cache),
                        is_storage,
                        bound_kind,
                        cache_gen,
                        cur_seq,
                        cur_cpu_gen,
                        sync_limit,
                    );
                    batch.push(pending, bound_kind);
                }
                let _ = batch.synchronize();
            }

            for &idx_u8 in &deferred[..deferred_count] {
                let i = usize::from(idx_u8);
                let binding_info = &buffers.bindings[i];
                let slot_idx = binding_info.slot as usize;
                let bounds = &buffers.buffers[slot_idx];
                let is_write = is_storage && bounds.flags.contains(BufferUsageFlags::WRITE);
                let sync_limit = if is_storage {
                    u64::MAX
                } else {
                    buffers.sync_limits[i]
                };
                let slot = &mut buffers.cached[slot_idx];
                let range = slot.resolve_with_multi_and_recent(
                    &bounds.range,
                    buffer_cache,
                    phys_buf_cache,
                    Some(multi_buf_cache),
                    Some(recent_multi_bufs),
                    write_multi_buf_cache.as_deref_mut(),
                    BufferStage::Compute,
                    is_write,
                    is_storage,
                    bound_kind,
                    cache_gen,
                    cur_seq,
                    cur_cpu_gen,
                    sync_limit,
                );
                if !is_storage {
                    slot.synced_ubo_fdg = cur_fdg_ubo;
                }
                slot.touch_used_frame(frame);

                let key = (binding_info.binding, range);
                if buffers.last_bound_host[i] != key {
                    buffers.last_bound_host[i] = key;
                    ranges_buf.push(BufferAssignment::new(binding_info.binding, range));
                }
            }
            for &i in &deferred_overflow {
                let binding_info = &buffers.bindings[i];
                let slot_idx = binding_info.slot as usize;
                let bounds = &buffers.buffers[slot_idx];
                let is_write = is_storage && bounds.flags.contains(BufferUsageFlags::WRITE);
                let sync_limit = if is_storage {
                    u64::MAX
                } else {
                    buffers.sync_limits[i]
                };
                let slot = &mut buffers.cached[slot_idx];
                let range = slot.resolve_with_multi_and_recent(
                    &bounds.range,
                    buffer_cache,
                    phys_buf_cache,
                    Some(multi_buf_cache),
                    Some(recent_multi_bufs),
                    write_multi_buf_cache.as_deref_mut(),
                    BufferStage::Compute,
                    is_write,
                    is_storage,
                    bound_kind,
                    cache_gen,
                    cur_seq,
                    cur_cpu_gen,
                    sync_limit,
                );
                if !is_storage {
                    slot.synced_ubo_fdg = cur_fdg_ubo;
                }
                slot.touch_used_frame(frame);

                let key = (binding_info.binding, range);
                if buffers.last_bound_host[i] != key {
                    buffers.last_bound_host[i] = key;
                    ranges_buf.push(BufferAssignment::new(binding_info.binding, range));
                }
            }
        }
        if !is_storage {
            buffers.refresh_ubo_bloom_stamp(cache_gen, cur_seq, cur_fdg_ubo);
        }
    }

    // -----------------------------------------------------------------------
    // Internal: update (sync only, no rebind)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn update_buffers(
        buffer_cache: &BufferCache,
        multi_buf_cache: &mut [Option<CachedMultiSlot>; MULTI_BUF_CACHE_LEN],
        bindings: &mut [BuffersPerStage],
        nonempty_stages: u8,
        bound_kind: u8,
        cache_gen: u64,
        cur_seq: i32,
        skip_unchanged: bool,
        ubo_bloom_ctx: (Option<u64>, u64, u64),
    ) {
        let is_ubo = bound_kind == BOUND_KIND_UBO;
        let cur_cpu_gen = if is_ubo {
            compact_cpu_gen(buffer_cache.guest_cpu_write_gen())
        } else {
            0
        };
        let (ubo_dirty_bloom, prev_fdg_ubo, cur_fdg_ubo) = ubo_bloom_ctx;
        let mut active_stages = nonempty_stages;
        if is_ubo && skip_unchanged {
            if let Some(bloom) = ubo_dirty_bloom {
                let mut m = active_stages;
                while m != 0 {
                    let stage_idx = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let Some(buffers) = bindings.get_mut(stage_idx) else {
                        break;
                    };
                    if (buffers.dirty_slots & buffers.active_slot_mask) == 0
                        && buffers.all_active_synced_seq == cur_seq
                        && buffers.all_active_synced_cache_gen == cache_gen
                        && buffers.all_active_synced_fdg_ubo == prev_fdg_ubo
                        && (buffers.bound_ubo_uid_mask & bloom) == 0
                    {
                        buffers.all_active_synced_fdg_ubo = cur_fdg_ubo;
                        active_stages &= !(1u8 << stage_idx);
                    }
                }
            }
        }
        if active_stages == 0 {
            return;
        }
        let mut batch = SyncBatch::default();
        let mut any_changed = false;
        let mut mask = active_stages;
        while mask != 0 {
            let stage_idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let Some(buffers) = bindings.get(stage_idx) else {
                break;
            };
            for (i, binding_info) in buffers.bindings[..buffers.count].iter().enumerate() {
                let slot_idx = binding_info.slot as usize;
                let Some(bounds) = buffers.buffers.get(slot_idx) else {
                    continue;
                };
                if bounds.is_unmapped() {
                    continue;
                }
                let sync_limit = buffers.sync_limits[i];
                if skip_unchanged {
                    let slot = &buffers.cached[slot_idx];
                    if is_ubo {
                        if let Some(bloom) = ubo_dirty_bloom {
                            if slot.cache_gen == cache_gen
                                && slot.last_addr != u64::MAX
                                && slot.sync_seq == cur_seq
                                && slot.synced_ubo_fdg == prev_fdg_ubo
                                && slot.last_sync_size >= slot.last_size.min(sync_limit)
                                && slot.cached_buf_uid != 0
                                && ((1u64 << (slot.cached_buf_uid & 63)) & bloom) == 0
                            {
                                continue;
                            }
                        }
                    }
                    if slot.is_unchanged(cache_gen, cur_seq, sync_limit) {
                        continue;
                    }
                }
                any_changed = true;
                // Binding kinds were noted when the slots were resolved.
                let pending = buffers.cached[slot_idx].pending_sync(
                    &bounds.range,
                    None,
                    false,
                    bound_kind,
                    cache_gen,
                    cur_seq,
                    cur_cpu_gen,
                    sync_limit,
                );
                batch.push(pending, bound_kind);
            }
        }
        if !any_changed {
            if is_ubo {
                let mut m = active_stages;
                while m != 0 {
                    let stage_idx = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if let Some(buffers) = bindings.get_mut(stage_idx) {
                        for i in 0..buffers.count {
                            let slot_idx = buffers.bindings[i].slot as usize;
                            if slot_idx < buffers.cached.len() {
                                buffers.cached[slot_idx].synced_ubo_fdg = cur_fdg_ubo;
                            }
                        }
                        buffers.refresh_ubo_bloom_stamp(cache_gen, cur_seq, cur_fdg_ubo);
                    }
                }
            }
            return;
        }
        let _ = batch.synchronize();

        let frame = buffer_cache.frame_number();
        let mut mask = active_stages;
        while mask != 0 {
            let stage_idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if stage_idx >= bindings.len() {
                break;
            }
            let buffers = &mut bindings[stage_idx];
            for i in 0..buffers.count {
                let slot_idx = buffers.bindings[i].slot as usize;
                if slot_idx >= buffers.buffers.len() {
                    continue;
                }
                let bounds = &buffers.buffers[slot_idx];
                if bounds.is_unmapped() {
                    continue;
                }
                let sync_limit = buffers.sync_limits[i];
                if skip_unchanged {
                    let slot = &mut buffers.cached[slot_idx];
                    if is_ubo {
                        if let Some(bloom) = ubo_dirty_bloom {
                            if slot.cache_gen == cache_gen
                                && slot.last_addr != u64::MAX
                                && slot.sync_seq == cur_seq
                                && slot.synced_ubo_fdg == prev_fdg_ubo
                                && slot.last_sync_size >= slot.last_size.min(sync_limit)
                                && slot.cached_buf_uid != 0
                                && ((1u64 << (slot.cached_buf_uid & 63)) & bloom) == 0
                            {
                                slot.synced_ubo_fdg = cur_fdg_ubo;
                                continue;
                            }
                        }
                    }
                    if slot.is_unchanged(cache_gen, cur_seq, sync_limit) {
                        if is_ubo {
                            slot.synced_ubo_fdg = cur_fdg_ubo;
                        }
                        continue;
                    }
                }
                buffers.cached[slot_idx].sync_only_with_multi_cache(
                    &bounds.range,
                    buffer_cache,
                    Some(multi_buf_cache),
                    bound_kind,
                    cache_gen,
                    cur_seq,
                    cur_cpu_gen,
                    sync_limit,
                );
                if is_ubo {
                    buffers.cached[slot_idx].synced_ubo_fdg = cur_fdg_ubo;
                }
                buffers.cached[slot_idx].touch_used_frame(frame);
            }
            if is_ubo {
                buffers.refresh_ubo_bloom_stamp(cache_gen, cur_seq, cur_fdg_ubo);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Buffer texture bindings
    // -----------------------------------------------------------------------

    /// Queue a buffer texture binding whose `apply_storage` callback attaches
    /// the resolved [`BufferRange`] to the host buffer texture on commit.
    pub fn set_buffer_texture_storage(
        &mut self,
        buffer_cache: &mut BufferCache,
        stage: ShaderStage,
        range: MultiRange,
        binding_info: TextureBindingInfo,
        is_image: bool,
        apply_storage: BufferStorageSetter,
    ) {
        buffer_cache.create_buffer_from_range(&range, BufferStage::from_u8(stage as u8));

        self.buffer_textures.push(BufferTextureBinding::new(
            stage,
            apply_storage,
            range,
            binding_info,
            is_image,
        ));
    }

    /// Queue a buffer texture array element storage binding.
    pub fn set_buffer_texture_array_storage(
        &mut self,
        buffer_cache: &mut BufferCache,
        stage: ShaderStage,
        range: MultiRange,
        binding_info: TextureBindingInfo,
        index: i32,
        apply_storage: BufferStorageSetter,
    ) {
        buffer_cache.create_buffer_from_range(&range, BufferStage::from_u8(stage as u8));

        self.buffer_texture_arrays
            .push(BufferTextureArrayBinding::new(
                (),
                apply_storage,
                range,
                binding_info,
                index,
            ));
    }

    /// Queue a buffer image array element storage binding.
    pub fn set_buffer_image_array_storage(
        &mut self,
        buffer_cache: &mut BufferCache,
        stage: ShaderStage,
        range: MultiRange,
        binding_info: TextureBindingInfo,
        index: i32,
        apply_storage: BufferStorageSetter,
    ) {
        buffer_cache.create_buffer_from_range(&range, BufferStage::from_u8(stage as u8));

        self.buffer_image_arrays
            .push(BufferTextureArrayBinding::new(
                (),
                apply_storage,
                range,
                binding_info,
                index,
            ));
    }

    fn commit_buffer_texture_bindings(&mut self, buffer_cache: &BufferCache) {
        for binding in self.buffer_textures.drain(..) {
            let is_store = binding
                .binding_info
                .flags
                .contains(TextureUsageFlags::IMAGE_STORE);

            let range = buffer_cache.get_buffer_range_for_tbo(
                &binding.range,
                BufferStage::from_u8(binding.stage as u8),
                is_store,
            );

            (binding.texture)(range);
        }

        for binding in self.buffer_texture_arrays.drain(..) {
            let range =
                buffer_cache.get_buffer_range_for_tbo(&binding.range, BufferStage::None, false);
            (binding.texture)(range);
        }

        for binding in self.buffer_image_arrays.drain(..) {
            let is_store = binding
                .binding_info
                .flags
                .contains(TextureUsageFlags::IMAGE_STORE);
            let range =
                buffer_cache.get_buffer_range_for_tbo(&binding.range, BufferStage::None, is_store);
            (binding.texture)(range);
        }
    }

    // -----------------------------------------------------------------------
    // Rebind
    // -----------------------------------------------------------------------

    /// Force all bindings to be rebound on the next commit (full channel reset).
    pub fn rebind(&mut self) {
        self.channel_rebind_gen = self.channel_rebind_gen.wrapping_add(1);
        for slot_gen in &mut self.cp_uniform_slot_gen {
            *slot_gen = slot_gen.wrapping_add(1);
        }
        for stage_gens in &mut self.graphics_ubo_slot_gen {
            for slot_gen in stage_gens {
                *slot_gen = slot_gen.wrapping_add(1);
            }
        }
        self.rebind_compute = true;
        self.cp_storage_live_binding_mask = 0;
        self.cp_uniform_live_binding_mask = 0;
        self.rebind_host_buffers();
    }

    /// Force host `VkBuffer` bindings and descriptor-layout caches to be
    /// re-emitted on the next commit WITHOUT bumping guest VA->PA UBO slot
    /// generations (`channel_rebind_gen`, `graphics_ubo_slot_gen`,
    /// `cp_uniform_slot_gen`) and WITHOUT blindly clearing compute
    /// `last_bound_host` (compute re-resolves every slot on `cache_gen` change
    /// and emits a host rebind only when the monotonic `BufferHandle` or offset
    /// actually changed), used by [`Self::check_cache_generation`].
    fn rebind_host_buffers(&mut self) {
        self.rebind = true;
        self.rebind_gen = self.rebind_gen.wrapping_add(1);
        self.last_graphics_program = None;
        self.set_graphics_sizes = None;
        self.last_gp_buf_layout_hash = (0, 0);
        for stage in &mut self.gp_storage_buffers {
            stage.stage_layout_hash = STAGE_LAYOUT_HASH_UNKNOWN;
        }
        for stage in &mut self.gp_uniform_buffers {
            stage.stage_layout_hash = STAGE_LAYOUT_HASH_UNKNOWN;
        }
        self.last_compute_program = None;
        self.last_compute_sizes = None;
        self.last_cp_buf_layout_hash = (0, 0);
        self.pending_cp_restore_gfx = false;
        self.pending_cp_clobber_storage.clear();
        self.pending_cp_clobber_uniform.clear();
    }

    /// Returns the currently programmed physical index-buffer range.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn index_buffer_range(&self) -> MultiRange {
        if let Some((ref entry, rel_off, direct_take)) = self.ib_direct_multi {
            return slice_multi_range_trimmed(
                &entry.range,
                entry.mapped_size,
                rel_off,
                direct_take,
            );
        }
        self.index_buffer.range.clone()
    }

    /// Returns the physical memory range that was last asked for as vertex buffer
    /// `index`. The one bound on the host may extend past its end.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn vertex_buffer_range(&self, index: usize) -> MultiRange {
        let covering = &self.vertex_buffers_covering[index];
        if covering.verified_size == 0 {
            return self.vertex_buffers[index].range.clone();
        }
        let (_, size, ..) = self.last_vb_va[index];
        MultiRange::single(covering.pa, size)
    }
}

impl Default for BufferManager {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_buffer_manager_defaults() {
        let bm = BufferManager::new();
        assert!(!bm.has_unaligned_storage_buffers());
        assert!(!bm.has_transform_feedback_outputs);
        assert_eq!(bm.vertex_buffers.len(), constants::TOTAL_VERTEX_BUFFERS);
        assert_eq!(
            bm.transform_feedback_buffers.len(),
            constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS
        );
    }

    #[test]
    fn uniform_buffer_masks_empty() {
        let bm = BufferManager::new();
        assert_eq!(bm.get_compute_uniform_buffer_use_mask(), 0);
        for stage in 0..constants::SHADER_STAGES {
            assert_eq!(bm.get_graphics_uniform_buffer_use_mask(stage), 0);
        }
    }

    #[test]
    fn compute_uniform_buffer_generation_tells_about_other_bounds() {
        let (mut bm, mut cache, mm) = make_geometry();
        let graphics = bm.graphics_uniform_buffer_generation();
        let mut last = bm.compute_uniform_buffer_generation();
        let mut is_advanced_by = |bm: &mut BufferManager, index, gpu_va, size| {
            bm.set_compute_uniform_buffer(&mut cache, &mm, index, gpu_va, size);
            let before = std::mem::replace(&mut last, bm.compute_uniform_buffer_generation());
            last != before
        };

        // Nothing was bound there anyway.
        assert!(!is_advanced_by(&mut bm, 0, 0, 0));
        for (index, gpu_va, size) in [
            (0, GEOMETRY_VA, 0x100),
            (1, GEOMETRY_VA, 0x100),
            (0, GEOMETRY_VA + 0x100, 0x100),
            (0, GEOMETRY_VA + 0x100, 0x200),
            (0, 0, 0),
        ] {
            assert!(is_advanced_by(&mut bm, index, gpu_va, size));
            assert!(!is_advanced_by(&mut bm, index, gpu_va, size));
        }

        // The same address is somewhere else now, unlike the other one.
        assert!(is_advanced_by(&mut bm, 0, GEOMETRY_VA + 0x1000, 0x100));
        mm.map(
            0x20000,
            GEOMETRY_VA + 0x1000,
            0x1000,
            crate::memory::PteKind::Pitch,
        );
        assert!(is_advanced_by(&mut bm, 0, GEOMETRY_VA + 0x1000, 0x100));
        assert!(!is_advanced_by(&mut bm, 1, GEOMETRY_VA, 0x100));
        assert_eq!(bm.graphics_uniform_buffer_generation(), graphics);
    }

    #[test]
    fn set_compute_buffer_bindings_updates_count() {
        let mut bm = BufferManager::new();
        let descriptors = vec![
            BufferDescriptor::new(0, 0, 0),
            BufferDescriptor::new(0, 1, 1),
        ];
        let bindings = CachedShaderBindings {
            texture_bindings: vec![vec![]],
            image_bindings: vec![vec![]],
            storage_buffer_bindings: vec![descriptors],
            constant_buffer_bindings: vec![vec![]],
            texture_counts: vec![0],
            max_texture_binding: -1,
            max_image_binding: -1,
        };

        bm.set_compute_buffer_bindings(&bindings);
        assert_eq!(bm.cp_storage_buffers.count, 2);
        assert_eq!(bm.cp_uniform_buffers.count, 0);
    }

    #[test]
    fn set_graphics_buffer_bindings_marks_dirty() {
        let mut bm = BufferManager::new();

        assert!(!bm.gp_storage_buffers_dirty);
        assert!(!bm.gp_uniform_buffers_dirty);

        let mut storage = Vec::with_capacity(constants::SHADER_STAGES);
        let mut uniform = Vec::with_capacity(constants::SHADER_STAGES);
        for _ in 0..constants::SHADER_STAGES {
            storage.push(vec![BufferDescriptor::new(0, 0, 0)]);
            uniform.push(vec![BufferDescriptor::new(0, 1, 0)]);
        }

        let bindings = CachedShaderBindings {
            texture_bindings: vec![],
            image_bindings: vec![],
            constant_buffer_bindings: uniform,
            storage_buffer_bindings: storage,
            texture_counts: vec![],
            max_texture_binding: -1,
            max_image_binding: -1,
        };

        bm.set_graphics_buffer_bindings(&bindings);
        assert!(bm.gp_storage_buffers_dirty);
        assert!(bm.gp_uniform_buffers_dirty);

        // Identical bindings should not re-dirty already-matched stages.
        bm.gp_storage_buffers_dirty = false;
        bm.gp_uniform_buffers_dirty = false;
        bm.set_graphics_buffer_bindings(&bindings);
        assert!(!bm.gp_storage_buffers_dirty);
        assert!(!bm.gp_uniform_buffers_dirty);
    }

    #[test]
    fn rebind_sets_flag() {
        let mut bm = BufferManager::new();
        assert!(!bm.rebind);
        bm.rebind();
        assert!(bm.rebind);
    }

    #[test]
    fn host_binding_set_tracks_large_bindings() {
        let assign = |binding| BufferAssignment::new(binding, BufferRange::EMPTY);
        let set = HostBindingSet::from_assignments(&[assign(0), assign(65), assign(255)]);
        assert!(set.contains(0) && set.contains(65) && set.contains(255));
        assert!(!set.contains(1) && !set.contains(-1) && !set.contains(256));

        // Bindings past the bitmask are only known to be possibly set.
        let set = HostBindingSet::from_assignments(&[assign(300)]);
        assert!(set.contains(300) && set.contains(301));
        assert!(!set.contains(44));

        // Unused bindings are not part of the set.
        let set = HostBindingSet::from_bindings([-1, 7]);
        assert!(set.contains(7));
        assert!(!set.contains(-1) && !set.contains(300));
    }

    #[test]
    fn forget_host_bindings_dirties_only_overwritten_slots() {
        let mut stage = BuffersPerStage::new(4);
        stage.set_bindings(&[
            BufferDescriptor::new(0, 10, 2),
            BufferDescriptor::new(0, 11, 3),
        ]);
        let descriptors = [stage.bindings[0], stage.bindings[1]];
        for (host, descriptor) in stage.last_bound_host.iter_mut().zip(&descriptors) {
            *host = (descriptor.binding, BufferRange::EMPTY);
        }
        stage.dirty_slots = 0;

        let other = BufferAssignment::new(descriptors[1].binding, BufferRange::EMPTY);
        assert!(stage.forget_host_bindings(&HostBindingSet::from_assignments(&[other])));
        assert_eq!(stage.dirty_slots, 1 << descriptors[1].slot);
        assert_eq!(stage.last_bound_host[0].0, descriptors[0].binding);
        assert_eq!(stage.last_bound_host[1].0, -1);
        // Nothing is left to forget.
        assert!(!stage.forget_host_bindings(&HostBindingSet::from_assignments(&[other])));
    }

    #[test]
    fn written_and_stitched_slots_are_volatile() {
        let mut stage = BuffersPerStage::new(4);
        let single = || MultiRange::single(0x1000, 0x100);
        stage.set_bounds(0, single(), BufferUsageFlags::empty());
        assert!(!stage.dirty_volatile_slots());

        stage.dirty_slots = 0;
        assert!(stage.set_flags(0, BufferUsageFlags::WRITE));
        assert!(!stage.set_flags(0, BufferUsageFlags::WRITE));
        stage.dirty_slots = 0;
        assert!(stage.dirty_volatile_slots());
        assert_eq!(stage.dirty_slots, 1);

        let stitched = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x5000, 0x1000),
        ]);
        stage.set_bounds(1, stitched, BufferUsageFlags::empty());
        assert_eq!(stage.volatile_slots, 0b11);
        stage.set_bounds(1, single(), BufferUsageFlags::empty());
        assert_eq!(stage.volatile_slots, 0b01);
    }

    #[test]
    fn compute_dispatch_keeps_unrelated_graphics_bindings() {
        let mut bm = BufferManager::new();
        for (i, host) in [20, 21].into_iter().enumerate() {
            bm.gp_uniform_buffers[i].set_bindings(&[BufferDescriptor::new(0, 1, 0)]);
            bm.gp_uniform_buffers[i].last_bound_host[0] = (host, BufferRange::EMPTY);
            bm.gp_uniform_buffers[i].dirty_slots = 0;
        }
        bm.last_bound_vbs_valid = true;

        let overwritten =
            HostBindingSet::from_assignments(&[BufferAssignment::new(21, BufferRange::EMPTY)]);
        bm.restore_graphics_after_compute(&HostBindingSet::default(), &overwritten, true);
        assert!(bm.dispatched);
        assert!(!bm.rebind);
        assert!(bm.last_bound_vbs_valid);
        assert_eq!(bm.vertex_buffers_dirty_mask, 0);
        assert!(!bm.gp_storage_buffers_dirty);
        assert_eq!(bm.gp_uniform_dirty_stages, 0b10);
        assert_eq!(bm.gp_uniform_buffers[0].last_bound_host[0].0, 20);
        assert_eq!(bm.gp_uniform_buffers[1].last_bound_host[0].0, -1);
    }

    #[test]
    fn read_only_compute_does_not_synchronize_graphics_buffers() {
        use crate::engine::test_utils::MockRenderer;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;

        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mut cache = BufferCache::new(renderer, phys, ctx);
        let mut support = SupportBufferUpdater::new();
        let mut bm = BufferManager::new();
        let mut commit = |bm: &mut BufferManager, may_modify_buffers| {
            bm.commit_compute_bindings(&MockRenderer, &mut cache, &mut support, may_modify_buffers);
        };

        commit(&mut bm, false);
        assert!(!bm.dispatched);
        commit(&mut bm, true);
        assert!(bm.dispatched);
        // A read-only dispatch does not hide an earlier one that wrote.
        commit(&mut bm, false);
        assert!(bm.dispatched);
    }

    #[test]
    fn mesh_draw_forgets_only_replaced_host_bindings() {
        let mut bm = BufferManager::new();
        for (stage, (uniform, storage)) in [(20, 30), (21, 31)].into_iter().enumerate() {
            let descriptor = [BufferDescriptor::new(0, 1, 0)];
            for (buffers, host) in [
                (&mut bm.gp_uniform_buffers[stage], uniform),
                (&mut bm.gp_storage_buffers[stage], storage),
            ] {
                buffers.set_bindings(&descriptor);
                buffers.last_bound_host[0] = (host, BufferRange::EMPTY);
                buffers.dirty_slots = 0;
            }
        }
        bm.last_bound_vbs_valid = true;

        // Uniform and storage buffers are separate binding tables, so uniform
        // binding 21 survives storage binding 21 being replaced.
        bm.forget_host_bindings_for_mesh(20, &[21, 31, -1]);

        assert_eq!(bm.gp_uniform_dirty_stages, 0b01);
        assert_eq!(bm.gp_storage_dirty_stages, 0b10);
        assert!(bm.gp_uniform_buffers_dirty && bm.gp_storage_buffers_dirty);
        let bound = |stages: &[BuffersPerStage]| {
            [0, 1].map(|stage: usize| stages[stage].last_bound_host[0].0)
        };
        assert_eq!(bound(&bm.gp_uniform_buffers), [-1, 21]);
        assert_eq!(bound(&bm.gp_storage_buffers), [30, -1]);

        assert!(bm.rebind_compute);
        assert!(!bm.rebind);
        assert!(!bm.dispatched);
        assert!(bm.last_bound_vbs_valid);
        assert_eq!(bm.vertex_buffers_dirty_mask, 0);
        assert!(bm.index_buffer_dirty);
    }

    #[test]
    fn index_buffer_is_bound_again_after_a_mesh_draw() {
        use crate::engine::test_utils::MockRenderer;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;

        let (mut bm, mut cache, mm) = make_geometry();
        let mut support = SupportBufferUpdater::new();
        let caps = Capabilities::default();
        bm.set_index_buffer(&mut cache, &mm, GEOMETRY_VA, 0x400, IndexType::UShort);
        bm.commit_graphics_bindings(&MockRenderer, &mut cache, &caps, true, &mut support);
        let bound = bm.last_bound_ib;
        assert!(bound.is_some());

        // The mesh draw left its own index buffer on the host.
        bm.forget_host_bindings_for_mesh(20, &[30, 31, 32]);
        assert!(bm.last_bound_ib.is_none());

        // A draw without indices does not need it, and leaves it to the next one.
        bm.commit_graphics_bindings(&MockRenderer, &mut cache, &caps, false, &mut support);
        assert!(bm.last_bound_ib.is_none() && bm.index_buffer_dirty);
        bm.commit_graphics_bindings(&MockRenderer, &mut cache, &caps, true, &mut support);
        assert!(bm.last_bound_ib == bound && !bm.index_buffer_dirty);
    }

    #[test]
    fn write_slot_reports_every_bind_and_follows_buffer_replacement() {
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mut cache = BufferCache::new(renderer, phys, ctx);
        cache.create_buffer(0x4000, 0x2000, BufferStage::Compute);
        let mut slot = CachedSlot::default();
        let mut phys_cache = PhysBufCache::new();
        let range = MultiRange::single(0x4000, 0x100);
        let mut bind = |cache: &BufferCache| {
            slot.resolve(
                &range,
                cache,
                &mut phys_cache,
                BufferStage::Compute,
                true,
                true,
                0,
                cache.removal_generation(),
                cache.sequence_number(),
                u64::MAX,
            )
        };

        let first = bind(&cache);
        let buf = cache.find_buffer_arc(0x4000, 0x100).unwrap();
        assert_eq!((first.handle, first.offset), (buf.handle(), 0));
        assert!(buf.is_modified(0x4000, 0x100));

        // The second bind hits the cached buffer, but still reports its write.
        buf.clear_modified(0x4000, 0x100);
        assert_eq!(bind(&cache), first);
        assert!(buf.is_modified(0x4000, 0x100));

        // A merge moves the range into another buffer.
        cache.create_buffer(0x3000, 0x4000, BufferStage::Compute);
        let merged = cache.find_buffer_arc(0x4000, 0x100).unwrap();
        let rebound = bind(&cache);
        assert_eq!((rebound.handle, rebound.offset), (merged.handle(), 0x1000));
    }

    #[test]
    fn force_dirty_sets_flags() {
        let mut bm = BufferManager::new();
        bm.force_transform_feedback_and_storage_buffers_dirty();
        assert!(bm.transform_feedback_buffers_dirty);
        assert!(bm.gp_storage_buffers_dirty);
    }

    #[test]
    fn get_uniform_buffer_bounds_compute_vs_graphics() {
        let bm = BufferManager::new();
        let cb = bm.get_uniform_buffer_bounds(true, 0, 0);
        assert!(cb.is_unmapped());
        let gb = bm.get_uniform_buffer_bounds(false, 0, 0);
        assert!(gb.is_unmapped());
    }

    #[test]
    fn record_alignment_tracks_unaligned() {
        let mut count = 0i32;
        let mut stage = BuffersPerStage::new(4);

        // Aligned VA -- count stays zero.
        record_storage_alignment(&mut count, &mut stage, 0, 0x1000, 256);
        assert_eq!(count, 0);
        assert!(!stage.unaligned[0]);

        // Unaligned VA -- count increments.
        record_storage_alignment(&mut count, &mut stage, 1, 0x1001, 256);
        assert_eq!(count, 1);
        assert!(stage.unaligned[1]);

        // Fix alignment -- count decrements.
        record_storage_alignment(&mut count, &mut stage, 1, 0x1000, 256);
        assert_eq!(count, 0);
        assert!(!stage.unaligned[1]);
    }

    #[test]
    fn buffer_stage_from_graphics_index() {
        assert_eq!(
            BufferStage::from_graphics_stage_index(0),
            BufferStage::Vertex
        );
        assert_eq!(
            BufferStage::from_graphics_stage_index(1),
            BufferStage::TessellationControl
        );
        assert_eq!(
            BufferStage::from_graphics_stage_index(4),
            BufferStage::Fragment
        );
        assert_eq!(
            BufferStage::from_graphics_stage_index(99),
            BufferStage::None
        );
    }

    const GEOMETRY_VA: u64 = 0x8000_0000;

    /// Buffer manager, cache, and 64 KiB of memory at [`GEOMETRY_VA`].
    fn make_geometry() -> (BufferManager, BufferCache, MemoryManager) {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x40000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(0x10000, GEOMETRY_VA, 0x10000, PteKind::Pitch);
        (
            BufferManager::new(),
            BufferCache::new(renderer, phys, ctx),
            mm,
        )
    }

    /// Whether the index and the vertex buffer have to be bound again.
    fn take_dirty(bm: &mut BufferManager) -> (bool, bool) {
        (
            std::mem::take(&mut bm.index_buffer_dirty),
            std::mem::take(&mut bm.vertex_buffers_dirty_mask) != 0,
        )
    }

    fn set_both(
        bm: &mut BufferManager,
        cache: &mut BufferCache,
        mm: &MemoryManager,
        gpu_va: u64,
        size: u64,
    ) -> (bool, bool) {
        bm.set_index_buffer(cache, mm, gpu_va, size, IndexType::UShort);
        bm.set_vertex_buffer(cache, mm, 0, gpu_va, size, 16, 0);
        take_dirty(bm)
    }

    #[test]
    fn geometry_inside_of_the_covering_range_is_not_bound_again() {
        let (mut bm, mut cache, mm) = make_geometry();
        let bound = MultiRange::single(0x10000, 0x3000);
        assert_eq!(
            set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, 0x3000),
            (true, true)
        );

        for size in [0x1000, 0x2345, 0x3000, 0x10] {
            assert_eq!(
                set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, size),
                (false, false)
            );
            // The host keeps what covers all of them.
            assert_eq!(bm.index_buffer.range, bound);
            assert_eq!(bm.vertex_buffers[0].range, bound);
            assert_eq!(
                bm.vertex_buffer_range(0),
                MultiRange::single(0x10000, size),
                "the exact range is still known"
            );
        }

        // Everything else that is part of the binding still counts.
        bm.set_index_buffer(&mut cache, &mm, GEOMETRY_VA, 0x20, IndexType::UInt);
        assert_eq!(take_dirty(&mut bm), (true, false));
        bm.set_vertex_buffer(&mut cache, &mm, 0, GEOMETRY_VA, 0x20, 32, 0);
        assert_eq!(take_dirty(&mut bm), (false, true));
        bm.set_vertex_buffer(&mut cache, &mm, 0, GEOMETRY_VA, 0x20, 32, 1);
        assert_eq!(take_dirty(&mut bm), (false, true));

        // An empty or unmapped buffer is not inside of anything.
        assert_eq!(
            set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, 0),
            (true, true)
        );
        assert_eq!(bm.index_buffer_covering, ContiguousRange::NONE);
        assert_eq!(set_both(&mut bm, &mut cache, &mm, 0, 0), (true, true));
        assert_eq!(bm.vertex_buffers_enable_mask, 0);
        // Going back finds the range that was verified before.
        assert_eq!(
            set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, 0x100),
            (true, true)
        );
        assert_eq!(bm.vertex_buffers_enable_mask, 1);
        assert_eq!(bm.index_buffer.range, MultiRange::single(0x10000, 0x100));
        assert_eq!(bm.vertex_buffers[0].range, bound);
    }

    #[test]
    fn covering_ranges_grow_by_verifying_only_the_tail() {
        use crate::memory::PteKind;

        let (mut bm, mut cache, mm) = make_geometry();
        set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, 0x1800);
        assert_eq!(
            set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, 0x5000),
            (true, true),
            "the new tail has to be bound and synchronized"
        );
        assert_eq!(bm.index_buffer.range, MultiRange::single(0x10000, 0x5000));
        assert!(cache.find_buffer_arc(0x10000, 0x5000).is_some());
        assert_eq!(
            set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, 0x4fff),
            (false, false)
        );

        // Pages 2 and 3 continue where a contiguous page 1 would have ended.
        let va = GEOMETRY_VA + 0x100_0000;
        mm.map(0x20000, va, 0x1000, PteKind::Pitch);
        mm.map(0x30000, va + 0x1000, 0x1000, PteKind::Pitch);
        mm.map(0x22000, va + 0x2000, 0x2000, PteKind::Pitch);
        cache.create_buffer(0x20000, 0x4000, BufferStage::VertexBuffer);
        let stage = BufferStage::VertexBuffer;
        let none = ContiguousRange::NONE;
        assert_eq!(
            bm.find_contiguous_range(&mut cache, &mm, va, 0x4000, stage, &none),
            None
        );
        // Claiming that the first two were verified works, so they are not looked
        // up again, unlike everything after them.
        let claimed = |verified_size: u64, cache: &BufferCache| ContiguousRange {
            gpu_va: va,
            verified_size,
            pa: 0x20000,
            remap_gen: mm.remap_generation(),
            cache_gen: cache.removal_generation(),
        };
        let page = claimed(0x1000, &cache);
        assert_eq!(
            bm.find_contiguous_range(&mut cache, &mm, va, 0x4000, stage, &page),
            None
        );
        let pages = claimed(0x2000, &cache);
        assert_eq!(
            bm.find_contiguous_range(&mut cache, &mm, va, 0x4000, stage, &pages),
            Some(claimed(0x4000, &cache))
        );
    }

    #[test]
    fn covering_ranges_end_at_non_contiguous_pages() {
        use crate::memory::PteKind;

        let (mut bm, mut cache, mm) = make_geometry();
        // Page 2 is somewhere else, and nothing is mapped after page 3.
        let va = GEOMETRY_VA + 0x100_0000;
        mm.map(0x20000, va, 0x2000, PteKind::Pitch);
        mm.map(0x30000, va + 0x2000, 0x2000, PteKind::Pitch);
        set_both(&mut bm, &mut cache, &mm, va, 0x2000);
        assert_eq!(bm.index_buffer.range, MultiRange::single(0x20000, 0x2000));

        // `ib_multi_pools` expands `0x2001` to the full mapped 2-range slab
        // `[0x20000..0x22000, 0x30000..0x32000]` (`0x4000`) and seeds
        // `multi_va_cache`, so VB gets the same 0x4000 slab on `0x2001` and
        // both `0x4000` and `0x5000` (trailing unmapped page trimmed) match
        // the already-bound range without re-dirtying.
        for size in [0x2001, 0x4000, 0x5000] {
            let expected_dirty = size == 0x2001;
            assert_eq!(
                set_both(&mut bm, &mut cache, &mm, va, size),
                (expected_dirty, expected_dirty),
                "size {size:#x}"
            );
            assert_eq!(bm.index_buffer_covering, ContiguousRange::NONE);
            assert_eq!(bm.vertex_buffers_covering[0], ContiguousRange::NONE);
            assert!(bm.index_buffer.range.count() > 1);
            assert_eq!(bm.vertex_buffers[0].range, bm.index_buffer.range);
        }
        // IB stays on its covering multi-range slab (`index_buffer_multi_covering`),
        // while VB rebinds the contiguous prefix on its own.
        assert_eq!(set_both(&mut bm, &mut cache, &mm, va, 0x800), (false, true));
        assert_eq!(bm.index_buffer.range.count(), 2);
        assert_eq!(bm.vertex_buffers[0].range.count(), 1);
    }

    #[test]
    fn covering_ranges_are_dropped_by_remaps_and_buffer_replacements() {
        use crate::memory::PteKind;

        let (mut bm, mut cache, mm) = make_geometry();
        set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, 0x4000);

        // The last page moves. Nothing verified before may be used after that.
        mm.map(0x30000, GEOMETRY_VA + 0x3000, 0x1000, PteKind::Pitch);
        assert_eq!(
            set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, 0x2000),
            (true, true)
        );
        assert_eq!(bm.index_buffer.range, MultiRange::single(0x10000, 0x2000));
        set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, 0x4000);
        // `ib_multi_pools` expands across the full mapped 64 KiB window
        // (`[0x10000..0x13000, 0x30000..0x31000, 0x14000..0x20000]`).
        assert_eq!(bm.index_buffer.range.count(), 3);

        // The first page moves.
        mm.map(0x31000, GEOMETRY_VA, 0x1000, PteKind::Pitch);
        set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, 0x1000);
        assert_eq!(bm.index_buffer.range, MultiRange::single(0x31000, 0x1000));
        assert_eq!(bm.vertex_buffer_range(0), bm.index_buffer.range);

        // Unmapping it leaves nothing to bind.
        mm.unmap(GEOMETRY_VA, 0x1000);
        set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, 0x1000);
        assert!(bm.index_buffer.range.is_unmapped());
        assert_eq!(bm.vertex_buffers_enable_mask, 0);

        // A merge replaces the buffer behind the range.
        let va = GEOMETRY_VA + 0x8000;
        set_both(&mut bm, &mut cache, &mm, va, 0x1000);
        let covering = bm.index_buffer_covering;
        let generation = cache.removal_generation();
        let eff_gen = bm.ib_l0.verified_epoch_or(mm.remap_generation());
        assert!(covering.covers(va, 0x1000, eff_gen, generation));
        // Merge across the end of the `[0x14000, 0x20000)` slab backing `va`
        // so `BufferCache` replaces it and advances `removal_generation()`.
        cache.create_buffer(0x1F000, 0x4000, BufferStage::Compute);
        assert_ne!(cache.removal_generation(), generation);
        assert!(!covering.covers(va, 0x1000, eff_gen, cache.removal_generation()));
        set_both(&mut bm, &mut cache, &mm, va, 0x800);
        assert_eq!(bm.index_buffer_covering.verified_size, 0x800);
        assert_eq!(
            bm.index_buffer_covering.cache_gen,
            cache.removal_generation()
        );
    }

    /// What ends up on the host covers every draw and has its data.
    #[test]
    fn commit_binds_and_synchronizes_the_covering_range_once() {
        use crate::engine::test_utils::MockRenderer;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;

        let (mut bm, mut cache, mm) = make_geometry();
        let mut support = SupportBufferUpdater::new();
        let caps = Capabilities::default();
        let mut commit = |bm: &mut BufferManager, cache: &mut BufferCache| {
            bm.commit_graphics_bindings(&MockRenderer, cache, &caps, true, &mut support);
            let (ib, _) = bm.last_bound_ib.expect("index buffer bound");
            assert!(!bm.index_buffer_dirty && bm.vertex_buffers_dirty_mask == 0);
            assert_eq!(bm.last_bound_vbs[0].buffer.size, ib.size);
            ib
        };

        set_both(&mut bm, &mut cache, &mm, GEOMETRY_VA, 0x1000);
        bm.rebind();
        let first = commit(&mut bm, &mut cache);
        assert_eq!(first.size, 0x1000);

        // Growing binds the rest of it as well.
        bm.set_index_buffer(&mut cache, &mm, GEOMETRY_VA, 0x3000, IndexType::UShort);
        bm.set_vertex_buffer(&mut cache, &mm, 0, GEOMETRY_VA, 0x3000, 16, 0);
        let grown = commit(&mut bm, &mut cache);
        assert_eq!(grown.size, 0x3000);

        // Smaller draws change nothing.
        bm.set_index_buffer(&mut cache, &mm, GEOMETRY_VA, 0x200, IndexType::UShort);
        bm.set_vertex_buffer(&mut cache, &mm, 0, GEOMETRY_VA, 0x200, 16, 0);
        assert_eq!(commit(&mut bm, &mut cache), grown);
    }

    #[test]
    fn non_contiguous_vertex_and_index_buffers_preserve_all_physical_segments() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x20000);
        phys.write_untracked(0x1000, &[0x11, 0x22, 0x33, 0x44]);
        phys.write_untracked(0x9000, &[0xAA, 0xBB, 0xCC, 0xDD]);

        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        // Map one contiguous 8 KiB GPU VA range onto two discontiguous physical pages.
        mm.map(0x1000, 0x8000_0000, 0x1000, PteKind::Pitch);
        mm.map(0x9000, 0x8000_1000, 0x1000, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer.clone(), phys, ctx);
        let mut bm = BufferManager::new();

        bm.set_vertex_buffer(&mut cache, &mm, 0, 0x8000_0000, 0x2000, 16, 0);
        assert_eq!(bm.vertex_buffer_range(0).count(), 2);
        let vb_stitched = cache.get_buffer_range_from_multi(
            &bm.vertex_buffer_range(0),
            BufferStage::VertexBuffer,
            false,
        );
        assert_eq!(
            renderer.get_buffer_data(vb_stitched.handle, vb_stitched.offset, 4),
            vec![0x11, 0x22, 0x33, 0x44]
        );
        assert_eq!(
            renderer.get_buffer_data(vb_stitched.handle, vb_stitched.offset + 0x1000, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD]
        );

        bm.set_index_buffer(&mut cache, &mm, 0x8000_0000, 0x2000, IndexType::UShort);
        assert_eq!(bm.index_buffer.range.count(), 2);
        let ib_stitched = cache.get_buffer_range_from_multi(
            &bm.index_buffer.range,
            BufferStage::IndexBuffer,
            false,
        );
        assert_eq!(
            renderer.get_buffer_data(ib_stitched.handle, ib_stitched.offset + 0x1000, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD]
        );
    }

    #[test]
    fn disabled_vertex_buffers_are_unbound() {
        let (mut bm, mut cache, mm) = make_geometry();
        let set = |bm: &mut BufferManager, cache: &mut BufferCache, index, gpu_va, stride| {
            let size = if gpu_va == 0 { 0 } else { 0x1000 };
            bm.set_vertex_buffer(cache, &mm, index, gpu_va, size, stride, 0);
        };
        let update = |bm: &mut BufferManager, cache: &BufferCache, rebind| {
            let cache_gen = cache.removal_generation();
            bm.check_cache_generation(cache_gen);
            let sent =
                bm.update_vertex_buffers(cache, cache_gen, cache.sequence_number(), rebind, false);
            assert_eq!(bm.vertex_buffers_dirty_mask, 0);
            sent
        };

        // Nothing was set, so nothing is sent, unless the host has to be reset.
        assert_eq!(update(&mut bm, &cache, false), None);
        assert_eq!(update(&mut bm, &cache, true), Some(0));

        set(&mut bm, &mut cache, 0, GEOMETRY_VA, 16);
        set(&mut bm, &mut cache, 5, GEOMETRY_VA + 0x4000, 32);
        assert_eq!(bm.vertex_buffers_dirty_mask, 0b10_0001);
        assert_eq!(update(&mut bm, &cache, false), Some(6));
        let bound = bm.last_bound_vbs;
        assert_eq!((bound[0].stride, bound[5].stride), (16, 32));
        assert_eq!(bound[0].buffer.size, 0x1000);
        assert_eq!(bound[5].buffer.size, 0x1000);
        for index in [1, 2, 3, 4, 6, 15] {
            assert_eq!(bound[index], NO_VERTEX_BUFFER);
        }

        // Only the changed one is updated.
        set(&mut bm, &mut cache, 0, GEOMETRY_VA, 24);
        assert_eq!(bm.vertex_buffers_dirty_mask, 1);
        assert_eq!(update(&mut bm, &cache, false), Some(6));
        assert_eq!(bm.last_bound_vbs[0].stride, 24);
        assert_eq!(bm.last_bound_vbs[1..], bound[1..]);

        // Changes that are undone before the draw are not sent.
        set(&mut bm, &mut cache, 0, GEOMETRY_VA, 16);
        set(&mut bm, &mut cache, 0, GEOMETRY_VA, 24);
        assert_eq!(bm.vertex_buffers_dirty_mask, 1);
        assert_eq!(update(&mut bm, &cache, false), None);

        // The host is told about the last one being disabled.
        set(&mut bm, &mut cache, 5, 0, 32);
        assert_eq!(bm.vertex_buffers_enable_mask, 1);
        assert_eq!(update(&mut bm, &cache, false), Some(6));
        assert_eq!(bm.last_bound_vbs[5], NO_VERTEX_BUFFER);
        // The stride of a disabled one does not matter.
        set(&mut bm, &mut cache, 5, 0, 48);
        assert_eq!(update(&mut bm, &cache, false), None);

        // Everything is sent again after a rebind, even if it is the same.
        let bound = bm.last_bound_vbs;
        bm.last_bound_vbs_valid = false;
        assert_eq!(update(&mut bm, &cache, true), Some(1));
        assert_eq!(bm.last_bound_vbs, bound);

        // Enabling one past the end sends that many.
        set(&mut bm, &mut cache, 15, GEOMETRY_VA, 8);
        assert_eq!(update(&mut bm, &cache, false), Some(16));
        set(&mut bm, &mut cache, 0, 0, 0);
        set(&mut bm, &mut cache, 15, 0, 0);
        assert_eq!(update(&mut bm, &cache, false), Some(16));
        assert_eq!(bm.last_bound_vbs, [NO_VERTEX_BUFFER; 16]);
    }

    #[test]
    fn vertex_buffer_send_len_shrinks_after_clearing_high_slots() {
        let (mut bm, mut cache, mm) = make_geometry();
        let set = |bm: &mut BufferManager, cache: &mut BufferCache, index, gpu_va, stride| {
            let size = if gpu_va == 0 { 0 } else { 0x1000 };
            bm.set_vertex_buffer(cache, &mm, index, gpu_va, size, stride, 0);
        };
        let update = |bm: &mut BufferManager, cache: &BufferCache| {
            let cache_gen = cache.removal_generation();
            bm.check_cache_generation(cache_gen);
            bm.update_vertex_buffers(cache, cache_gen, cache.sequence_number(), false, false)
        };

        set(&mut bm, &mut cache, 0, GEOMETRY_VA, 16);
        set(&mut bm, &mut cache, 15, GEOMETRY_VA, 16);
        assert_eq!(update(&mut bm, &cache), Some(16));

        // The host is told about the last one being disabled, but only once.
        set(&mut bm, &mut cache, 15, 0, 0);
        assert_eq!(update(&mut bm, &cache), Some(16));
        assert_eq!(bm.last_bound_vbs[15], NO_VERTEX_BUFFER);
        assert_eq!(update(&mut bm, &cache), None);
        for stride in [24, 32] {
            set(&mut bm, &mut cache, 0, GEOMETRY_VA, stride);
            assert_eq!(update(&mut bm, &cache), Some(1));
        }

        // It grows again as soon as a higher one is enabled.
        set(&mut bm, &mut cache, 2, GEOMETRY_VA, 16);
        assert_eq!(update(&mut bm, &cache), Some(3));
    }

    #[test]
    fn unchanged_vertex_buffers_are_synchronized_next_to_changed_ones() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(0, GEOMETRY_VA, 0x20000, PteKind::Pitch);
        let mut cache = BufferCache::new(Arc::clone(&renderer), Arc::clone(&phys), ctx);
        let mut bm = BufferManager::new();
        let update = |bm: &mut BufferManager, cache: &BufferCache, need_sync| {
            let cache_gen = cache.removal_generation();
            bm.check_cache_generation(cache_gen);
            let seq = cache.sequence_number();
            bm.update_vertex_buffers(cache, cache_gen, seq, false, need_sync)
        };

        for index in [0, 1] {
            let va = GEOMETRY_VA + 0x4000 * (index as u64 + 1);
            bm.set_vertex_buffer(&mut cache, &mm, index, va, 0x1000, 16, 0);
        }
        assert_eq!(update(&mut bm, &cache, true), Some(2));

        // Slot 0 changes, while the data of slot 1 does.
        phys.write_untracked(0x8000, &[1, 2, 3, 4]);
        cache.force_dirty(0x8000, 4);
        bm.set_vertex_buffer(&mut cache, &mm, 0, GEOMETRY_VA + 0x4000, 0x1000, 20, 0);
        assert_eq!(update(&mut bm, &cache, true), Some(2));
        let other = bm.last_bound_vbs[1].buffer;
        assert_eq!(
            renderer.get_buffer_data(other.handle, other.offset, 4),
            vec![1, 2, 3, 4]
        );

        // The same without anything to bind.
        phys.write_untracked(0x8000, &[5, 6, 7, 8]);
        cache.force_dirty(0x8000, 4);
        assert_eq!(update(&mut bm, &cache, true), None);
        assert_eq!(
            renderer.get_buffer_data(other.handle, other.offset, 4),
            vec![5, 6, 7, 8]
        );
    }

    /// What the guest wrote for a draw or dispatch is protected at once, other than what
    /// is written by it, which is reported after having been synchronized.
    #[test]
    fn buffers_of_different_slots_are_synchronized_at_once() {
        use std::sync::atomic::Ordering;

        use crate::engine::test_utils::MockRenderer;
        use crate::memory::PteKind;
        use crate::memory::buffer::BufferRendererOps;
        use crate::memory::buffer::tests_support::{
            MockContextOps, MockCpuMemory, MockRendererOps,
        };
        use crate::memory::physical_memory::PhysicalMemory;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;

        const PA: u64 = 0x10000;
        const SLOTS: usize = 4;
        const WRITTEN: usize = 3;

        let renderer = Arc::new(MockRendererOps::new());
        let cpu_mem = MockCpuMemory::new(0x20000);
        cpu_mem.guest_faults.store(true, Ordering::Relaxed);
        let reprotects = Arc::clone(&cpu_mem.reprotects);
        let phys = Arc::new(PhysicalMemory::new(Box::new(cpu_mem)));
        let ctx = Arc::new(MockContextOps::new());
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(PA, GEOMETRY_VA, 0x10000, PteKind::Pitch);
        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx.clone());
        let mut bm = BufferManager::new();
        let mut support = SupportBufferUpdater::new();
        let caps = Capabilities {
            storage_buffer_offset_alignment: 16,
            ..Capabilities::default()
        };

        // Pages next to each other, in reverse, and the same again for the dispatch.
        let offset_of = |slot: usize| (SLOTS - 1 - slot) as u64 * 0x1000;
        let compute_offset_of = |slot: usize| 0x8000 + offset_of(slot);
        for slot in 0..SLOTS {
            let va = GEOMETRY_VA + offset_of(slot);
            bm.set_vertex_buffer(&mut cache, &mm, slot, va, 0x1000, 16, 0);
            let flags = if slot == WRITTEN {
                BufferUsageFlags::WRITE
            } else {
                BufferUsageFlags::NONE
            };
            let va = GEOMETRY_VA + compute_offset_of(slot);
            bm.set_compute_storage_buffer(&mut cache, &mm, &caps, slot, va, 0x1000, flags);
        }
        assert_eq!(cache.buffer_count(), 2 * SLOTS);
        bm.cp_storage_buffers.set_bindings(
            &(0..SLOTS as u8)
                .map(|slot| BufferDescriptor::new(0, i32::from(slot), slot))
                .collect::<Vec<_>>(),
        );

        let write = |address: u64, value: u8| {
            phys.cpu_memory()
                .signal_memory_tracking(address, 4, true, false, None);
            phys.write_untracked(address, &[value; 4]);
        };
        // The first time, nothing is in the slots yet.
        for value in [1, 2] {
            for slot in 0..SLOTS {
                write(PA + offset_of(slot), value);
                write(PA + compute_offset_of(slot), value);
            }
            ctx.sequence_number.fetch_add(1, Ordering::Relaxed);

            let before = reprotects.load(Ordering::Relaxed);
            let cache_gen = cache.removal_generation();
            bm.check_cache_generation(cache_gen);
            let seq = cache.sequence_number();
            bm.update_vertex_buffers(&cache, cache_gen, seq, false, true);
            assert_eq!(reprotects.load(Ordering::Relaxed) - before, 1);

            bm.commit_compute_bindings(&MockRenderer, &mut cache, &mut support, true);
            for slot in 0..SLOTS {
                let vb = bm.last_bound_vbs[slot].buffer;
                let (_, ssbo) = bm.cp_storage_buffers.last_bound_host[slot];
                for bound in [vb, ssbo] {
                    let host = renderer.get_buffer_data(bound.handle, bound.offset, 4);
                    assert_eq!(host, [value; 4], "slot {slot}");
                }
                let address = PA + compute_offset_of(slot);
                let buf = cache.find_buffer_arc(address, 0x1000).expect("buffer");
                assert_eq!(buf.is_modified(address, 0x1000), slot == WRITTEN);
                // As if the guest had waited for the results.
                buf.clear_modified(address, 0x1000);
            }
        }
    }

    #[test]
    fn dispatch_resolves_only_stitched_vertex_buffers_again() {
        use crate::memory::PteKind;

        let (mut bm, mut cache, mm) = make_geometry();
        let va = GEOMETRY_VA + 0x100_0000;
        mm.map(0x20000, va, 0x1000, PteKind::Pitch);
        mm.map(0x30000, va + 0x1000, 0x1000, PteKind::Pitch);
        bm.set_vertex_buffer(&mut cache, &mm, 0, GEOMETRY_VA, 0x1000, 16, 0);
        bm.set_vertex_buffer(&mut cache, &mm, 3, va, 0x2000, 16, 0);
        assert_eq!(bm.vertex_buffers[3].range.count(), 2);
        bm.vertex_buffers_dirty_mask = 0;

        let none = HostBindingSet::default();
        bm.restore_graphics_after_compute(&none, &none, true);
        assert_eq!(bm.vertex_buffers_dirty_mask, 0b1000);
    }

    #[test]
    fn phys_buf_hash_separates_1mib_blocks() {
        let base = 0x4000_0000u64;
        // All of 512 MiB can be cached at once.
        let sets: std::collections::HashSet<usize> = (0..PHYS_BUF_CACHE_SETS as u64)
            .map(|step| phys_buf_hash(base + step * 0x10_0000))
            .collect();
        assert_eq!(sets.len(), PHYS_BUF_CACHE_SETS);
        // Blocks that are 1 GiB apart do not share their sets either.
        assert_ne!(phys_buf_hash(base + 0x4000_0000), phys_buf_hash(base));
        // The offset inside of the block does not matter.
        assert_eq!(phys_buf_hash(base + 0xf_ffff), phys_buf_hash(base));
    }

    #[test]
    fn recent_buffers_are_found_at_any_offset() {
        use crate::memory::buffer::tests_support::make_test_deps;

        const RING_ADDR: u64 = 0x10_0000;
        const RING_SIZE: u64 = 0x100_0000;

        let (renderer, phys, ctx) = make_test_deps(0x120_0000);
        let mut cache = BufferCache::new(renderer, phys, ctx);
        cache.create_buffer(RING_ADDR, RING_SIZE, BufferStage::Fragment);
        let ring = cache.find_buffer_arc(RING_ADDR, RING_SIZE).unwrap();
        let others: [u64; PHYS_BUF_CACHE_WAYS + 1] = std::array::from_fn(|i| (i as u64) * 0x2000);
        let find =
            |cached: &mut PhysBufCache, addr: u64, sz: u64| cached.find(addr, sz).map(Arc::as_ptr);

        let mut cached = PhysBufCache::new();
        assert!(find(&mut cached, RING_ADDR, 0x100).is_none());
        cached.insert(RING_ADDR, &ring);
        let hashed = cached.hashed.iter().flat_map(|set| &set.bufs);
        assert_eq!(
            hashed.flatten().count(),
            usize::try_from((RING_SIZE >> 20).min(PHYS_BUF_MAX_INSERT_BUCKETS)).unwrap()
        );
        for offset in [0, 0x100, 0x12_3400, 0x7f_ff00, 0xf0_0000, RING_SIZE - 0x100] {
            let found = find(&mut cached, RING_ADDR + offset, 0x100);
            assert_eq!(found, Some(Arc::as_ptr(&ring)), "offset {offset:#x}");
        }
        // Not all of these ranges is inside of it.
        assert!(find(&mut cached, RING_ADDR - 0x80, 0x100).is_none());
        assert!(find(&mut cached, RING_ADDR + RING_SIZE - 0x80, 0x100).is_none());

        // Small buffers in the same 1 MiB block stay reachable via `recent`
        // (newest `PHYS_BUF_MRU_LEN`) and 8-way `hashed[0]` (newest `PHYS_BUF_CACHE_WAYS`).
        for (i, &addr) in others.iter().enumerate() {
            cache.create_buffer(addr, 0x1000, BufferStage::Fragment);
            cached.insert(addr, &cache.find_buffer_arc(addr, 0x1000).unwrap());
            let recent_start = i.saturating_sub(PHYS_BUF_MRU_LEN - 1);
            for &known in &others[recent_start..=i] {
                assert!(cached.peek(known, 0x1000).is_some());
            }
        }
        // `insert` populated every 1 MiB bucket of the 16 MiB ring, so far and
        // base offsets still hit directly via `hashed` even after `recent`
        // rotated through `others`.
        let far = RING_ADDR + 0x80_0000;
        assert!(find(&mut cached, far, 0x100).is_some());
        assert!(find(&mut cached, RING_ADDR, 0x100).is_some());

        // Re-inserting `ring` leaves `others[0]` evicted from both `recent` and
        // 8-way `hashed[0]`.
        cached.insert(RING_ADDR, &ring);
        assert!(find(&mut cached, others[0], 0x1000).is_none());

        // Inserting `ring` again does not take up a second way in `recent`.
        cached.insert(RING_ADDR, &ring);
        assert!(find(&mut cached, others[1], 0x1000).is_some());

        // The 8 newest buffers in block 0 remain known by their block even with
        // `recent` cleared.
        cached.recent = RecentBufs::EMPTY;
        let (older, newer) = others.split_at(others.len() - PHYS_BUF_CACHE_WAYS);
        for &addr in newer {
            assert!(find(&mut cached, addr, 0x1000).is_some(), "{addr:#x}");
        }
        for &addr in older {
            assert!(find(&mut cached, addr, 0x1000).is_none(), "{addr:#x}");
        }

        cached.clear();
        assert!(find(&mut cached, RING_ADDR, 0x100).is_none());
        assert_eq!(cached.recent.ranges, [NO_BUF_RANGE; PHYS_BUF_MRU_LEN]);
    }

    #[test]
    fn slots_rotate_over_as_many_buffers_as_they_have_ways() {
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x40000);
        let mut cache = BufferCache::new(renderer, phys, ctx);
        let addrs: [u64; 8] = std::array::from_fn(|i| 0x1000 + (i as u64) * 0x2000);
        for &addr in &addrs {
            cache.create_buffer(addr, 0x1000, BufferStage::Fragment);
        }
        let mut slot = CachedSlot::default();
        let mut phys_cache = PhysBufCache::new();
        let mut resolve = |phys_cache: &mut PhysBufCache, offset: u64| {
            addrs.map(|addr| {
                slot.resolve(
                    &MultiRange::single(addr + offset, 0x100),
                    &cache,
                    phys_cache,
                    BufferStage::Fragment,
                    false,
                    false,
                    BOUND_KIND_UBO,
                    cache.removal_generation(),
                    cache.sequence_number(),
                    u64::MAX,
                )
                .handle
            })
        };

        let handles = resolve(&mut phys_cache, 0);
        assert_eq!(
            phys_cache.recent.bufs.iter().flatten().count(),
            addrs.len().min(PHYS_BUF_MRU_LEN)
        );

        // Nothing is looked up outside of the slot again: that would be remembered.
        phys_cache.clear();
        for offset in [0, 0x400, 0x800] {
            assert_eq!(resolve(&mut phys_cache, offset), handles);
        }
        assert_eq!(phys_cache.recent.ranges, [NO_BUF_RANGE; PHYS_BUF_MRU_LEN]);
    }

    #[test]
    fn buffers_evicted_while_bound_are_created_again() {
        use crate::engine::test_utils::MockRenderer;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;

        const VB: u64 = 0x1000;
        const IB: u64 = 0x3000;
        const UBO: u64 = 0x5000;
        const UNUSED_UBO: u64 = 0x7000;
        const CP_UBO: u64 = 0x9000;

        let (mut bm, mut cache, mm) = make_geometry();
        let mut support = SupportBufferUpdater::new();
        let caps = Capabilities::default();
        let bindings = |binding, slot| CachedShaderBindings {
            texture_bindings: vec![],
            image_bindings: vec![],
            constant_buffer_bindings: (0..constants::SHADER_STAGES)
                .map(|stage| {
                    let used = (stage == 0).then(|| BufferDescriptor::new(0, binding, slot));
                    used.into_iter().collect()
                })
                .collect(),
            storage_buffer_bindings: vec![vec![]; constants::SHADER_STAGES],
            texture_counts: vec![],
            max_texture_binding: -1,
            max_image_binding: -1,
        };
        let is_cached = |cache: &BufferCache, offset| {
            cache.has_physical_buffer_overlap(0x10000 + offset, 0x100)
        };

        bm.set_vertex_buffer(&mut cache, &mm, 0, GEOMETRY_VA + VB, 0x100, 16, 0);
        bm.set_index_buffer(&mut cache, &mm, GEOMETRY_VA + IB, 0x100, IndexType::UShort);
        for (slot, offset) in [UBO, UNUSED_UBO].into_iter().enumerate() {
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, slot, GEOMETRY_VA + offset, 0x100);
        }
        bm.set_compute_uniform_buffer(&mut cache, &mm, 0, GEOMETRY_VA + CP_UBO, 0x100);
        bm.set_graphics_buffer_bindings(&bindings(1, 0));
        // Another host binding, so that each keeps its own.
        bm.set_compute_buffer_bindings(&bindings(2, 0));
        let mut bound = |bm: &mut BufferManager, cache: &mut BufferCache| {
            bm.commit_graphics_bindings(&MockRenderer, cache, &caps, true, &mut support);
            bm.commit_compute_bindings(&MockRenderer, cache, &mut support, false);
            [
                bm.last_bound_vbs[0].buffer.handle,
                bm.last_bound_ib.expect("index buffer bound").0.handle,
                bm.gp_uniform_buffers[0].last_bound_host[0].1.handle,
                bm.cp_uniform_buffers.last_bound_host[0].1.handle,
            ]
        };

        let before = bound(&mut bm, &mut cache);
        assert_eq!(bound(&mut bm, &mut cache), before);
        assert_eq!(cache.buffer_count(), 5);
        assert_eq!(cache.evict_all_physical_buffers(), 5);
        assert_eq!(cache.buffer_count(), 0);

        // Possible ahead of the commit as well, which has nothing left to do then.
        bm.restore_evicted_graphics_buffers(&mut cache);
        assert!(
            [VB, IB, UBO, UNUSED_UBO]
                .iter()
                .all(|&offset| is_cached(&cache, offset))
        );
        assert!(!is_cached(&cache, CP_UBO));
        let after = bound(&mut bm, &mut cache);
        assert!(after.iter().all(|handle| !before.contains(handle)));
        assert_eq!(cache.buffer_count(), 5);

        // The next shader uses what was set long ago.
        assert_eq!(cache.evict_all_physical_buffers(), 5);
        bm.set_graphics_buffer_bindings(&bindings(1, 1));
        bound(&mut bm, &mut cache);
        let (_, uniform) = bm.gp_uniform_buffers[0].last_bound_host[0];
        assert_eq!(
            uniform,
            cache.get_buffer_range(0x10000 + UNUSED_UBO, 0x100, BufferStage::None, false)
        );
    }

    #[test]
    fn unrelated_new_buffers_keep_what_is_cached() {
        use crate::engine::test_utils::MockRenderer;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;

        let (mut bm, mut cache, mm) = make_geometry();
        let mut support = SupportBufferUpdater::new();
        let caps = Capabilities::default();
        let mut commit = |bm: &mut BufferManager, cache: &mut BufferCache| {
            bm.commit_graphics_bindings(&MockRenderer, cache, &caps, true, &mut support);
        };
        let bind = |bm: &mut BufferManager, cache: &mut BufferCache| {
            bm.set_graphics_uniform_buffer(cache, &mm, 0, 0, GEOMETRY_VA, 0x100);
            set_both(bm, cache, &mm, GEOMETRY_VA + 0x4000, 0x1000)
        };
        bind(&mut bm, &mut cache);
        bm.rebind();
        commit(&mut bm, &mut cache);
        let lens = |bm: &BufferManager| {
            [
                bm.ubo_contiguous_cache.len,
                bm.ib_contiguous_cache.len,
                bm.vb_contiguous_cache.len,
            ]
        };
        let known = |bm: &mut BufferManager| bm.phys_buf_cache.find(0x14000, 0x1000).is_some();
        // VB shares the same VA as IB and hits the shared `contiguous_cache`
        // ahead of `vb_contiguous_cache`, so `[ubo, ib, vb]` lens are `[1, 1, 0]`.
        let bound = bm.last_bound_ib;
        assert_eq!(lens(&bm), [1, 1, 0]);
        assert!(bound.is_some() && known(&mut bm));

        cache.create_buffer(0x30000, 0x1000, BufferStage::Compute);
        assert_eq!(bind(&mut bm, &mut cache), (false, false));
        bm.check_cache_generation(cache.removal_generation());
        assert!(!bm.rebind);
        assert_eq!(lens(&bm), [1, 1, 0]);
        assert!(bm.index_buffer_cached.bufs[0].is_some() && known(&mut bm));

        // Replacing one of them drops cached `Arc<Buffer>` references and forces
        // a host rebind while preserving VA->PA region mappings (which depend
        // only on per-L0 `remap_gen`).
        cache.create_buffer(0x13000, 0x3000, BufferStage::Compute);
        bm.check_cache_generation(cache.removal_generation());
        assert!(bm.rebind);
        assert_eq!(lens(&bm), [1, 1, 0]);
        assert!(bm.ubo_contiguous_cache.buffers[0].is_none());
        assert!(bm.ib_contiguous_cache.buffers[0].is_none());
        assert!(bm.index_buffer_cached.bufs[0].is_none() && !known(&mut bm));
        bind(&mut bm, &mut cache);
        commit(&mut bm, &mut cache);
        assert!(bm.last_bound_ib.is_some() && bm.last_bound_ib != bound);
    }

    #[test]
    fn cached_slot_stays_small() {
        // Eight buffers with their ranges plus compact fast-path sync stamps.
        assert!(size_of::<CachedSlot>() <= 320);
        // Slots that were never resolved have nothing that could match.
        let mut slot = CachedSlot::default();
        assert_eq!(slot.cache_gen, NO_CACHE_GEN);
        assert!(!slot.promote_matching(0, 0));
        assert!(!slot.promote_matching(0x1000, 0x100));
    }

    #[test]
    fn cached_slot_ranges_follow_their_buffers() {
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x40000);
        let mut cache = BufferCache::new(renderer, phys, ctx);
        let addrs: [u64; CACHED_SLOT_WAYS + 1] =
            std::array::from_fn(|i| 0x1000 + (i as u64) * 0x2000);
        for &addr in &addrs {
            cache.create_buffer(addr, 0x1000, BufferStage::Fragment);
        }
        let check = |slot: &CachedSlot, expected: &[u64]| {
            for way in 0..CACHED_SLOT_WAYS {
                let range = slot.bufs[way]
                    .as_ref()
                    .map_or(NO_BUF_RANGE, |b| (b.address(), b.end_address()));
                assert_eq!(slot.buf_ranges[way], range, "way {way}");
                assert_eq!(slot.bufs[way].is_some(), way < expected.len());
                if let Some(&addr) = expected.get(way) {
                    assert_eq!(range, (addr, addr + 0x1000), "way {way}");
                }
            }
        };

        let mut slot = CachedSlot::default();
        for &addr in &addrs {
            slot.insert_buf(cache.find_buffer_arc(addr, 0x1000).unwrap(), 1);
            slot.cache_gen = 1;
        }
        // The least recently used one is gone.
        let mut expected: Vec<u64> = addrs[1..].iter().rev().copied().collect();
        check(&slot, &expected);
        assert!(!slot.promote_matching(addrs[0], 0x1000));

        let last = addrs[CACHED_SLOT_WAYS];
        slot.last_addr = last;
        assert!(slot.promote_matching(last + 0x800, 0x800));
        assert_eq!(slot.last_addr, last, "still the same buffer");
        assert!(!slot.promote_matching(last + 0x800, 0x801));
        assert!(!slot.promote_matching(last - 1, 2));

        assert!(slot.promote_matching(expected[2], 0x1000));
        assert_eq!(slot.last_addr, u64::MAX);
        expected[..=2].rotate_right(1);
        check(&slot, &expected);

        // Buffers of an older generation are dropped.
        slot.insert_buf(cache.find_buffer_arc(addrs[0], 0x1000).unwrap(), 2);
        check(&slot, &addrs[..1]);
        slot.invalidate();
        check(&slot, &[]);
        assert_eq!(slot.cache_gen, NO_CACHE_GEN);
    }

    #[test]
    fn translated_buffers_are_cached_by_physical_address() {
        let (mut bm, mut cache, mm) = make_geometry();
        let stage = BufferStage::Fragment;
        let translate = |bm: &mut BufferManager, cache: &mut BufferCache, offset, size| {
            bm.translate_buffer_range(cache, &mm, GEOMETRY_VA + offset, size, stage)
        };

        let range = translate(&mut bm, &mut cache, 0x4000, 0x1000);
        assert_eq!(range, MultiRange::single(0x14000, 0x1000));
        let buf = cache.find_buffer_arc(0x14000, 0x1000).unwrap();
        let cached =
            |bm: &BufferManager| bm.phys_buf_cache.hashed[phys_buf_hash(0x14000)].bufs[0].clone();
        assert!(cached(&bm).is_some_and(|b| Arc::ptr_eq(&b, &buf)));

        // A larger range needs a buffer that replaces this one. The new one is only
        // cached once the old ones were dropped.
        let generation = cache.removal_generation();
        translate(&mut bm, &mut cache, 0x4000, 0x3000);
        assert_ne!(cache.removal_generation(), generation);
        assert!(cached(&bm).is_some_and(|b| Arc::ptr_eq(&b, &buf)));
        bm.check_cache_generation(cache.removal_generation());
        assert!(cached(&bm).is_none());
        // `ubo_contiguous_cache` preserves VA->PA and the fresh buffer stamped
        // at the new `removal_generation`; clearing its buffer handles (simulating
        // an older entry refreshed after removal) re-populates `phys_buf_cache`.
        bm.ubo_contiguous_cache.drop_buffers_except(u64::MAX);
        translate(&mut bm, &mut cache, 0x4000, 0x3000);
        let replaced = cached(&bm).expect("cached again");
        assert!(replaced.fully_contains(0x14000, 0x3000));
        assert!(!Arc::ptr_eq(&replaced, &buf));
    }

    #[test]
    fn multi_range_ubo_does_not_evict_cached_slot_bufs() {
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x40000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        // Create one distinct single-range physical buffer for each way.
        let addrs: [u64; CACHED_SLOT_WAYS] = std::array::from_fn(|i| 0x1000 + (i as u64) * 0x2000);
        for &addr in &addrs {
            cache.create_buffer(addr, 0x1000, BufferStage::Fragment);
        }
        // Plus a non-contiguous 2-subrange UBO.
        let multi = MultiRange::new(vec![
            MemoryRange::new(0x20000, 0x1000),
            MemoryRange::new(0x24000, 0x1000),
        ]);
        cache.create_buffer_from_range(&multi, BufferStage::Fragment);

        let mut slot = CachedSlot::default();
        let mut phys_cache = PhysBufCache::new();
        let cache_gen = cache.removal_generation();
        let seq = cache.sequence_number();

        for &addr in &addrs {
            let single = MultiRange::single(addr, 0x100);
            let br = slot.resolve(
                &single,
                &cache,
                &mut phys_cache,
                BufferStage::Fragment,
                false,
                false,
                BOUND_KIND_UBO,
                cache_gen,
                seq,
                u64::MAX,
            );
            assert_ne!(br.handle, ryujinx_graphics_gal::BufferHandle::NULL);
        }
        // All of them must be resident in the LRU.
        assert!(slot.bufs.iter().all(Option::is_some));
        let resident_ptrs: Vec<usize> = slot
            .bufs
            .iter()
            .map(|b| Arc::as_ptr(b.as_ref().unwrap()) as usize)
            .collect();

        // Resolving a genuine multi-range UBO must NOT wipe `slot.bufs`, while
        // still clearing the active single-range descriptor.
        let multi_br = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache_gen,
            seq,
            u64::MAX,
        );
        assert_ne!(multi_br.handle, ryujinx_graphics_gal::BufferHandle::NULL);
        assert_eq!(slot.last_addr, u64::MAX);
        assert_eq!(slot.last_size, 0);
        assert_eq!(slot.sync_seq, i32::MIN);
        assert!(slot.last_multi.is_some());
        let after_ptrs: Vec<usize> = slot
            .bufs
            .iter()
            .map(|b| Arc::as_ptr(b.as_ref().expect("buf must survive multi-range UBO")) as usize)
            .collect();
        assert_eq!(after_ptrs, resident_ptrs);

        // Returning to the oldest of the single-range buffers promotes the last way
        // without needing `phys_cache` or `BufferCache`.
        phys_cache.clear();
        let oldest = MultiRange::single(addrs[0], 0x100);
        let oldest_buf = cache.find_buffer_arc(addrs[0], 0x100).unwrap();
        let promoted = slot.resolve(
            &oldest,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache_gen,
            seq,
            u64::MAX,
        );
        assert_eq!(promoted.handle, oldest_buf.handle());
        assert!(Arc::ptr_eq(slot.bufs[0].as_ref().unwrap(), &oldest_buf));
        assert_eq!(phys_cache.recent.ranges, [NO_BUF_RANGE; PHYS_BUF_MRU_LEN]);
    }

    #[test]
    fn multi_range_readonly_ubo_collapses_to_sub0_when_sync_limit_fits() {
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x20000);
        phys.write_untracked(0x1000, &[0xDE, 0xAD, 0xBE, 0xEF]);
        phys.write_untracked(0x5000, &[0x11, 0x22, 0x33, 0x44]);

        let mut cache = BufferCache::new(Arc::clone(&renderer), phys, ctx);
        let multi = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x5000, 0x1000),
        ]);
        cache.create_buffer_from_range(&multi, BufferStage::Fragment);

        let phys_sub0 = cache.find_buffer_arc(0x1000, 0x1000).unwrap();
        let stitched = cache.get_buffer_range_from_multi(&multi, BufferStage::Fragment, false);
        assert_ne!(phys_sub0.handle(), stitched.handle);

        let mut slot = CachedSlot::default();
        let mut phys_cache = PhysBufCache::new();
        let cache_gen = cache.removal_generation();
        let seq = cache.sequence_number();

        // Static read limit inside sub-range 0 collapses onto the physical buffer fast path.
        let collapsed = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache_gen,
            seq,
            256,
        );
        assert_eq!(collapsed.handle, phys_sub0.handle());
        assert_eq!(collapsed.offset, 0);
        assert!(collapsed.size >= 256);
        assert_eq!(collapsed.size, 0x1000);
        assert!(slot.last_multi.is_none());
        assert!(Arc::ptr_eq(slot.bufs[0].as_ref().unwrap(), &phys_sub0));
        assert_eq!(
            renderer.get_buffer_data(collapsed.handle, collapsed.offset, 4),
            vec![0xDE, 0xAD, 0xBE, 0xEF]
        );

        // Exact boundary (`sync_limit == sub0.size()`) also collapses cleanly.
        let exact_bound = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache_gen,
            seq,
            0x1000,
        );
        assert_eq!(exact_bound.handle, phys_sub0.handle());
        assert_eq!(exact_bound.size, 0x1000);

        // `sync_limit == 0` stays safe and does NOT collapse.
        let zero_limit = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache_gen,
            seq,
            0,
        );
        assert_eq!(zero_limit.handle, stitched.handle);

        // `sync_limit > sub0.size()` must use the stitched multi-range buffer.
        let overflow_limit = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache_gen,
            seq,
            0x1001,
        );
        assert_eq!(overflow_limit.handle, stitched.handle);

        // Aligned (SSBO) or write bindings must never collapse to sub-range 0.
        let ssbo_aligned = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            true,
            BOUND_KIND_SSBO,
            cache_gen,
            seq,
            256,
        );
        assert_eq!(ssbo_aligned.handle, stitched.handle);

        let write_multi = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            true,
            false,
            BOUND_KIND_UBO,
            cache_gen,
            seq,
            256,
        );
        assert_eq!(write_multi.handle, stitched.handle);

        // Leading unmapped sub-range 0 must NOT collapse.
        let leading_unmapped = MultiRange::new(vec![
            MemoryRange::unmapped(0x1000),
            MemoryRange::new(0x5000, 0x1000),
        ]);
        assert!(!CachedSlot::can_collapse_sub0(
            &leading_unmapped,
            false,
            false,
            256
        ));
    }

    #[test]
    fn genuine_multi_range_slot_caches_and_invalidates_on_dirty_seq_and_gen() {
        use std::sync::atomic::Ordering;

        use crate::memory::PhysicalMemory;
        use crate::memory::buffer::tests_support::{
            MockContextOps, MockCpuMemory, MockRendererOps,
        };
        use crate::memory::buffer::{BufferContextOps, BufferRendererOps};

        let renderer: Arc<dyn BufferRendererOps> = Arc::new(MockRendererOps::new());
        let phys = Arc::new(PhysicalMemory::new(Box::new(MockCpuMemory::new(0x20000))));
        let ctx_concrete = Arc::new(MockContextOps::new());
        ctx_concrete.sequence_number.store(1, Ordering::Relaxed);
        let ctx_cloned = Arc::clone(&ctx_concrete);
        let ctx: Arc<dyn BufferContextOps> = ctx_cloned;

        phys.write_untracked(0x1000, &[0x11, 0x22, 0x33, 0x44]);
        phys.write_untracked(0x5000, &[0xAA, 0xBB, 0xCC, 0xDD]);

        let mut cache = BufferCache::new(Arc::clone(&renderer), Arc::clone(&phys), ctx);
        let multi = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x5000, 0x1000),
        ]);
        cache.create_buffer_from_range(&multi, BufferStage::Fragment);

        let mut slot = CachedSlot::default();
        let mut phys_cache = PhysBufCache::new();

        // 1. Cold miss populates `last_multi`.
        let first = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            cache.sequence_number(),
            u64::MAX,
        );
        let first_mrb = Arc::clone(
            &slot
                .last_multi
                .as_ref()
                .expect("last_multi cached")
                .multi_buf,
        );
        assert_eq!(first.handle, first_mrb.handle());
        assert_eq!(
            renderer.get_buffer_data(first.handle, 0, 4),
            vec![0x11, 0x22, 0x33, 0x44]
        );
        assert_eq!(
            renderer.get_buffer_data(first.handle, 0x1000, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD]
        );

        // 2. Repeated draw with identical `(cache_gen, seq, global_fdg)` hits `last_multi`.
        let second = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            cache.sequence_number(),
            u64::MAX,
        );
        assert_eq!(second, first);
        assert!(Arc::ptr_eq(
            &slot.last_multi.as_ref().unwrap().multi_buf,
            &first_mrb
        ));

        // 3. `force_dirty` within the same sequence invalidates `kind_fdg` and uploads.
        let fdg_before = slot.last_multi.as_ref().unwrap().kind_fdg;
        phys.write_untracked(0x5000, &[0x55, 0x66, 0x77, 0x88]);
        cache.force_dirty(0x5000, 4);
        let after_fdg = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            cache.sequence_number(),
            u64::MAX,
        );
        assert_eq!(after_fdg, first);
        assert!(slot.last_multi.as_ref().unwrap().kind_fdg > fdg_before);
        assert_eq!(
            renderer.get_buffer_data(after_fdg.handle, 0x1000, 4),
            vec![0x55, 0x66, 0x77, 0x88]
        );

        // 4. Sequence-number advance with tracked CPU write invalidates `sync_seq` and uploads.
        phys.write_untracked(0x1000, &[0x99, 0x88, 0x77, 0x66]);
        phys.cpu_memory()
            .signal_memory_tracking(0x1000, 4, true, false, None);
        ctx_concrete.sequence_number.store(2, Ordering::Relaxed);
        let after_seq = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            cache.sequence_number(),
            u64::MAX,
        );
        assert_eq!(after_seq, first);
        assert_eq!(slot.last_multi.as_ref().unwrap().sync_seq, 2);
        assert_eq!(
            renderer.get_buffer_data(after_seq.handle, 0, 4),
            vec![0x99, 0x88, 0x77, 0x66]
        );

        // 5. External virtual write updates `modification_sequence_number` / `virtual_mod_seq`.
        let mod_before = slot.last_multi.as_ref().unwrap().mod_seq;
        let _ = cache.get_buffer_range_multi_cached(
            &multi,
            BufferStage::Compute,
            true,
            0,
            cache.sequence_number(),
        );
        let after_vmod = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            cache.sequence_number(),
            u64::MAX,
        );
        assert_eq!(after_vmod, first);
        assert!(slot.last_multi.as_ref().unwrap().mod_seq > mod_before);

        // 6. `cache_gen` bump (physical merge rewiring the stitched MultiRangeBuffer
        //    in-place) invalidates `last_multi`'s stale `cache_gen`, preserves the
        //    stitched host handle and `Arc`, and keeps synced data intact.
        let gen_before = cache.removal_generation();
        cache.create_buffer(0x0000, 0x3000, BufferStage::Compute);
        assert!(cache.removal_generation() > gen_before);
        let after_gen = slot.resolve(
            &multi,
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            cache.sequence_number(),
            u64::MAX,
        );
        assert_eq!(after_gen.handle, first.handle);
        let new_mrb = &slot.last_multi.as_ref().unwrap().multi_buf;
        assert!(Arc::ptr_eq(new_mrb, &first_mrb));
        assert_eq!(
            slot.last_multi.as_ref().unwrap().cache_gen,
            cache.removal_generation()
        );
        assert_eq!(
            renderer.get_buffer_data(after_gen.handle, 0, 4),
            vec![0x99, 0x88, 0x77, 0x66]
        );
        assert_eq!(
            renderer.get_buffer_data(after_gen.handle, 0x1000, 4),
            vec![0x55, 0x66, 0x77, 0x88]
        );

        // 7. `sync_only` on a cached genuine multi-range slot uploads dirty sub-ranges
        //    and refreshes `last_multi`'s `kind_fdg`.
        let fdg_before_sync = slot.last_multi.as_ref().unwrap().kind_fdg;
        phys.write_untracked(0x5000, &[0xCA, 0xFE, 0xBA, 0xBE]);
        cache.force_dirty(0x5000, 4);
        slot.sync_only(
            &multi,
            &cache,
            cache.removal_generation(),
            cache.sequence_number(),
            u64::MAX,
        );
        assert!(slot.last_multi.as_ref().unwrap().kind_fdg > fdg_before_sync);
        assert_eq!(
            renderer.get_buffer_data(after_gen.handle, 0x1000, 4),
            vec![0xCA, 0xFE, 0xBA, 0xBE]
        );
    }

    #[test]
    fn ubo_contiguous_cache_hits_on_ring_advances_invalidates_and_matches_uncached() {
        use crate::memory::PhysicalMemory;
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::{MockCpuMemory, MockRendererOps};
        use crate::memory::buffer::{BufferContextOps, BufferRendererOps};
        use std::sync::atomic::Ordering;

        struct FrameMockContextOps {
            frame_number: AtomicU64,
        }
        impl BufferContextOps for FrameMockContextOps {
            fn sync_number(&self) -> u64 {
                0
            }
            fn sequence_number(&self) -> i32 {
                0
            }
            fn register_sync_action(
                &self,
                _action: Box<dyn crate::synchronization::SyncActionHandler + Send>,
            ) {
            }
            fn register_buffer_migration(
                &self,
                _migration: Arc<crate::memory::buffer_migration::BufferMigration>,
            ) {
            }
            fn frame_number(&self) -> u64 {
                self.frame_number.load(Ordering::Relaxed)
            }
        }

        const RING_VA: u64 = 0x1_0000_0000;
        const RING_PA: u64 = 0x10000;
        const SPLIT_VA: u64 = 0x2_0000_0000;

        let renderer: Arc<dyn BufferRendererOps> = Arc::new(MockRendererOps::new());
        let phys = Arc::new(PhysicalMemory::new(Box::new(MockCpuMemory::new(0x10_0000))));
        let ctx_concrete = Arc::new(FrameMockContextOps {
            frame_number: AtomicU64::new(10),
        });
        let ctx_cloned = Arc::clone(&ctx_concrete);
        let ctx: Arc<dyn BufferContextOps> = ctx_cloned;

        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        // 128 KiB contiguous ring buffer pool.
        mm.map(RING_PA, RING_VA, 0x20000, PteKind::Pitch);
        // Non-contiguous 16 KiB UBO spanning two disjoint physical spans.
        mm.map(0x40000, SPLIT_VA, 0x2000, PteKind::Pitch);
        mm.map(0x60000, SPLIT_VA + 0x2000, 0x2000, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, phys, ctx);
        // Pre-create a 64 KiB physical buffer simulating an active UBO ring pool.
        cache.create_buffer(RING_PA, 0x10000, BufferStage::Fragment);
        let ring_buf = cache.find_buffer_arc(RING_PA, 0x10000).unwrap();
        let mut bm = BufferManager::new();

        // 1. Cold miss on the first ring-buffer UBO bind populates the cache.
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 0, RING_VA, 0x100);
        assert_eq!(bm.ubo_contiguous_cache.misses, 1);
        assert_eq!(bm.ubo_contiguous_cache.hits, 0);
        assert_eq!(bm.ubo_contiguous_cache.extensions, 0);
        assert_eq!(bm.get_graphics_uniform_buffer_address(4, 0), RING_PA);

        // 2. Advances within page 0 hit directly with 0 misses and 0 extensions.
        for step in 1u64..16 {
            let va = RING_VA + step * 0x100;
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 0, va, 0x100);
            let expected = mm.get_physical_regions(va, 0x100);
            assert_eq!(bm.get_uniform_buffer_bounds(false, 4, 0).range, expected);
        }
        assert_eq!(bm.ubo_contiguous_cache.misses, 1);
        assert_eq!(bm.ubo_contiguous_cache.hits, 15);
        assert_eq!(bm.ubo_contiguous_cache.extensions, 0);

        // 3. Advancing past page 0 inside the same 64 KiB Buffer extends the tail
        //    adaptively (0 cold misses), and subsequent advances hit directly.
        let mut expected_hits = 15u64;
        for page in 1u64..16 {
            let va = RING_VA + page * 0x1000;
            let before_ext = bm.ubo_contiguous_cache.extensions;
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 0, va, 0x400);
            let expected = mm.get_physical_regions(va, 0x400);
            assert_eq!(bm.get_uniform_buffer_bounds(false, 4, 0).range, expected);
            if bm.ubo_contiguous_cache.extensions == before_ext {
                expected_hits += 1;
            }
        }
        assert_eq!(bm.ubo_contiguous_cache.misses, 1);
        assert!(bm.ubo_contiguous_cache.extensions >= 1);
        assert_eq!(bm.ubo_contiguous_cache.hits, expected_hits);

        // 4. Wrapping back across the whole 64 KiB ring buffer hits 100% with
        //    0 misses and 0 extensions (and updates `last_used_frame` on frame advance).
        let ext_before_wrap = bm.ubo_contiguous_cache.extensions;
        ctx_concrete.frame_number.store(11, Ordering::Relaxed);
        for step in 0u64..32 {
            let va = RING_VA + step * 0x400;
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 1, va, 0x1000);
            let expected = mm.get_physical_regions(va, 0x1000);
            assert_eq!(bm.get_uniform_buffer_bounds(false, 0, 1).range, expected);
        }
        assert_eq!(bm.ubo_contiguous_cache.misses, 1);
        assert_eq!(bm.ubo_contiguous_cache.extensions, ext_before_wrap);
        assert_eq!(bm.ubo_contiguous_cache.hits, expected_hits + 32);
        assert_eq!(ring_buf.last_used_frame(), 11);

        // 5. Non-contiguous UBO falls back cleanly and matches uncached translation.
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 2, SPLIT_VA, 0x4000);
        let expected_split = mm.get_physical_regions(SPLIT_VA, 0x4000);
        assert_eq!(expected_split.count(), 2);
        assert_eq!(
            bm.get_uniform_buffer_bounds(false, 4, 2).range,
            expected_split
        );

        // 6. `remap_gen` bump invalidates the cache immediately.
        let misses_before_remap = bm.ubo_contiguous_cache.misses;
        mm.map(0x50000, RING_VA + 0x2000, 0x1000, PteKind::Pitch);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 0, RING_VA + 0x2000, 0x100);
        assert_eq!(bm.ubo_contiguous_cache.misses, misses_before_remap + 1);
        assert_eq!(bm.get_graphics_uniform_buffer_address(4, 0), 0x50000);
        // Spanning across the remapped page falls back to a multi-range UBO.
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 0, RING_VA + 0x1000, 0x2000);
        assert_eq!(
            bm.get_uniform_buffer_bounds(false, 4, 0).range,
            mm.get_physical_regions(RING_VA + 0x1000, 0x2000)
        );
        assert_eq!(bm.get_uniform_buffer_bounds(false, 4, 0).range.count(), 2);

        // 7. `buf_cache_gen` bump (via buffer merge) preserves VA->PA hits while
        // refreshing to the new merged `Arc<Buffer>`.
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 3, RING_VA, 0x100);
        let hits_before_merge = bm.ubo_contiguous_cache.hits;
        let misses_before_merge = bm.ubo_contiguous_cache.misses;
        let old_gen = cache.removal_generation();
        cache.create_buffer(RING_PA + 0xF000, 0x4000, BufferStage::Compute);
        assert_ne!(cache.removal_generation(), old_gen);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 3, RING_VA + 0x100, 0x100);
        assert_eq!(bm.ubo_contiguous_cache.hits, hits_before_merge + 1);
        assert_eq!(bm.ubo_contiguous_cache.misses, misses_before_merge);
        assert_eq!(
            bm.get_graphics_uniform_buffer_address(4, 3),
            RING_PA + 0x100
        );

        // 8. 32 distinct regions fit simultaneously and CLOCK eviction handles 33+.
        for i in 0u64..34 {
            let va = 0x3_0000_0000 + i * 0x2000;
            let pa = 0x70000 + i * 0x1000;
            mm.map(pa, va, 0x1000, PteKind::Pitch);
        }
        for i in 0u64..32 {
            let va = 0x3_0000_0000 + i * 0x2000;
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 4, va, 0x100);
        }
        let hits_32 = bm.ubo_contiguous_cache.hits;
        let misses_32 = bm.ubo_contiguous_cache.misses;
        for i in 0u64..32 {
            let va = 0x3_0000_0000 + i * 0x2000 + 0x100;
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 4, va, 0x100);
        }
        assert_eq!(bm.ubo_contiguous_cache.hits, hits_32 + 32);
        assert_eq!(bm.ubo_contiguous_cache.misses, misses_32);
        // 33rd and 34th regions evict via CLOCK without panicking and translate accurately.
        for i in 32u64..34 {
            let va = 0x3_0000_0000 + i * 0x2000;
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 4, va, 0x100);
            assert_eq!(
                bm.get_graphics_uniform_buffer_address(4, 4),
                0x70000 + i * 0x1000
            );
        }
    }

    #[test]
    fn cached_slot_ring_advance_skips_redundant_sync_and_catches_inline_dirty() {
        use crate::memory::PhysicalMemory;
        use crate::memory::buffer::tests_support::{
            MockContextOps, MockCpuMemory, MockRendererOps,
        };
        use crate::memory::buffer::{BufferContextOps, BufferRendererOps};
        use std::sync::atomic::Ordering;

        let renderer: Arc<dyn BufferRendererOps> = Arc::new(MockRendererOps::new());
        let phys = Arc::new(PhysicalMemory::new(Box::new(MockCpuMemory::new(0x20000))));
        let ctx_concrete = Arc::new(MockContextOps::new());
        ctx_concrete.sequence_number.store(1, Ordering::Relaxed);
        let ctx_cloned = Arc::clone(&ctx_concrete);
        let ctx: Arc<dyn BufferContextOps> = ctx_cloned;

        phys.write_untracked(0x4000, &[0x11, 0x22, 0x33, 0x44]);
        phys.write_untracked(0x6000, &[0xAA, 0xBB, 0xCC, 0xDD]);

        let mut cache = BufferCache::new(Arc::clone(&renderer), Arc::clone(&phys), ctx);
        cache.create_buffer(0x4000, 0x4000, BufferStage::Fragment);
        // Sync all pages once so the entire 16 KiB buffer starts clean for seq=1.
        cache.synchronize_buffer_range(0x4000, 0x4000);

        let mut slot = CachedSlot::default();
        let mut phys_cache = PhysBufCache::new();

        let r0 = slot.resolve(
            &MultiRange::single(0x4000, 0x100),
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            1,
            0x100,
        );
        assert_eq!(r0.offset, 0);
        assert_eq!(slot.buf_clean_seq, 1);

        // Ring-buffer offset advances (`invalidate_range` + new offset in same Buffer)
        // preserve `buf_clean_seq` and resolve accurate offsets with zero dirty checks.
        slot.invalidate_range();
        assert_eq!(slot.buf_clean_seq, 1);
        let r1 = slot.resolve(
            &MultiRange::single(0x6000, 0x100),
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            1,
            0x100,
        );
        assert_eq!(r1.handle, r0.handle);
        assert_eq!(r1.offset, 0x2000);
        assert_eq!(slot.buf_clean_seq, 1);
        assert_eq!(
            renderer.get_buffer_data(r1.handle, r1.offset, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD]
        );

        // Inline `force_dirty` at 0x6000: resolving an UNRELATED offset (0x4100)
        // first must NOT leave `buf_clean_seq == 1` while 0x6000 is still pending!
        phys.write_untracked(0x6000, &[0xCA, 0xFE, 0xBA, 0xBE]);
        cache.force_dirty(0x6000, 4);
        slot.invalidate_range();
        let _ = slot.resolve(
            &MultiRange::single(0x4100, 0x100),
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            1,
            0x100,
        );
        assert_ne!(
            slot.buf_clean_seq, 1,
            "pending inline dirty elsewhere in the buffer must clear buf_clean_seq"
        );

        // Moving to 0x6000 in the same sequence flushes the pending inline dirty
        // and restores `buf_clean_seq == 1`.
        slot.invalidate_range();
        let r2 = slot.resolve(
            &MultiRange::single(0x6000, 0x100),
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            1,
            0x100,
        );
        assert_eq!(
            renderer.get_buffer_data(r2.handle, r2.offset, 4),
            vec![0xCA, 0xFE, 0xBA, 0xBE]
        );
        assert_eq!(slot.buf_clean_seq, 1);

        // Advancing `cur_seq` invalidates `buf_clean_seq` and uploads tracked CPU writes.
        phys.write_untracked(0x6000, &[0xDE, 0xAD, 0xBE, 0xEF]);
        phys.cpu_memory()
            .signal_memory_tracking(0x6000, 4, true, false, None);
        ctx_concrete.sequence_number.store(2, Ordering::Relaxed);
        slot.invalidate_range();
        let r3 = slot.resolve(
            &MultiRange::single(0x6000, 0x100),
            &cache,
            &mut phys_cache,
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            2,
            0x100,
        );
        assert_eq!(
            renderer.get_buffer_data(r3.handle, r3.offset, 4),
            vec![0xDE, 0xAD, 0xBE, 0xEF]
        );
        assert_eq!(slot.buf_clean_seq, 2);
    }

    #[test]
    fn updating_many_uniform_buffers_only_revisits_their_slots() {
        use crate::engine::test_utils::MockRenderer;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;

        // More buffers than any fixed number of recent updates would cover.
        const PER_STAGE: usize = 6;
        const STAGES: [usize; 2] = [0, 4];
        let offset_of =
            |stage_pos: usize, slot: usize| 0x1000 * (stage_pos * PER_STAGE + slot) as u64;

        let (mut bm, mut cache, mm) = make_geometry();
        let mut constant_buffer_bindings = vec![vec![]; constants::SHADER_STAGES];
        for (pos, stage) in STAGES.into_iter().enumerate() {
            for slot in 0..PER_STAGE {
                let offset = offset_of(pos, slot);
                cache.create_buffer(0x10000 + offset, 0x1000, BufferStage::Fragment);
                let va = GEOMETRY_VA + offset;
                bm.set_graphics_uniform_buffer(&mut cache, &mm, stage, slot, va, 0x100);
                let binding = (pos * PER_STAGE + slot) as i32;
                constant_buffer_bindings[stage].push(BufferDescriptor::new(0, binding, slot as u8));
            }
        }
        bm.set_graphics_buffer_bindings(&CachedShaderBindings {
            texture_bindings: vec![],
            image_bindings: vec![],
            constant_buffer_bindings,
            storage_buffer_bindings: vec![vec![]; constants::SHADER_STAGES],
            texture_counts: vec![],
            max_texture_binding: -1,
            max_image_binding: -1,
        });

        let mut support = SupportBufferUpdater::new();
        let caps = Capabilities::default();
        let mut commit = |bm: &mut BufferManager, cache: &mut BufferCache| {
            bm.commit_graphics_bindings(&MockRenderer, cache, &caps, false, &mut support);
        };
        let changed = |bm: &BufferManager, cache: &BufferCache| {
            let mut changed = Vec::new();
            for stage in STAGES {
                for slot in 0..PER_STAGE {
                    if !bm.gp_uniform_buffers[stage].cached[slot].is_unchanged(
                        cache.removal_generation(),
                        cache.sequence_number(),
                        0x100,
                    ) {
                        changed.push((stage, slot));
                    }
                }
            }
            changed
        };

        commit(&mut bm, &mut cache);
        assert_eq!(changed(&bm, &cache), []);

        // One update more than the old fast path was able to handle, up to more
        // than four of them.
        for updated in [
            vec![(0, 1), (4, 2)],
            vec![(0, 0), (0, 3), (0, 5), (4, 0), (4, 4), (4, 5)],
        ] {
            for &(stage, slot) in &updated {
                let pos = usize::from(stage == STAGES[1]);
                cache.force_dirty(0x10000 + offset_of(pos, slot), 0x10);
            }
            assert_eq!(changed(&bm, &cache), updated);
            commit(&mut bm, &mut cache);
            assert_eq!(changed(&bm, &cache), []);
        }

        // What was synchronized for another sequence number or for another buffer
        // cache generation says nothing about the current one.
        let slot = &bm.gp_uniform_buffers[0].cached[0];
        let (generation, sequence) = (cache.removal_generation(), cache.sequence_number());
        assert!(slot.is_unchanged(generation, sequence, 0x100));
        assert!(!slot.is_unchanged(generation, sequence.wrapping_add(1), 0x100));
        assert!(!slot.is_unchanged(generation.wrapping_add(1), sequence, 0x100));
        assert!(!CachedSlot::default().is_unchanged(generation, sequence, 0x100));
    }

    #[test]
    fn set_graphics_buffer_bindings_tracks_nonempty_stages_and_skips_empty() {
        let mut bm = BufferManager::new();
        let empty = CachedShaderBindings {
            texture_bindings: vec![],
            image_bindings: vec![],
            constant_buffer_bindings: vec![vec![]; constants::SHADER_STAGES],
            storage_buffer_bindings: vec![vec![]; constants::SHADER_STAGES],
            texture_counts: vec![],
            max_texture_binding: -1,
            max_image_binding: -1,
        };
        bm.set_graphics_buffer_bindings_with_sizes(&empty, None);
        assert_eq!(bm.gp_storage_nonempty_stages, 0);
        assert_eq!(bm.gp_uniform_nonempty_stages, 0);
        assert!(!bm.gp_storage_buffers_dirty);
        assert!(!bm.gp_uniform_buffers_dirty);

        // VS (0) + FS (4) UBOs only, no SSBOs.
        let mut ubo_vs_fs = vec![vec![]; constants::SHADER_STAGES];
        ubo_vs_fs[0] = vec![BufferDescriptor::new(0, 1, 0)];
        ubo_vs_fs[4] = vec![BufferDescriptor::new(0, 2, 1)];
        let vs_fs_bindings = CachedShaderBindings {
            texture_bindings: vec![],
            image_bindings: vec![],
            constant_buffer_bindings: ubo_vs_fs,
            storage_buffer_bindings: vec![vec![]; constants::SHADER_STAGES],
            texture_counts: vec![],
            max_texture_binding: -1,
            max_image_binding: -1,
        };
        bm.set_graphics_buffer_bindings_with_sizes(&vs_fs_bindings, None);
        assert_eq!(bm.gp_storage_nonempty_stages, 0);
        assert_eq!(bm.gp_uniform_nonempty_stages, 0b1_0001);
        assert!(!bm.gp_storage_buffers_dirty);
        assert!(bm.gp_uniform_buffers_dirty);
        assert_eq!(bm.gp_uniform_dirty_stages, 0b1_0001);

        // Switching to a shader with FS SSBO updates `gp_storage_nonempty_stages`,
        // then switching back to empty clears it cleanly.
        let mut ssbo_fs = vec![vec![]; constants::SHADER_STAGES];
        ssbo_fs[4] = vec![BufferDescriptor::new(0, 3, 0)];
        let ssbo_bindings = CachedShaderBindings {
            texture_bindings: vec![],
            image_bindings: vec![],
            constant_buffer_bindings: vec![vec![]; constants::SHADER_STAGES],
            storage_buffer_bindings: ssbo_fs,
            texture_counts: vec![],
            max_texture_binding: -1,
            max_image_binding: -1,
        };
        bm.set_graphics_buffer_bindings_with_sizes(&ssbo_bindings, None);
        assert_eq!(bm.gp_storage_nonempty_stages, 0b1_0000);
        assert_eq!(bm.gp_uniform_nonempty_stages, 0);
        assert_eq!(bm.gp_uniform_buffers[0].count, 0);
        assert_eq!(bm.gp_uniform_buffers[4].count, 0);

        bm.set_graphics_buffer_bindings_with_sizes(&empty, None);
        assert_eq!(bm.gp_storage_nonempty_stages, 0);
        assert_eq!(bm.gp_storage_buffers[4].count, 0);
    }

    #[test]
    fn bindings_of_the_same_program_are_only_compared_once() {
        use crate::engine::test_utils::MockProgram;
        use crate::shader::{GpuChannelGraphicsState, ShaderSpecializationState};

        let program = |bindings: &[i32]| {
            let state = GpuChannelGraphicsState::default();
            let mut program = CachedShaderProgram::new(
                Arc::new(MockProgram),
                ShaderSpecializationState::new_graphics(&state, None, None),
                vec![None, None, None, None, None, None],
            );
            let mut uniform = vec![vec![]; constants::SHADER_STAGES];
            uniform[0] = bindings
                .iter()
                .map(|&binding| BufferDescriptor::new(0, binding, 0))
                .collect();
            program.bindings.constant_buffer_bindings = uniform;
            program.bindings.storage_buffer_bindings = vec![vec![]; constants::SHADER_STAGES];
            Arc::new(program)
        };
        // Whether the descriptors were compared, which restores the limit.
        let set =
            |bm: &mut BufferManager, program: &Arc<CachedShaderProgram>, sizes: Option<&[u32]>| {
                bm.gp_uniform_buffers[0].sync_limits[0] = 1;
                bm.set_graphics_program_buffer_bindings(program, sizes);
                bm.gp_uniform_buffers[0].sync_limits[0] != 1
            };
        let mut bm = BufferManager::new();
        let (first, second) = (program(&[1]), program(&[2, 3]));

        assert!(set(&mut bm, &first, None));
        assert!(!set(&mut bm, &first, None));
        assert!(set(&mut bm, &second, None));
        assert_eq!(bm.gp_uniform_buffers[0].count, 2);
        assert!(set(&mut bm, &first, None));
        assert_eq!(bm.gp_uniform_buffers[0].count, 1);

        // The sizes may only be known later on.
        let sizes = [0, 64, 128];
        assert!(set(&mut bm, &first, Some(&sizes)));
        assert_eq!(bm.gp_uniform_buffers[0].sync_limits[0], 64);
        assert!(!set(&mut bm, &first, Some(&sizes)));
        assert!(set(&mut bm, &first, Some(&sizes[..2])));
        assert!(set(&mut bm, &first, None));

        // Everything else that changes the bindings.
        bm.rebind();
        assert!(set(&mut bm, &first, None));
        bm.set_graphics_buffer_bindings(&second.bindings);
        assert!(set(&mut bm, &first, None));
        assert_eq!(bm.gp_uniform_buffers[0].bindings[0].binding, 1);

        // Another program never has the address of the last one.
        for binding in 4..8 {
            let last = program(&[binding]);
            assert!(set(&mut bm, &last, None));
            assert_eq!(bm.gp_uniform_buffers[0].bindings[0].binding, binding);
        }

        // Neither few nor many programs that take turns are mistaken for being set.
        const COUNT: usize = 256;
        let programs: Vec<_> = (10..10 + COUNT as i32 + 2)
            .map(|binding| program(&[binding]))
            .collect();
        for count in [2, COUNT, programs.len()] {
            for _ in 0..3 {
                for (binding, program) in (10..).zip(&programs[..count]) {
                    assert!(set(&mut bm, program, None));
                    assert_eq!(bm.gp_uniform_buffers[0].bindings[0].binding, binding);
                    assert!(!set(&mut bm, program, None));
                }
            }
        }

        // The stages without descriptors are remembered as well.
        let empty = program(&[]);
        for _ in 0..2 {
            assert!(set(&mut bm, &empty, None));
            assert_eq!(bm.gp_uniform_nonempty_stages, 0);
            assert_eq!(bm.gp_uniform_buffers[0].count, 0);
            assert!(set(&mut bm, &second, None));
            assert_eq!(bm.gp_uniform_nonempty_stages, 1);
            assert_eq!(bm.gp_uniform_buffers[0].count, 2);
        }
    }

    #[test]
    fn ib_covering_fast_path_advances_offsets_updates_type_and_falls_back() {
        use crate::engine::test_utils::MockRenderer;
        use crate::memory::PteKind;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;

        let (mut bm, mut cache, mm) = make_geometry();
        // Pre-create a 32 KiB covering physical buffer at 0x10000..0x18000, and
        // map a non-contiguous page immediately after GEOMETRY_VA + 0x8000.
        cache.create_buffer(0x10000, 0x8000, BufferStage::IndexBuffer);
        mm.map(0x28000, GEOMETRY_VA + 0x8000, 0x2000, PteKind::Pitch);

        let mut support = SupportBufferUpdater::new();
        let caps = Capabilities::default();

        // 1. Initial bind populates `ib_contiguous_cache`.
        bm.set_index_buffer(&mut cache, &mm, GEOMETRY_VA, 0x400, IndexType::UShort);
        assert_eq!(bm.ib_contiguous_cache.misses, 1);
        assert_eq!(bm.ib_contiguous_cache.hits, 0);
        assert_eq!(bm.index_buffer.range, MultiRange::single(0x10000, 0x400));
        bm.commit_graphics_bindings(&MockRenderer, &mut cache, &caps, true, &mut support);
        let (ib0, ty0) = bm.last_bound_ib.expect("IB bound");
        assert_eq!((ib0.offset, ib0.size, ty0), (0, 0x400, IndexType::UShort));

        // 2. Advancing offset inside page 0 hits `ib_contiguous_cache` with 0 misses
        //    and updates host IB offset accurately.
        bm.set_index_buffer(
            &mut cache,
            &mm,
            GEOMETRY_VA + 0x400,
            0x400,
            IndexType::UShort,
        );
        assert_eq!(bm.ib_contiguous_cache.misses, 1);
        assert_eq!(bm.ib_contiguous_cache.hits, 1);
        assert!(bm.index_buffer_dirty);
        assert_eq!(bm.index_buffer.range, MultiRange::single(0x10400, 0x400));
        bm.commit_graphics_bindings(&MockRenderer, &mut cache, &caps, true, &mut support);
        let (ib1, ty1) = bm.last_bound_ib.expect("IB bound");
        assert_eq!(ib1.handle, ib0.handle);
        assert_eq!(
            (ib1.offset, ib1.size, ty1),
            (0x400, 0x400, IndexType::UShort)
        );

        // 3. Changing `IndexType` at the same offset marks dirty with 0 misses.
        bm.set_index_buffer(&mut cache, &mm, GEOMETRY_VA + 0x400, 0x400, IndexType::UInt);
        assert_eq!(bm.ib_contiguous_cache.misses, 1);
        assert!(bm.index_buffer_dirty);
        bm.commit_graphics_bindings(&MockRenderer, &mut cache, &caps, true, &mut support);
        let (ib2, ty2) = bm.last_bound_ib.expect("IB bound");
        assert_eq!((ib2.offset, ib2.size, ty2), (0x400, 0x400, IndexType::UInt));

        // 4. Advancing across pages 1..7 extends the covering tail once and hits
        //    for subsequent offsets within the 32 KiB covering pool.
        let mut hit_count = bm.ib_contiguous_cache.hits;
        for page in 1u64..8 {
            let va = GEOMETRY_VA + page * 0x1000;
            let ext_before = bm.ib_contiguous_cache.extensions;
            bm.set_index_buffer(&mut cache, &mm, va, 0x800, IndexType::UShort);
            assert_eq!(
                bm.index_buffer.range,
                MultiRange::single(0x10000 + page * 0x1000, 0x800)
            );
            if bm.ib_contiguous_cache.extensions == ext_before {
                hit_count += 1;
            }
        }
        assert_eq!(bm.ib_contiguous_cache.misses, 1);
        assert!(bm.ib_contiguous_cache.extensions >= 1);
        assert_eq!(bm.ib_contiguous_cache.hits, hit_count);

        // 5. Crossing the non-contiguous boundary falls back to a multi-range IB.
        bm.set_index_buffer(
            &mut cache,
            &mm,
            GEOMETRY_VA + 0x7800,
            0x1000,
            IndexType::UShort,
        );
        assert_eq!(bm.index_buffer_covering, ContiguousRange::NONE);
        assert_eq!(bm.index_buffer.range.count(), 2);
        assert_eq!(
            bm.index_buffer.range,
            mm.get_physical_regions(GEOMETRY_VA + 0x7800, 0x1000)
        );

        // 6. Remapping a page invalidates `ib_contiguous_cache` cleanly.
        let misses_before_remap = bm.ib_contiguous_cache.misses;
        mm.map(0x30000, GEOMETRY_VA + 0x1000, 0x1000, PteKind::Pitch);
        bm.set_index_buffer(
            &mut cache,
            &mm,
            GEOMETRY_VA + 0x1000,
            0x400,
            IndexType::UShort,
        );
        assert_eq!(bm.ib_contiguous_cache.misses, misses_before_remap + 1);
        assert_eq!(bm.index_buffer.range, MultiRange::single(0x30000, 0x400));

        // 7. `buf_cache_gen` bump (via merge) preserves IB VA->PA hits while
        // refreshing the backing physical buffer cleanly.
        bm.set_index_buffer(&mut cache, &mm, GEOMETRY_VA, 0x400, IndexType::UShort);
        let hits_before_merge = bm.ib_contiguous_cache.hits;
        let misses_before_merge = bm.ib_contiguous_cache.misses;
        let old_gen = cache.removal_generation();
        cache.create_buffer(0x17000, 0x4000, BufferStage::Compute);
        assert_ne!(cache.removal_generation(), old_gen);
        bm.set_index_buffer(
            &mut cache,
            &mm,
            GEOMETRY_VA + 0x200,
            0x400,
            IndexType::UShort,
        );
        assert_eq!(bm.ib_contiguous_cache.hits, hits_before_merge + 1);
        assert_eq!(bm.ib_contiguous_cache.misses, misses_before_merge);
        assert_eq!(bm.index_buffer.range, MultiRange::single(0x10200, 0x400));
    }

    #[test]
    fn vb_contiguous_cache_hits_on_pool_offsets_and_invalidates_on_remap_and_cache_gen() {
        use crate::engine::test_utils::MockRenderer;
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;

        let (_renderer, phys, ctx) = make_test_deps(0x40000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        const GEOMETRY_VA: u64 = 0x9000_0000;
        mm.map(0x10000, GEOMETRY_VA, 0x8000, PteKind::Pitch);
        mm.map(0x28000, GEOMETRY_VA + 0x8000, 0x2000, PteKind::Pitch);

        let mut cache = BufferCache::new(_renderer, phys, ctx);
        cache.create_buffer(0x10000, 0x8000, BufferStage::VertexBuffer);
        let mut bm = BufferManager::new();
        let caps = Capabilities::default();
        let mut support = SupportBufferUpdater::new();

        // 1. Cold miss populates `vb_contiguous_cache`.
        let remap_gen = mm.remap_generation();
        assert!(!bm.is_vb_region_cached_mapped(
            GEOMETRY_VA,
            0x400,
            remap_gen,
            cache.removal_generation()
        ));
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, GEOMETRY_VA, 0x400, 16, 0));
        assert_eq!(bm.vb_contiguous_cache.misses, 1);
        assert_eq!(bm.vb_contiguous_cache.hits, 0);
        // The same buffer, and a part of it, are known to be mapped from then on.
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, GEOMETRY_VA, 0x400, 16, 0));
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, GEOMETRY_VA, 0x200, 16, 0));
        assert_eq!(bm.vb_contiguous_cache.hits, 0);
        assert!(bm.is_vb_region_cached_mapped(
            GEOMETRY_VA + 0x400,
            0x400,
            remap_gen,
            cache.removal_generation()
        ));

        // 2. Offset advance inside page 0 hits `vb_contiguous_cache` with 0 misses.
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, GEOMETRY_VA + 0x400, 0x400, 16, 0));
        assert_eq!(bm.vb_contiguous_cache.misses, 1);
        assert_eq!(bm.vb_contiguous_cache.hits, 1);
        assert_eq!(
            bm.vertex_buffers[0].range,
            MultiRange::single(0x10400, 0x400)
        );
        bm.commit_graphics_bindings(&MockRenderer, &mut cache, &caps, false, &mut support);

        // 3. Forward extension across pages 1..7 inside the 32 KiB covering pool.
        for page in 1u64..8 {
            bm.set_vertex_buffer(
                &mut cache,
                &mm,
                0,
                GEOMETRY_VA + page * 0x1000,
                0x800,
                16,
                0,
            );
            assert_eq!(
                bm.vertex_buffers[0].range,
                MultiRange::single(0x10000 + page * 0x1000, 0x800)
            );
        }
        assert_eq!(bm.vb_contiguous_cache.misses, 1);
        assert!(bm.vb_contiguous_cache.extensions >= 1);

        // 4. Remap invalidates `is_vb_region_cached_mapped` and `vb_contiguous_cache`.
        let misses_before = bm.vb_contiguous_cache.misses;
        mm.map(0x30000, GEOMETRY_VA + 0x1000, 0x1000, PteKind::Pitch);
        assert!(!bm.is_vb_region_cached_mapped(
            GEOMETRY_VA + 0x1000,
            0x400,
            mm.remap_generation(),
            cache.removal_generation(),
        ));
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, GEOMETRY_VA + 0x1000, 0x400, 16, 0));
        assert_eq!(bm.vb_contiguous_cache.misses, misses_before + 1);
        assert_eq!(
            bm.vertex_buffers[0].range,
            MultiRange::single(0x30000, 0x400)
        );

        // 5. `cache_gen` bump (buffer merge) preserves VA->PA mapped status.
        let old_gen = cache.removal_generation();
        cache.create_buffer(0x17000, 0x4000, BufferStage::Compute);
        assert_ne!(cache.removal_generation(), old_gen);
        assert!(bm.is_vb_region_cached_mapped(
            GEOMETRY_VA + 0x1000,
            0x400,
            mm.remap_generation(),
            cache.removal_generation(),
        ));
    }

    #[test]
    fn multi_buf_cache_hits_across_rotations_and_validates_all_four_generations() {
        use crate::memory::PhysicalMemory;
        use crate::memory::buffer::tests_support::{
            MockContextOps, MockCpuMemory, MockRendererOps,
        };
        use crate::memory::buffer::{BufferContextOps, BufferRendererOps};
        use std::sync::atomic::Ordering;

        let renderer: Arc<dyn BufferRendererOps> = Arc::new(MockRendererOps::new());
        let cpu = Box::new(MockCpuMemory::new(0x40000));
        let phys = Arc::new(PhysicalMemory::new(cpu));
        let ctx_concrete = Arc::new(MockContextOps::new());
        ctx_concrete.sequence_number.store(1, Ordering::Relaxed);
        let ctx: Arc<dyn BufferContextOps> = ctx_concrete.clone();

        let mut cache = BufferCache::new(Arc::clone(&renderer), Arc::clone(&phys), ctx);

        // Create 4 distinct non-contiguous multi-range UBOs (A, B, C, D).
        let ranges: Vec<MultiRange> = (0..4u64)
            .map(|i| {
                let p0 = 0x1000 + i * 0x4000;
                let p1 = 0x3000 + i * 0x4000;
                phys.write_untracked(p0, &((i as u32 + 1).to_le_bytes()));
                phys.write_untracked(p1, &((i as u32 + 0x10).to_le_bytes()));
                let r = MultiRange::new(vec![
                    MemoryRange::new(p0, 0x1000),
                    MemoryRange::new(p1, 0x1000),
                ]);
                cache.create_buffer_from_range(&r, BufferStage::Fragment);
                r
            })
            .collect();

        let mut slot = CachedSlot::default();
        let mut phys_cache = PhysBufCache::new();
        let mut multi_cache: Box<[Option<CachedMultiSlot>; MULTI_BUF_CACHE_LEN]> =
            boxed_array(|| None);

        // 1. Cold pass rotates A -> B -> C -> D and populates `multi_cache`.
        let mut expected = Vec::new();
        for r in &ranges {
            let br = slot.resolve_with_multi_cache(
                r,
                &cache,
                &mut phys_cache,
                Some(&mut multi_cache),
                BufferStage::Fragment,
                false,
                false,
                BOUND_KIND_UBO,
                cache.removal_generation(),
                cache.sequence_number(),
                u64::MAX,
            );
            assert_ne!(br.handle, ryujinx_graphics_gal::BufferHandle::NULL);
            expected.push(br);
        }

        // Verify all 4 entries reside in `multi_cache` (distinct buckets).
        let cached_mrbs: Vec<Arc<MultiRangeBuffer>> = ranges
            .iter()
            .map(|r| {
                let sub0 = r.get_sub_range(0);
                let sub1 = r.get_sub_range(1);
                let h = multi_buf_hash(sub0.address(), sub0.size(), sub1.address(), r.total_size());
                Arc::clone(
                    &multi_cache[h]
                        .as_ref()
                        .expect("entry must be cached in multi_buf_cache")
                        .multi_buf,
                )
            })
            .collect();

        // 2. Second rotation A -> B -> C -> D misses 1-entry `last_multi` every time
        //    but hits `multi_cache` without replacing `MultiRangeBuffer`s.
        for (i, r) in ranges.iter().enumerate() {
            let br = slot.resolve_with_multi_cache(
                r,
                &cache,
                &mut phys_cache,
                Some(&mut multi_cache),
                BufferStage::Fragment,
                false,
                false,
                BOUND_KIND_UBO,
                cache.removal_generation(),
                cache.sequence_number(),
                u64::MAX,
            );
            assert_eq!(br, expected[i]);
            let sub0 = r.get_sub_range(0);
            let sub1 = r.get_sub_range(1);
            let h = multi_buf_hash(sub0.address(), sub0.size(), sub1.address(), r.total_size());
            assert!(Arc::ptr_eq(
                &multi_cache[h].as_ref().unwrap().multi_buf,
                &cached_mrbs[i]
            ));
        }

        // 3. `force_dirty` (gfdg bump) on range A uploads fresh guest bytes via `multi_cache`.
        let r0 = &ranges[0];
        let h0 = {
            let sub0 = r0.get_sub_range(0);
            let sub1 = r0.get_sub_range(1);
            multi_buf_hash(sub0.address(), sub0.size(), sub1.address(), r0.total_size())
        };
        let gfdg_before = multi_cache[h0].as_ref().unwrap().kind_fdg;
        phys.write_untracked(0x3000, &[0xDE, 0xAD, 0xBE, 0xEF]);
        cache.force_dirty(0x3000, 4);
        let br0 = slot.resolve_with_multi_cache(
            r0,
            &cache,
            &mut phys_cache,
            Some(&mut multi_cache),
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            cache.sequence_number(),
            u64::MAX,
        );
        assert_eq!(br0, expected[0]);
        assert!(multi_cache[h0].as_ref().unwrap().kind_fdg > gfdg_before);
        assert_eq!(
            renderer.get_buffer_data(br0.handle, 0x1000, 4),
            vec![0xDE, 0xAD, 0xBE, 0xEF]
        );

        // 4. `sync_seq` advance detects tracked CPU write via `multi_cache`.
        phys.write_untracked(0x1000, &[0xCA, 0xFE, 0x12, 0x34]);
        phys.cpu_memory()
            .signal_memory_tracking(0x1000, 4, true, false, None);
        ctx_concrete.sequence_number.store(2, Ordering::Relaxed);
        let br0_seq = slot.resolve_with_multi_cache(
            r0,
            &cache,
            &mut phys_cache,
            Some(&mut multi_cache),
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            cache.sequence_number(),
            u64::MAX,
        );
        assert_eq!(br0_seq, expected[0]);
        assert_eq!(multi_cache[h0].as_ref().unwrap().sync_seq, 2);
        assert_eq!(
            renderer.get_buffer_data(br0_seq.handle, 0, 4),
            vec![0xCA, 0xFE, 0x12, 0x34]
        );

        // 5. External virtual write bumps `mod_seq` / `virtual_mod_seq`.
        let mod_before = multi_cache[h0].as_ref().unwrap().mod_seq;
        let _ = cache.get_buffer_range_multi_cached(
            r0,
            BufferStage::Compute,
            true,
            0,
            cache.sequence_number(),
        );
        let _ = slot.resolve_with_multi_cache(
            r0,
            &cache,
            &mut phys_cache,
            Some(&mut multi_cache),
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            cache.sequence_number(),
            u64::MAX,
        );
        assert!(multi_cache[h0].as_ref().unwrap().mod_seq > mod_before);

        // 6. `cache_gen` bump invalidates stale `multi_cache` entry and re-resolves
        //    (in-place stitched MRB rewiring preserves `expected[0].handle` and data).
        let gen_before = cache.removal_generation();
        cache.create_buffer(0x0000, 0x3000, BufferStage::Compute);
        assert!(cache.removal_generation() > gen_before);
        let br0_new = slot.resolve_with_multi_cache(
            r0,
            &cache,
            &mut phys_cache,
            Some(&mut multi_cache),
            BufferStage::Fragment,
            false,
            false,
            BOUND_KIND_UBO,
            cache.removal_generation(),
            cache.sequence_number(),
            u64::MAX,
        );
        assert_eq!(br0_new.handle, expected[0].handle);
        assert_eq!(
            multi_cache[h0].as_ref().unwrap().cache_gen,
            cache.removal_generation()
        );
        assert_eq!(
            renderer.get_buffer_data(br0_new.handle, 0, 4),
            vec![0xCA, 0xFE, 0x12, 0x34]
        );
        assert_eq!(
            renderer.get_buffer_data(br0_new.handle, 0x1000, 4),
            vec![0xDE, 0xAD, 0xBE, 0xEF]
        );
    }

    #[test]
    fn lazy_gp_ubos_defer_coalesce_skip_unused_and_resolve_on_demand() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x8_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        const VA_A: u64 = 0x1_0000_0000;
        const VA_B: u64 = 0x1_0010_0000;
        const VA_C: u64 = 0x1_0020_0000;
        mm.map(0x1_0000, VA_A, 0x4000, PteKind::Pitch);
        mm.map(0x2_0000, VA_B, 0x4000, PteKind::Pitch);
        mm.map(0x3_0000, VA_C, 0x4000, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, phys, ctx);
        let mut bm = BufferManager::new();
        bm.enable_lazy_gp_ubos();

        // Install a shader that only reads VS slot 3 and FS slot 4.
        let mut bindings = CachedShaderBindings::new(false, &[None, None, None, None, None, None]);
        bindings.constant_buffer_bindings[0].push(BufferDescriptor::new(0, 0, 3));
        bindings.constant_buffer_bindings[4].push(BufferDescriptor::new(0, 1, 4));
        bm.set_graphics_buffer_bindings(&bindings);

        // Overwrite active VS slot 3 multiple times + bind unused FS slot 5:
        // zero VA->PA translations occur until resolution.
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 3, VA_A, 0x100);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 3, VA_B, 0x100);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 4, VA_C, 0x200);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 5, VA_A, 0x100);
        assert_eq!(bm.ubo_contiguous_cache.misses, 0);
        assert_ne!(bm.get_graphics_uniform_buffer_use_mask(0) & (1 << 3), 0);
        assert_ne!(bm.get_graphics_uniform_buffer_use_mask(4) & (1 << 5), 0);

        // Resolving active slots translates ONLY VS slot 3 (final VA_B) and FS
        // slot 4 (VA_C), leaving unused FS slot 5 pending.
        bm.resolve_active_pending_gp_ubos(&mut cache, &mm);
        assert_eq!(bm.get_graphics_uniform_buffer_address(0, 3), 0x2_0000);
        assert_eq!(bm.get_graphics_uniform_buffer_address(4, 4), 0x3_0000);
        assert_ne!(bm.gp_ubo_pending_mask[4] & (1 << 5), 0);
        assert_eq!(bm.ubo_contiguous_cache.misses, 2);

        // Ping-ponging VS slot 3 away and back to VA_B before resolution hits
        // `last_ubo_va` cleanly with zero additional cache misses.
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 3, VA_A, 0x100);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 3, VA_B, 0x100);
        bm.resolve_active_pending_gp_ubos(&mut cache, &mm);
        assert_eq!(bm.get_graphics_uniform_buffer_address(0, 3), 0x2_0000);
        assert_eq!(bm.ubo_contiguous_cache.misses, 2);

        // Switching to a shader that uses FS slot 5 resolves the still-pending
        // slot on demand.
        let mut bindings2 = CachedShaderBindings::new(false, &[None, None, None, None, None, None]);
        bindings2.constant_buffer_bindings[4].push(BufferDescriptor::new(0, 0, 5));
        bm.set_graphics_buffer_bindings(&bindings2);
        bm.resolve_active_pending_gp_ubos(&mut cache, &mm);
        assert_eq!(bm.get_graphics_uniform_buffer_address(4, 5), 0x1_0000);
        assert_eq!(bm.gp_ubo_pending_mask[4] & (1 << 5), 0);

        // Unbinding clears `use_mask` eagerly and resolves to `PTE_UNMAPPED`.
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 5, 0, 0);
        assert_eq!(bm.get_graphics_uniform_buffer_use_mask(4) & (1 << 5), 0);
        bm.resolve_active_pending_gp_ubos(&mut cache, &mm);
        assert_eq!(bm.get_graphics_uniform_buffer_address(4, 5), PTE_UNMAPPED);

        // Remapping forces re-resolution even when the same `(gpu_va, size)` is
        // rebound after being resolved.
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 5, VA_A, 0x100);
        bm.resolve_active_pending_gp_ubos(&mut cache, &mm);
        assert_eq!(bm.get_graphics_uniform_buffer_address(4, 5), 0x1_0000);
        mm.map(0x4_0000, VA_A, 0x4000, PteKind::Pitch);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 5, VA_A, 0x100);
        bm.resolve_active_pending_gp_ubos(&mut cache, &mm);
        assert_eq!(bm.get_graphics_uniform_buffer_address(4, 5), 0x4_0000);
    }

    #[test]
    fn compute_sb_hash_multi_va_cache_and_buf_clean_seq_preservation() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x8_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        const CONTIG_VA: u64 = 0x2_0000_0000;
        const MULTI_VA: u64 = 0x2_0010_0000;
        // Contiguous 64 KiB pool at PA 0x1_0000 (triggers lookahead covering).
        mm.map(0x1_0000, CONTIG_VA, 0x1_0000, PteKind::Pitch);
        // Non-contiguous 8 KiB range across two discontiguous physical pages.
        mm.map(0x3_0000, MULTI_VA, 0x1000, PteKind::Pitch);
        mm.map(0x5_0000, MULTI_VA + 0x1000, 0x1000, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, phys, ctx);
        cache.create_buffer(0x1_0000, 0x1_0000, BufferStage::Compute);
        let mut bm = BufferManager::new();
        let caps = Capabilities {
            storage_buffer_offset_alignment: 16,
            ..Capabilities::default()
        };

        // Contiguous SSBO returns `false` and populates `cp_sb_region_hash`.
        assert!(!bm.set_compute_storage_buffer(
            &mut cache,
            &mm,
            &caps,
            0,
            CONTIG_VA,
            0x1000,
            BufferUsageFlags::WRITE,
        ));
        let remap_gen = mm.remap_generation();
        let cache_gen = cache.removal_generation();
        let cur_frame = cache.frame_number();
        let hit = bm.try_lookup_compute_sb_pool_with_frame(
            &mm,
            16,
            CONTIG_VA + 0x100,
            0x200,
            remap_gen,
            cache_gen,
            cur_frame,
        );
        assert_eq!(hit.map(|(pa, sz, _)| (pa, sz)), Some((0x1_0100, 0x200)));

        // Non-contiguous SSBO returns `true` and caches its `MultiRange` in
        // `cp_sb_multi_va_cache`.
        assert!(bm.set_compute_storage_buffer(
            &mut cache,
            &mm,
            &caps,
            1,
            MULTI_VA,
            0x2000,
            BufferUsageFlags::WRITE,
        ));
        let mslot = cp_sb_multi_va_slot(MULTI_VA, 0x2000);
        assert!(bm.cp_sb_multi_va_cache[mslot].is_some());
        // Rebinding a different slot to the same non-contiguous VA hits
        // `cp_sb_multi_va_cache` and still returns `true`.
        assert!(bm.set_compute_storage_buffer(
            &mut cache,
            &mm,
            &caps,
            2,
            MULTI_VA,
            0x2000,
            BufferUsageFlags::WRITE,
        ));

        // Shifting a writable SSBO offset within the same clean backing buffer
        // preserves `buf_clean_seq` when `force_dirty_gen` and `granular_fdg`
        // are unchanged, and clears `buf_clean_seq` if the buffer was dirtied.
        bm.cp_storage_buffers
            .set_bindings(&[BufferDescriptor::new(0, 0, 0)]);
        let seq = cache.sequence_number();
        let mut ranges = Vec::new();
        BufferManager::bind_buffers_single(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            Some(&mut bm.write_multi_buf_cache),
            &mut bm.cp_storage_buffers,
            true,
            cache.removal_generation(),
            seq,
            false,
            false,
            (None, 0, 0),
        );
        bm.cp_storage_buffers.cached[0].buf_clean_seq = seq;

        // Shift offset inside the same clean backing buffer (PA 0x1_0000..0x1_4000).
        bm.set_compute_storage_buffer(
            &mut cache,
            &mm,
            &caps,
            0,
            CONTIG_VA + 0x200,
            0x1000,
            BufferUsageFlags::WRITE,
        );
        BufferManager::bind_buffers_single(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            Some(&mut bm.write_multi_buf_cache),
            &mut bm.cp_storage_buffers,
            true,
            cache.removal_generation(),
            seq,
            true,
            true,
            (None, 0, 0),
        );
        assert_eq!(bm.cp_storage_buffers.cached[0].buf_clean_seq, seq);

        // Simulate a stale `force_dirty_gen` mismatch on the cached slot and
        // shift again: `buf_clean_seq` must NOT be preserved blindly.
        bm.cp_storage_buffers.cached[0].force_dirty_gen = bm.cp_storage_buffers.cached[0]
            .force_dirty_gen
            .wrapping_sub(1);
        bm.cp_storage_buffers.cached[0].whole_clean_tried_seq = seq;
        bm.set_compute_storage_buffer(
            &mut cache,
            &mm,
            &caps,
            0,
            CONTIG_VA + 0x400,
            0x1000,
            BufferUsageFlags::WRITE,
        );
        BufferManager::bind_buffers_single(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            Some(&mut bm.write_multi_buf_cache),
            &mut bm.cp_storage_buffers,
            true,
            cache.removal_generation(),
            seq,
            true,
            false,
            (None, 0, 0),
        );
        assert_eq!(bm.cp_storage_buffers.cached[0].buf_clean_seq, i32::MIN);
    }

    #[test]
    fn ib_granular_clean_subrange_expands_and_hash_hit_skips_pool_churn() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        // 512 KiB granular arena at PA 0x10_0000 -> VA 0x3_0000_0000, plus a
        // separate 4 KiB IB at PA 0x20_0000 -> VA 0x3_1000_0000.
        let (renderer, phys, ctx) = make_test_deps(0x30_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        const ARENA_PA: u64 = 0x10_0000;
        const ARENA_VA: u64 = 0x3_0000_0000;
        const ARENA_SZ: u64 = 0x8_0000;
        const OTHER_PA: u64 = 0x20_0000;
        const OTHER_VA: u64 = 0x3_1000_0000;
        mm.map(ARENA_PA, ARENA_VA, ARENA_SZ, PteKind::Pitch);
        mm.map(OTHER_PA, OTHER_VA, 0x1000, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        cache.create_buffer(ARENA_PA, ARENA_SZ, BufferStage::IndexBuffer);
        cache.create_buffer(OTHER_PA, 0x1000, BufferStage::IndexBuffer);

        let arena_buf = cache
            .find_buffer_arc(ARENA_PA, ARENA_SZ)
            .expect("arena buffer");
        arena_buf.synchronize_memory(ARENA_PA, ARENA_SZ);

        // Dirty a page at offset 384 KiB (outside the first 256 KiB) so the
        // arena is NOT whole-buffer-clean while `[0..256 KiB)` IS clean.
        phys.cpu_memory()
            .signal_memory_tracking(ARENA_PA + 0x6_0000, 0x1000, true, false, None);
        assert!(arena_buf.is_granular());
        assert!(!arena_buf.is_whole_buffer_clean_fast());
        assert!(arena_buf.is_range_granular_clean_fast(ARENA_PA, IB_GRANULAR_CLEAN_EXPAND_MAX));

        let mut bm = BufferManager::new();
        let remap_gen = mm.remap_generation();
        let ib_epoch = bm.resolve_ib_epoch(&mm, remap_gen);
        let cache_gen = cache.removal_generation();
        let frame = cache.frame_number();

        // Populate `ib_contiguous_cache` + `ib_region_hash` for ARENA_VA, then
        // switch MRU `index_buffer_pools[0]` to OTHER_VA.
        let _ = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA,
            0x400,
            ARENA_SZ,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        let _ = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            OTHER_VA,
            0x400,
            0x1000,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        assert_eq!(bm.index_buffer_pools[0].va_base, OTHER_VA);

        // Binding back into ARENA_VA after OTHER_VA hits `ib_region_hash`:
        // - Promotes ARENA_VA into L1d MRU `index_buffer_pools[0]` (pushing OTHER_VA
        //   to way 1) in O(1) without scanning all 16 ways or cloning `Arc<Buffer>`.
        // - Because `ARENA_VA` has no volatile pages (`!buf.has_volatile_pages()`),
        //   Draw 1 immediately expands the clean granular prefix to
        //   `IB_GRANULAR_CLEAN_EXPAND_MAX` (256 KiB) even across alternating IB bases.
        let (_, covered_shifted, _) = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA,
            0x400,
            ARENA_SZ,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        assert_eq!(bm.index_buffer_pools[0].va_base, ARENA_VA);
        assert_eq!(bm.index_buffer_pools[1].va_base, OTHER_VA);
        assert_eq!(covered_shifted, IB_GRANULAR_CLEAN_EXPAND_MAX);

        // Growing the same base (`gpu_va == prev_gpu_va`) hits `index_buffer_covering`
        // directly at `IB_GRANULAR_CLEAN_EXPAND_MAX` (256 KiB).
        let (_, covered, _) = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA,
            0x800,
            ARENA_SZ,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        assert_eq!(covered, IB_GRANULAR_CLEAN_EXPAND_MAX);

        // Now dirty a page inside `[0..256 KiB)` (at offset 0x1000) and grow a
        // sub-mesh at `ARENA_VA + 0x800`: even with `gpu_va == prev_gpu_va`,
        // expansion must fall back strictly to `size`.
        phys.cpu_memory()
            .signal_memory_tracking(ARENA_PA + 0x1000, 0x1000, true, false, None);
        let _ = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA + 0x800,
            0x400,
            ARENA_SZ,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        let (_, covered_dirty, _) = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA + 0x800,
            0x800,
            ARENA_SZ,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        assert_eq!(covered_dirty, 0x800);
    }

    #[test]
    fn graphics_ubo_slots_signature_isolates_masked_slots_and_rebind() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x20_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(0x1_0000, 0x1_0000_0000, 0x10_0000, PteKind::Pitch);
        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);

        for lazy in [false, true] {
            let mut bm = BufferManager::new();
            if lazy {
                bm.enable_lazy_gp_ubos();
            }
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 2, 0x1_0000_0000, 0x1000);
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 3, 0x1_0000_2000, 0x1000);
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 5, 0x1_0000_4000, 0x1000);

            let masks = [1u32 << 2, 0, 0, 0, 1u32 << 3];
            let sig0 = bm.graphics_ubo_slots_signature(&masks);

            // Rebinding an unmasked slot `(4, 5)` must not perturb the signature.
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 5, 0x1_0000_5000, 0x1000);
            assert_eq!(
                bm.graphics_ubo_slots_signature(&masks),
                sig0,
                "unmasked UBO change must preserve signature (lazy={lazy})"
            );

            // Rebinding a masked slot `(4, 3)` must change the signature.
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 3, 0x1_0000_6000, 0x1000);
            let sig1 = bm.graphics_ubo_slots_signature(&masks);
            assert_ne!(
                sig1, sig0,
                "masked UBO change must invalidate signature (lazy={lazy})"
            );

            // Rebinding the channel invalidates even empty masks.
            let empty0 = bm.graphics_ubo_slots_signature(&[0; constants::SHADER_STAGES]);
            bm.rebind();
            assert_ne!(
                bm.graphics_ubo_slots_signature(&[0; constants::SHADER_STAGES]),
                empty0,
                "rebind must invalidate signature (lazy={lazy})"
            );
            assert_ne!(
                bm.graphics_ubo_slots_signature(&masks),
                sig1,
                "rebind must invalidate masked signature (lazy={lazy})"
            );
        }
    }

    #[test]
    fn sixty_four_k_hash_and_two_way_va_hint_avoid_256k_slab_thrashing() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0xB0_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        // Pack 8 disjoint 16 KiB UBOs into ONE 256 KiB VA slab.
        // With 256 KiB 4-way `ubo_region_hash` (`1024 x 4 = 128 KiB`) backed by the
        // 32-way shared UBO pools, all 8 remain resident with zero misses and zero Arc churn.
        const SLAB_VA: u64 = 0x4_0000_0000;
        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        for i in 0..8u64 {
            // Disjoint physical addresses separated by 64 KiB so each gets its own buffer.
            let pa = 0x10_0000 + i * 0x1_0000;
            let va = SLAB_VA + i * 0x4000;
            mm.map(pa, va, 0x4000, PteKind::Pitch);
            cache.create_buffer(pa, 0x4000, BufferStage::Vertex);
        }

        let mut bm = BufferManager::new();
        for i in 0..8u64 {
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, SLAB_VA + i * 0x4000, 0x1000);
        }
        assert_eq!(bm.ubo_contiguous_cache.misses, 8);
        assert_eq!(
            std::mem::size_of::<CompactPool>(),
            40,
            "gp_ubo_pools must use zero-Arc 40B CompactPool"
        );

        // Round-robin all 8 UBOs on the same slot: every access must hit in the
        // 256 KiB 4-way `ubo_region_hash` / shared pools with zero extra misses and zero Arc churn.
        let hits_before = bm.ubo_contiguous_cache.hits;
        for _ in 0..3 {
            for i in 0..8u64 {
                bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, SLAB_VA + i * 0x4000, 0x1000);
            }
        }
        assert_eq!(bm.ubo_contiguous_cache.misses, 8);
        assert_eq!(bm.ubo_contiguous_cache.hits, hits_before + 24);

        // Verify 4-way 64 KiB `va_hint` retains multiple slots in one bucket AND
        // `large_slots` indexes `>= 1 MiB` arenas past the 16-bucket pre-fill.
        const BIG_PA: u64 = 0x20_0000;
        const BIG_VA: u64 = 0x5_0000_0000;
        const BIG_SZ: u64 = 2 * 1024 * 1024; // 2 MiB
        mm.map(BIG_PA, BIG_VA, BIG_SZ, PteKind::Pitch);
        cache.create_buffer(BIG_PA, BIG_SZ, BufferStage::Vertex);
        let big_buf = cache.find_buffer_arc(BIG_PA, BIG_SZ).expect("big buffer");
        let b0 = cache.find_buffer_arc(0x10_0000, 0x4000).expect("b0");
        let b1 = cache.find_buffer_arc(0x11_0000, 0x4000).expect("b1");

        let mut region_cache = ContiguousRegionCache::<256>::new();
        let remap_gen = mm.remap_generation();
        let cache_gen = cache.removal_generation();
        let s0 = region_cache
            .insert_with_lookahead(
                SLAB_VA, 0x4000, 0x10_0000, b0, remap_gen, cache_gen, 1, None, 0, 0,
            )
            .expect("slot 0");
        let s1 = region_cache
            .insert_with_lookahead(
                SLAB_VA + 0x4000,
                0x4000,
                0x11_0000,
                b1,
                remap_gen,
                cache_gen,
                1,
                None,
                0,
                0,
            )
            .expect("slot 1");
        let s_big = region_cache
            .insert_with_lookahead(
                BIG_VA, BIG_SZ, BIG_PA, big_buf, remap_gen, cache_gen, 1, None, 0, 0,
            )
            .expect("big slot");
        let ways = region_cache.va_hint_for(SLAB_VA);
        assert_eq!(
            ways,
            [s1 as u16, s0 as u16, UBO_HASH_NO_SLOT, UBO_HASH_NO_SLOT]
        );
        assert!(
            region_cache.large_slots[..usize::from(region_cache.large_len)]
                .contains(&(s_big as u16))
        );
        assert_eq!(
            region_cache.lookup_with_index(SLAB_VA, SLAB_VA + 0x1000, remap_gen, cache_gen, 1),
            Some((0x10_0000, s0))
        );
        assert_eq!(
            region_cache.lookup_with_index(
                BIG_VA + 0x18_0000,
                BIG_VA + 0x18_1000,
                remap_gen,
                cache_gen,
                1,
            ),
            Some((BIG_PA + 0x18_0000, s_big))
        );
    }

    #[test]
    fn ib_slow_contig_expands_bind_size_and_preserves_lookahead_under_small_evictions() {
        use crate::memory::PteKind;
        use crate::memory::buffer::BufferContextOps;
        use crate::memory::buffer::tests_support::{MockContextOps, make_test_deps};

        let (renderer, phys, _) = make_test_deps(0x60_0000);
        let ctx = Arc::new(MockContextOps::new());
        let ctx_clone = Arc::clone(&ctx);
        let ctx_ops: Arc<dyn BufferContextOps> = ctx_clone;
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        const ARENA_PA: u64 = 0x10_0000;
        const ARENA_VA: u64 = 0x6_0000_0000;
        const ARENA_SZ: u64 = 0x40_0000; // 4 MiB clean arena (> 2 MiB evicting cap)
        mm.map(ARENA_PA, ARENA_VA, ARENA_SZ, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx_ops);
        cache.create_buffer(ARENA_PA, ARENA_SZ, BufferStage::IndexBuffer);
        let arena_buf = cache
            .find_buffer_arc(ARENA_PA, ARENA_SZ)
            .expect("arena buffer");
        arena_buf.synchronize_memory(ARENA_PA, ARENA_SZ);
        let _ = arena_buf.try_mark_whole_clean_for_seq(cache.sequence_number(), ARENA_SZ);
        assert!(arena_buf.is_whole_buffer_clean_fast());

        let mut bm = BufferManager::new();
        // Small eviction counts (<= IB_LOOKAHEAD_EVICTION_THRESHOLD) must NOT collapse IB lookahead.
        bm.ib_contiguous_cache.evictions = IB_LOOKAHEAD_EVICTION_THRESHOLD;
        let remap_gen = mm.remap_generation();
        let ib_epoch = bm.resolve_ib_epoch(&mm, remap_gen);
        let cache_gen = cache.removal_generation();
        let frame = cache.frame_number();

        // First cold `ib_slow_contig` bind requests only 1 KiB with a 4 MiB limit:
        // lookahead verifies all 4 MiB and `expand_clean_ib_bind_size` binds all 4 MiB.
        let (_, covered, _) = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA,
            0x400,
            ARENA_SZ,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        assert_eq!(covered, ARENA_SZ);
        assert_eq!(bm.index_buffer_covering.verified_size, ARENA_SZ);
        bm.index_buffer_dirty = false;

        // A follow-up draw at the same base with a larger 2.5 MiB index span hits
        // `index_buffer_covering` immediately without dirtying the IB binding.
        let misses_before = bm.ib_contiguous_cache.misses;
        let (_, covered2, _) = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA,
            0x28_0000,
            ARENA_SZ,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        assert_eq!(covered2, ARENA_SZ);
        assert_eq!(bm.ib_contiguous_cache.misses, misses_before);
        assert!(!bm.index_buffer_dirty);

        // High eviction counts (> IB_LOOKAHEAD_EVICTION_THRESHOLD) still shrink lookahead to 2 MiB.
        let mut bm_evicting = BufferManager::new();
        bm_evicting.ib_contiguous_cache.evictions = IB_LOOKAHEAD_EVICTION_THRESHOLD + 1;
        let ib_epoch_evict = bm_evicting.resolve_ib_epoch(&mm, remap_gen);
        let (_, covered_evict, _) = bm_evicting.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA,
            0x400,
            ARENA_SZ,
            IndexType::UShort,
            remap_gen,
            ib_epoch_evict,
            cache_gen,
            frame,
        );
        assert_eq!(covered_evict, IB_INSERT_LOOKAHEAD_EVICTING_MAX + 0x1000);

        // Also verify single-slot non-granular UBO Pass-2 direct sync fast path.
        const UBO_PA: u64 = 0x52_0000;
        const UBO_VA: u64 = 0x7_0000_0000;
        mm.map(UBO_PA, UBO_VA, 0x1000, PteKind::Pitch);
        cache.create_buffer(UBO_PA, 0x1000, BufferStage::Vertex);
        let ubo_buf = cache.find_buffer_arc(UBO_PA, 0x1000).expect("ubo buf");
        assert!(!ubo_buf.is_granular());
        ubo_buf.synchronize_memory(UBO_PA, 0x1000);
        assert!(ubo_buf.is_non_granular_clean_fast());

        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, UBO_VA, 0x1000);
        bm.set_graphics_buffer_bindings(&CachedShaderBindings {
            texture_bindings: vec![],
            image_bindings: vec![],
            constant_buffer_bindings: (0..constants::SHADER_STAGES)
                .map(|stage| {
                    let used = (stage == 0).then(|| BufferDescriptor::new(0, 0, 0));
                    used.into_iter().collect()
                })
                .collect(),
            storage_buffer_bindings: vec![vec![]; constants::SHADER_STAGES],
            texture_counts: vec![],
            max_texture_binding: -1,
            max_image_binding: -1,
        });
        phys.cpu_memory()
            .signal_memory_tracking(UBO_PA, 0x1000, true, false, None);
        assert!(!ubo_buf.is_non_granular_clean_fast());
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        let cur_seq = cache.sequence_number();
        let mut ranges = Vec::new();
        let mut diag = IbVbUboDiag::new();
        diag.enabled = false;
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache.removal_generation(),
            cur_seq,
            1u8,
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(diag.ubo_p2_non_gran, 1);
        assert_eq!(diag.ubo_bind_p2_cnt, 1);
        assert_eq!(ranges.len(), 1);
        assert_eq!(bm.gp_uniform_buffers[0].cached[0].sync_seq, cur_seq);
        assert!(ubo_buf.is_non_granular_clean_fast());
    }

    #[test]
    fn per_l0_remap_preservation_keeps_unrelated_ib_vb_ubo_caches_hot_and_invalidates_overlapping()
    {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));

        // L0 slot 4 (256 MiB): IB, VB, and UBO arenas.
        const IB_VA: u64 = 4u64 << GPU_VA_L0_SHIFT;
        const VB_VA: u64 = IB_VA + 0x1_0000;
        const UBO_VA: u64 = IB_VA + 0x2_0000;
        const IB_PA: u64 = 0x1_0000;
        const VB_PA: u64 = 0x2_0000;
        const UBO_PA: u64 = 0x3_0000;
        // L0 slot 8 (512 MiB): unrelated texture/staging mapping.
        const OTHER_L0_VA: u64 = 8u64 << GPU_VA_L0_SHIFT;
        const OTHER_PA: u64 = 0x10_0000;

        mm.map(IB_PA, IB_VA, 0x8000, PteKind::Pitch);
        mm.map(VB_PA, VB_VA, 0x8000, PteKind::Pitch);
        mm.map(UBO_PA, UBO_VA, 0x8000, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        cache.create_buffer(IB_PA, 0x8000, BufferStage::IndexBuffer);
        cache.create_buffer(VB_PA, 0x8000, BufferStage::VertexBuffer);
        cache.create_buffer(UBO_PA, 0x8000, BufferStage::Vertex);

        let mut bm = BufferManager::new();
        bm.set_index_buffer(&mut cache, &mm, IB_VA, 0x400, IndexType::UShort);
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, VB_VA, 0x400, 16, 0));
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, UBO_VA, 0x400);

        assert_eq!(bm.ib_contiguous_cache.misses, 1);
        assert_eq!(bm.vb_contiguous_cache.misses, 1);
        assert_eq!(bm.ubo_contiguous_cache.misses, 1);
        assert!(bm.is_vb_region_cached_mapped_slot_mm(
            &mm,
            0,
            VB_VA + 0x400,
            0x400,
            mm.remap_generation(),
            cache.removal_generation(),
        ));

        // Unrelated L0 remap (L0 slot 8) bumps global `remap_generation` without
        // touching L0 slot 4: IB, VB, and UBO caches must all remain hot.
        mm.map(OTHER_PA, OTHER_L0_VA, 0x4000, PteKind::Pitch);
        mm.unmap(OTHER_L0_VA, 0x4000);

        assert!(bm.is_vb_region_cached_mapped_slot_mm(
            &mm,
            0,
            VB_VA + 0x400,
            0x400,
            mm.remap_generation(),
            cache.removal_generation(),
        ));

        bm.set_index_buffer(&mut cache, &mm, IB_VA + 0x400, 0x400, IndexType::UShort);
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, VB_VA + 0x400, 0x400, 16, 0));
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, UBO_VA + 0x400, 0x400);

        assert_eq!(bm.ib_contiguous_cache.misses, 1);
        assert_eq!(bm.vb_contiguous_cache.misses, 1);
        assert_eq!(bm.ubo_contiguous_cache.misses, 1);
        assert_eq!(bm.ib_contiguous_cache.hits, 1);
        assert_eq!(bm.vb_contiguous_cache.hits, 1);
        assert_eq!(bm.ubo_contiguous_cache.hits, 1);
        assert_eq!(
            bm.index_buffer.range,
            MultiRange::single(IB_PA + 0x400, 0x400)
        );
        assert_eq!(
            bm.vertex_buffers[0].range,
            MultiRange::single(VB_PA + 0x400, 0x400)
        );
        assert_eq!(bm.get_graphics_uniform_buffer_address(0, 0), UBO_PA + 0x400);

        // Lazy UBO skip must also survive an unrelated L0 remap without re-deferring.
        bm.enable_lazy_gp_ubos();
        let ubo_gen_before = bm.graphics_uniform_buffer_generation();
        mm.map(OTHER_PA, OTHER_L0_VA, 0x4000, PteKind::Pitch);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, UBO_VA + 0x400, 0x400);
        assert_eq!(bm.graphics_uniform_buffer_generation(), ubo_gen_before);
        assert_eq!(bm.gp_ubo_pending_mask[0] & 1, 0);

        // Overlapping remap in L0 slot 4 must invalidate all three domains cleanly.
        const NEW_IB_PA: u64 = 0x18_0000;
        const NEW_VB_PA: u64 = 0x19_0000;
        const NEW_UBO_PA: u64 = 0x1A_0000;
        mm.map(NEW_IB_PA, IB_VA, 0x1000, PteKind::Pitch);
        mm.map(NEW_VB_PA, VB_VA, 0x1000, PteKind::Pitch);
        mm.map(NEW_UBO_PA, UBO_VA, 0x1000, PteKind::Pitch);

        assert!(!bm.is_vb_region_cached_mapped_slot_mm(
            &mm,
            0,
            VB_VA + 0x400,
            0x400,
            mm.remap_generation(),
            cache.removal_generation(),
        ));

        bm.set_index_buffer(&mut cache, &mm, IB_VA + 0x400, 0x400, IndexType::UShort);
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, VB_VA + 0x400, 0x400, 16, 0));
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, UBO_VA + 0x400, 0x400);
        assert_ne!(bm.gp_ubo_pending_mask[0] & 1, 0);
        bm.resolve_all_pending_gp_ubos(&mut cache, &mm);

        assert_eq!(bm.ib_contiguous_cache.misses, 2);
        assert_eq!(bm.vb_contiguous_cache.misses, 2);
        assert_eq!(bm.ubo_contiguous_cache.misses, 2);
        assert_eq!(
            bm.index_buffer.range,
            MultiRange::single(NEW_IB_PA + 0x400, 0x400)
        );
        assert_eq!(
            bm.vertex_buffers[0].range,
            MultiRange::single(NEW_VB_PA + 0x400, 0x400)
        );
        assert_eq!(
            bm.get_graphics_uniform_buffer_address(0, 0),
            NEW_UBO_PA + 0x400
        );
    }

    #[test]
    fn cached_slot_verified_page_fast_path_hits_within_page_and_misses_on_advance_or_crossing() {
        use crate::memory::PhysicalMemory;
        use crate::memory::buffer::tests_support::{
            MockContextOps, MockCpuMemory, MockRendererOps,
        };
        use crate::memory::buffer::{BufferContextOps, BufferRendererOps};

        let renderer = Arc::new(MockRendererOps::new());
        let renderer_clone = Arc::clone(&renderer);
        let renderer_ops: Arc<dyn BufferRendererOps> = renderer_clone;
        let phys = Arc::new(PhysicalMemory::new(Box::new(MockCpuMemory::new(0x10_0000))));
        let ctx = Arc::new(MockContextOps::new());
        ctx.sequence_number.store(9, Ordering::Relaxed);
        let ctx_clone = Arc::clone(&ctx);
        let ctx_ops: Arc<dyn BufferContextOps> = ctx_clone;

        let mut cache = BufferCache::new(renderer_ops, Arc::clone(&phys), ctx_ops);
        const ARENA_PA: u64 = 0x1_0000;
        const ARENA_SZ: u64 = 0x1_0000; // 64 KiB granular arena (16 pages)
        cache.create_buffer(ARENA_PA, ARENA_SZ, BufferStage::Vertex);
        let buf = cache
            .find_buffer_arc(ARENA_PA, ARENA_SZ)
            .expect("arena buffer");
        assert!(buf.is_granular());
        buf.synchronize_memory(ARENA_PA, ARENA_SZ);
        // Advance past the seed sync sequence so `all_checked_seq == 9 != 10`
        // and `page_verified` is genuinely isolated from whole-buffer checks.
        ctx.sequence_number.store(10, Ordering::Relaxed);

        // Dirty page 2 so the buffer is NOT whole-buffer-clean (`buf_clean_seq`
        // remains `i32::MIN`), isolating the 4 KiB verified-page fast path.
        phys.cpu_memory()
            .signal_memory_tracking(ARENA_PA + 0x2000, 0x1000, true, false, None);
        assert!(!buf.is_whole_buffer_clean_fast());

        let cache_gen = cache.removal_generation();
        let mut slot = CachedSlot::default();
        let mut phys_cache = PhysBufCache::new();
        slot.seed_buf(&buf, ARENA_PA, 0x100, cache_gen, BOUND_KIND_UBO);

        // Initial resolve on page 0 at seq=10 stamps verified page [0, 0x1000).
        let (r0, _) = slot
            .try_resolve_clean_with_flags(
                &MultiRange::single(ARENA_PA, 0x100),
                &mut phys_cache,
                false,
                false,
                BOUND_KIND_UBO,
                cache_gen,
                10,
                0,
                u64::MAX,
            )
            .expect("page 0 clean");
        assert_eq!(r0.offset, 0);
        assert_eq!(r0.size, 0x100);
        assert_eq!(slot.buf_clean_seq, i32::MIN);
        assert_eq!(slot.verified_page_seq, 10);
        assert_eq!(slot.verified_page_start_off, 0);
        assert_eq!(slot.verified_page_end_off, 0x1000);

        // Set page 0's tracking dirty bit without advancing seq/fdg/gfdg: +256B UBO
        // stepping within page 0 at seq=10 MUST hit the verified-page fast path
        // (and `pending_sync` returns `None`) without re-scanning tracking bitmaps.
        phys.cpu_memory()
            .signal_memory_tracking(ARENA_PA, 0x1000, true, false, None);
        for offset in [0x100u64, 0x200, 0xF00] {
            let range = MultiRange::single(ARENA_PA + offset, 0x100);
            assert!(
                slot.pending_sync(
                    &range,
                    Some(&phys_cache),
                    false,
                    BOUND_KIND_UBO,
                    cache_gen,
                    10,
                    0,
                    u64::MAX,
                )
                .is_none()
            );
            let (br, flags) = slot
                .try_resolve_clean_with_flags(
                    &range,
                    &mut phys_cache,
                    false,
                    false,
                    BOUND_KIND_UBO,
                    cache_gen,
                    10,
                    0,
                    u64::MAX,
                )
                .expect("same-page +256B UBO step must hit verified_page fast path");
            assert_eq!(flags, 0);
            assert_eq!(br.handle, buf.handle());
            assert_eq!(br.offset, offset as i32);
            assert_eq!(br.size, 0x100);
        }

        // Crossing out of the verified page (either straddling into page 1 or
        // jumping to dirty page 2) MUST miss `page_verified`.
        assert_eq!(
            slot.try_resolve_clean_with_flags(
                &MultiRange::single(ARENA_PA + 0xF80, 0x100),
                &mut phys_cache,
                false,
                false,
                BOUND_KIND_UBO,
                cache_gen,
                10,
                0,
                u64::MAX,
            ),
            Err(CachedSlot::P2_WHY_DIRTY_RANGE)
        );
        assert_eq!(
            slot.try_resolve_clean_with_flags(
                &MultiRange::single(ARENA_PA + 0x2000, 0x100),
                &mut phys_cache,
                false,
                false,
                BOUND_KIND_UBO,
                cache_gen,
                10,
                0,
                u64::MAX,
            ),
            Err(CachedSlot::P2_WHY_DIRTY_RANGE)
        );

        // Advancing `cur_seq` (10 -> 11) MUST miss `page_verified` and detect the
        // tracked dirty page immediately.
        ctx.sequence_number.store(11, Ordering::Relaxed);
        assert_eq!(
            slot.try_resolve_clean_with_flags(
                &MultiRange::single(ARENA_PA + 0x100, 0x100),
                &mut phys_cache,
                false,
                false,
                BOUND_KIND_UBO,
                cache_gen,
                11,
                0,
                u64::MAX,
            ),
            Err(CachedSlot::P2_WHY_DIRTY_RANGE)
        );

        // Re-sync page 0 at seq=11, then issue an inline `force_dirty` (`fdg` bump)
        // at offset +0x100: stepping to +0x100 MUST miss `page_verified` and upload
        // the fresh inline bytes.
        buf.synchronize_memory_exact(ARENA_PA, 0x1000);
        let _ = slot
            .try_resolve_clean_with_flags(
                &MultiRange::single(ARENA_PA, 0x100),
                &mut phys_cache,
                false,
                false,
                BOUND_KIND_UBO,
                cache_gen,
                11,
                0,
                u64::MAX,
            )
            .expect("page 0 synced at seq=11");
        assert_eq!(slot.verified_page_seq, 11);

        phys.write_untracked(ARENA_PA + 0x100, &[0xDE, 0xAD, 0xBE, 0xEF]);
        cache.force_dirty(ARENA_PA + 0x100, 4);
        let (br_inline, flags_inline) = slot
            .try_resolve_clean_with_flags(
                &MultiRange::single(ARENA_PA + 0x100, 0x100),
                &mut phys_cache,
                false,
                false,
                BOUND_KIND_UBO,
                cache_gen,
                11,
                0,
                u64::MAX,
            )
            .expect("inline force_dirty must flush on Pass 1");
        assert_eq!(flags_inline, 2);
        assert_eq!(
            renderer.get_buffer_data(br_inline.handle, br_inline.offset, 4),
            vec![0xDE, 0xAD, 0xBE, 0xEF]
        );
    }

    #[test]
    fn va_to_pa_caches_survive_removal_generation_without_returning_stale_buffers() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x10_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));

        const IB_VA: u64 = 0x1_0000_0000;
        const VB_VA: u64 = 0x2_0000_0000;
        const UBO_VA: u64 = 0x3_0000_0000;
        const IB_PA: u64 = 0x1_0000;
        const VB_PA: u64 = 0x3_0000;
        const UBO_PA: u64 = 0x5_0000;

        mm.map(IB_PA, IB_VA, 0x1_0000, PteKind::Pitch);
        mm.map(VB_PA, VB_VA, 0x1_0000, PteKind::Pitch);
        mm.map(UBO_PA, UBO_VA, 0x1_0000, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        cache.create_buffer(IB_PA, 0x8000, BufferStage::IndexBuffer);
        cache.create_buffer(VB_PA, 0x8000, BufferStage::VertexBuffer);
        cache.create_buffer(UBO_PA, 0x8000, BufferStage::Vertex);

        let old_ib = cache.find_buffer_arc(IB_PA, 0x8000).expect("old ib");
        let old_vb = cache.find_buffer_arc(VB_PA, 0x8000).expect("old vb");
        let old_ubo = cache.find_buffer_arc(UBO_PA, 0x8000).expect("old ubo");

        let mut bm = BufferManager::new();
        bm.set_index_buffer(&mut cache, &mm, IB_VA, 0x8000, IndexType::UShort);
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, VB_VA, 0x8000, 16, 0));
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, UBO_VA, 0x8000);
        assert_eq!(bm.ib_contiguous_cache.misses, 1);
        assert_eq!(bm.vb_contiguous_cache.misses, 1);
        assert_eq!(bm.ubo_contiguous_cache.misses, 1);

        // Merge all three buffers to advance `removal_generation`, then run
        // `check_cache_generation` to ensure stale `Arc<Buffer>` handles drop
        // immediately while VA->PA entries survive.
        let gen_before = cache.removal_generation();
        cache.create_buffer(IB_PA + 0x7000, 0x4000, BufferStage::Compute);
        cache.create_buffer(VB_PA + 0x7000, 0x4000, BufferStage::Compute);
        cache.create_buffer(UBO_PA + 0x7000, 0x4000, BufferStage::Compute);
        let gen_after_merge = cache.removal_generation();
        assert!(gen_after_merge > gen_before);
        bm.check_cache_generation(gen_after_merge);

        assert_eq!(bm.ib_contiguous_cache.len, 1);
        assert_eq!(bm.vb_contiguous_cache.len, 1);
        assert_eq!(bm.ubo_contiguous_cache.len, 1);
        assert!(bm.ib_contiguous_cache.buffers[0].is_none());
        assert!(bm.vb_contiguous_cache.buffers[0].is_none());
        assert!(bm.ubo_contiguous_cache.buffers[0].is_none());
        assert_eq!(bm.ib_contiguous_cache.hot_meta[0].buf_gen, NO_CACHE_GEN);
        assert_eq!(bm.vb_contiguous_cache.hot_meta[0].buf_gen, NO_CACHE_GEN);
        assert_eq!(bm.ubo_contiguous_cache.hot_meta[0].buf_gen, NO_CACHE_GEN);
        assert_eq!(bm.index_buffer_pools[0].cache_gen, NO_CACHE_GEN);
        assert_eq!(bm.vertex_buffers_pool[0].cache_gen, NO_CACHE_GEN);
        assert_eq!(bm.gp_ubo_shared_pools[0].cache_gen, NO_CACHE_GEN);

        let merged_ib = cache.find_buffer_arc(IB_PA, 0xB000).expect("merged ib");
        let merged_vb = cache.find_buffer_arc(VB_PA, 0xB000).expect("merged vb");
        let merged_ubo = cache.find_buffer_arc(UBO_PA, 0xB000).expect("merged ubo");
        assert!(!Arc::ptr_eq(&merged_ib, &old_ib));
        assert!(!Arc::ptr_eq(&merged_vb, &old_vb));
        assert!(!Arc::ptr_eq(&merged_ubo, &old_ubo));

        // Sub-offset binds hit VA->PA with zero misses and refresh strictly to
        // the new merged `Arc<Buffer>` handles.
        let (ib_h, vb_h, ubo_h) = (
            bm.ib_contiguous_cache.hits,
            bm.vb_contiguous_cache.hits,
            bm.ubo_contiguous_cache.hits,
        );
        bm.set_index_buffer(&mut cache, &mm, IB_VA + 0x400, 0x400, IndexType::UShort);
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, VB_VA + 0x400, 0x400, 16, 0));
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, UBO_VA + 0x400, 0x400);

        assert_eq!(bm.ib_contiguous_cache.misses, 1);
        assert_eq!(bm.vb_contiguous_cache.misses, 1);
        assert_eq!(bm.ubo_contiguous_cache.misses, 1);
        assert_eq!(bm.ib_contiguous_cache.hits, ib_h + 1);
        assert_eq!(bm.vb_contiguous_cache.hits, vb_h + 1);
        assert_eq!(bm.ubo_contiguous_cache.hits, ubo_h + 1);
        assert!(Arc::ptr_eq(
            bm.index_buffer_cached.bufs[0].as_ref().expect("ib buf"),
            &merged_ib
        ));
        assert!(Arc::ptr_eq(
            bm.vertex_buffers_cached[0].bufs[0]
                .as_ref()
                .expect("vb buf"),
            &merged_vb
        ));
        assert!(Arc::ptr_eq(
            bm.gp_uniform_buffers[0].cached[0].bufs[0]
                .as_ref()
                .expect("ubo buf"),
            &merged_ubo
        ));

        // Full physical eviction advances `removal_generation` and removes all
        // buffers. VA->PA must still hit with 0 misses and re-create fresh
        // buffers even across disjoint sub-offsets inside the evicted span.
        let _ = cache.evict_all_physical_buffers();
        let gen_after_evict = cache.removal_generation();
        assert!(gen_after_evict > gen_after_merge);
        bm.check_cache_generation(gen_after_evict);

        bm.set_index_buffer(&mut cache, &mm, IB_VA + 0x800, 0x400, IndexType::UShort);
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, VB_VA + 0x800, 0x400, 16, 0));
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, UBO_VA + 0x800, 0x400);

        assert_eq!(bm.ib_contiguous_cache.misses, 1);
        assert_eq!(bm.vb_contiguous_cache.misses, 1);
        assert_eq!(bm.ubo_contiguous_cache.misses, 1);
        // Recreated 4 KiB buffers do not cover the full 32 KiB VA->PA slots, so
        // `hot_meta[0].buf_gen` remains `NO_CACHE_GEN` and sibling offsets also refresh.
        assert_eq!(bm.ib_contiguous_cache.hot_meta[0].buf_gen, NO_CACHE_GEN);
        assert_eq!(bm.vb_contiguous_cache.hot_meta[0].buf_gen, NO_CACHE_GEN);
        assert_eq!(bm.ubo_contiguous_cache.hot_meta[0].buf_gen, NO_CACHE_GEN);

        bm.set_index_buffer(&mut cache, &mm, IB_VA + 0x4000, 0x400, IndexType::UShort);
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, VB_VA + 0x4000, 0x400, 16, 0));
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, UBO_VA + 0x4000, 0x400);

        assert_eq!(bm.ib_contiguous_cache.misses, 1);
        assert_eq!(bm.vb_contiguous_cache.misses, 1);
        assert_eq!(bm.ubo_contiguous_cache.misses, 1);
        assert!(cache.find_buffer_arc(IB_PA + 0x4000, 0x400).is_some());
        assert!(cache.find_buffer_arc(VB_PA + 0x4000, 0x400).is_some());
        assert!(cache.find_buffer_arc(UBO_PA + 0x4000, 0x400).is_some());
    }

    #[test]
    fn volatile_ubo_skips_sync_across_gpu_seq_until_cpu_write_gen_or_fdg_bumps() {
        use crate::memory::buffer::tests_support::{
            MockContextOps, MockCpuMemory, MockRendererOps,
        };
        use crate::memory::buffer::{BufferContextOps, BufferRendererOps};
        use crate::memory::{PhysicalMemory, PteKind};

        assert!(size_of::<CachedSlot>() <= 320);

        let renderer = Arc::new(MockRendererOps::new());
        let renderer_clone = Arc::clone(&renderer);
        let renderer_ops: Arc<dyn BufferRendererOps> = renderer_clone;
        let phys = Arc::new(PhysicalMemory::new(Box::new(MockCpuMemory::new(0x10_0000))));
        let ctx = Arc::new(MockContextOps::new());
        ctx.sequence_number.store(1, Ordering::Relaxed);
        ctx.guest_cpu_write_gen.store(1, Ordering::Release);
        let ctx_clone = Arc::clone(&ctx);
        let ctx_ops: Arc<dyn BufferContextOps> = ctx_clone;

        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        const ARENA_PA: u64 = 0x1_0000;
        const ARENA_VA: u64 = 0x4_0000_0000;
        const ARENA_SZ: u64 = 0x1_0000; // 64 KiB granular arena (16 pages)
        mm.map(ARENA_PA, ARENA_VA, ARENA_SZ, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer_ops, Arc::clone(&phys), ctx_ops);
        cache.create_buffer(ARENA_PA, ARENA_SZ, BufferStage::Vertex);
        let buf = cache
            .find_buffer_arc(ARENA_PA, ARENA_SZ)
            .expect("arena buffer");
        assert!(buf.is_granular());
        buf.synchronize_memory(ARENA_PA, ARENA_SZ);

        // Promote page 0 to volatile while leaving page 1 non-volatile clean.
        for iter in 0u32..8 {
            ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            phys.write_untracked(ARENA_PA, &iter.to_le_bytes());
            phys.cpu_memory()
                .signal_memory_tracking(ARENA_PA, 0x1000, true, false, None);
            buf.synchronize_memory_exact(ARENA_PA, 0x1000);
        }
        assert!(buf.is_range_volatile_only_fast(ARENA_PA, 0x1000));
        assert!(!buf.is_range_granular_clean_fast(ARENA_PA, 0x1000));
        assert!(buf.is_range_granular_clean_fast(ARENA_PA + 0x1000, 0x1000));

        let mut bm = BufferManager::new();
        bm.set_graphics_buffer_bindings(&CachedShaderBindings {
            texture_bindings: vec![],
            image_bindings: vec![],
            constant_buffer_bindings: (0..constants::SHADER_STAGES)
                .map(|stage| {
                    if stage == 0 {
                        vec![
                            BufferDescriptor::new(0, 0, 0),
                            BufferDescriptor::new(0, 1, 1),
                        ]
                    } else {
                        vec![]
                    }
                })
                .collect(),
            storage_buffer_bindings: vec![vec![]; constants::SHADER_STAGES],
            texture_counts: vec![],
            max_texture_binding: -1,
            max_image_binding: -1,
        });
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, ARENA_VA, 0x100);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 1, ARENA_VA + 0x1000, 0x100);

        // Initial submission at `guest_cpu_write_gen == 1` uploads fresh volatile
        // bytes on page 0 and stamps `verified_cpu_gen`.
        phys.write_untracked(ARENA_PA, &[0x11, 0x22, 0x33, 0x44]);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        let seq1 = cache.sequence_number();
        let cache_gen = cache.removal_generation();
        let mut ranges = Vec::new();
        let mut diag = IbVbUboDiag::new();
        diag.enabled = false;
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache_gen,
            seq1,
            1u8,
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(diag.ubo_bind_p1_vol_syncs, 1);
        assert_eq!(diag.ubo_bind_p2_cnt, 0);
        assert_eq!(
            bm.gp_uniform_buffers[0].cached[0].verified_cpu_gen,
            compact_cpu_gen(1)
        );
        assert_eq!(
            renderer.get_buffer_data(buf.handle(), 0, 4),
            vec![0x11, 0x22, 0x33, 0x44]
        );

        // (a) GPU-internal `cur_seq` advance WITHOUT bumping `guest_cpu_write_gen`
        // skips redundant volatile page re-sync (keeping exact prior host bytes)
        // on both the same offset and same-page +0x100 stepping, while a
        // non-volatile tracked-dirty write on page 1 is NEVER skipped.
        phys.write_untracked(ARENA_PA, &[0xAA, 0xBB, 0xCC, 0xDD]);
        phys.write_untracked(ARENA_PA + 0x1000, &[0x55, 0x66, 0x77, 0x88]);
        phys.cpu_memory()
            .signal_memory_tracking(ARENA_PA + 0x1000, 0x1000, true, false, None);
        assert!(!buf.is_range_volatile_only_fast(ARENA_PA + 0x1000, 0x100));
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        let seq2 = cache.sequence_number();
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache_gen,
            seq2,
            1u8,
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(diag.ubo_bind_p1_vol_syncs, 1);
        assert_eq!(
            renderer.get_buffer_data(buf.handle(), 0, 4),
            vec![0x11, 0x22, 0x33, 0x44],
            "GPU-internal cur_seq bump must skip redundant volatile UBO sync"
        );
        assert_eq!(
            renderer.get_buffer_data(buf.handle(), 0x1000, 4),
            vec![0x55, 0x66, 0x77, 0x88],
            "non-volatile tracked-dirty page must still sync at same guest_cpu_write_gen"
        );

        // (b) Bumping `guest_cpu_write_gen` (new Submission / CPU sync) MUST
        // immediately re-sync fresh guest bytes on the volatile page.
        ctx.guest_cpu_write_gen.fetch_add(1, Ordering::AcqRel);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        let seq3 = cache.sequence_number();
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache_gen,
            seq3,
            1u8,
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(diag.ubo_bind_p1_vol_syncs, 2);
        assert_eq!(
            bm.gp_uniform_buffers[0].cached[0].verified_cpu_gen,
            compact_cpu_gen(2)
        );
        assert_eq!(
            renderer.get_buffer_data(buf.handle(), 0, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD]
        );

        // (c) Bumping `force_dirty_gen` (e.g. inline DMA / `force_dirty`) MUST
        // immediately re-sync even at the SAME `guest_cpu_write_gen`.
        phys.write_untracked(ARENA_PA, &[0xDE, 0xAD, 0xBE, 0xEF]);
        cache.force_dirty(ARENA_PA, 4);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        let seq4 = cache.sequence_number();
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache_gen,
            seq4,
            1u8,
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(
            renderer.get_buffer_data(buf.handle(), 0, 4),
            vec![0xDE, 0xAD, 0xBE, 0xEF]
        );
    }

    #[test]
    fn buffer_backed_volatile_cpu_gen_shares_across_slots_stages_non_granular_and_isolates_inline_dirties()
     {
        use crate::memory::buffer::tests_support::{
            MockContextOps, MockCpuMemory, MockRendererOps,
        };
        use crate::memory::buffer::{BufferContextOps, BufferRendererOps};
        use crate::memory::{PhysicalMemory, PteKind};

        assert!(size_of::<CachedSlot>() <= 320);

        let renderer = Arc::new(MockRendererOps::new());
        let renderer_clone = Arc::clone(&renderer);
        let renderer_ops: Arc<dyn BufferRendererOps> = renderer_clone;
        let phys = Arc::new(PhysicalMemory::new(Box::new(MockCpuMemory::new(0x10_0000))));
        let ctx = Arc::new(MockContextOps::new());
        ctx.sequence_number.store(1, Ordering::Relaxed);
        ctx.guest_cpu_write_gen.store(1, Ordering::Release);
        let ctx_clone = Arc::clone(&ctx);
        let ctx_ops: Arc<dyn BufferContextOps> = ctx_clone;

        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        const ARENA_PA: u64 = 0x1_0000;
        const ARENA_VA: u64 = 0x4_0000_0000;
        const ARENA_SZ: u64 = 0x1_0000; // 64 KiB granular arena
        const SMALL_PA: u64 = 0x3_0000;
        const SMALL_VA: u64 = 0x4_1000_0000;
        const SMALL_SZ: u64 = 0x1000; // 4 KiB non-granular UBO
        mm.map(ARENA_PA, ARENA_VA, ARENA_SZ, PteKind::Pitch);
        mm.map(SMALL_PA, SMALL_VA, SMALL_SZ, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer_ops, Arc::clone(&phys), ctx_ops);
        cache.create_buffer(ARENA_PA, ARENA_SZ, BufferStage::Vertex);
        cache.create_buffer(SMALL_PA, SMALL_SZ, BufferStage::Vertex);
        let arena = cache
            .find_buffer_arc(ARENA_PA, ARENA_SZ)
            .expect("arena buffer");
        let small = cache
            .find_buffer_arc(SMALL_PA, SMALL_SZ)
            .expect("small buffer");
        assert!(arena.is_granular());
        assert!(!small.is_granular());
        arena.synchronize_memory(ARENA_PA, ARENA_SZ);
        small.synchronize_memory(SMALL_PA, SMALL_SZ);

        // Promote arena pages 0 and 2 AND the non-granular 4 KiB buffer to volatile.
        for iter in 0u32..8 {
            ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            for pa in [ARENA_PA, ARENA_PA + 0x2000, SMALL_PA] {
                phys.write_untracked(pa, &iter.to_le_bytes());
                phys.cpu_memory()
                    .signal_memory_tracking(pa, 0x1000, true, false, None);
            }
            arena.synchronize_memory_exact(ARENA_PA, 0x1000);
            arena.synchronize_memory_exact(ARENA_PA + 0x2000, 0x1000);
            small.synchronize_memory_exact(SMALL_PA, SMALL_SZ);
        }
        assert!(arena.is_range_volatile_only_fast(ARENA_PA, 0x1000));
        assert!(arena.is_range_volatile_only_fast(ARENA_PA + 0x2000, 0x1000));
        assert!(small.is_non_granular_volatile_only());

        let mut bm = BufferManager::new();
        bm.set_graphics_buffer_bindings(&CachedShaderBindings {
            texture_bindings: vec![],
            image_bindings: vec![],
            constant_buffer_bindings: (0..constants::SHADER_STAGES)
                .map(|stage| match stage {
                    0 => vec![
                        BufferDescriptor::new(0, 0, 0),
                        BufferDescriptor::new(0, 1, 1),
                    ],
                    4 => vec![BufferDescriptor::new(0, 2, 3)],
                    _ => vec![],
                })
                .collect(),
            storage_buffer_bindings: vec![vec![]; constants::SHADER_STAGES],
            texture_counts: vec![],
            max_texture_binding: -1,
            max_image_binding: -1,
        });
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, ARENA_VA, 0x100);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 1, SMALL_VA, 0x100);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 3, ARENA_VA + 0x200, 0x100);

        let cache_gen = cache.removal_generation();
        let mut ranges = Vec::new();
        let mut diag = IbVbUboDiag::new();
        diag.enabled = false;

        // 1) Stage 0 syncs page 0 and small non-granular UBO at cpu_gen=1.
        phys.write_untracked(ARENA_PA, &[0x11, 0x22, 0x33, 0x44]);
        phys.write_untracked(SMALL_PA, &[0x55, 0x66, 0x77, 0x88]);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache_gen,
            cache.sequence_number(),
            1u8,
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(diag.ubo_bind_p1_vol_syncs, 2);
        assert_eq!(diag.ubo_bind_p2_cnt, 0);
        assert_eq!(
            renderer.get_buffer_data(arena.handle(), 0, 4),
            vec![0x11, 0x22, 0x33, 0x44]
        );
        assert_eq!(
            renderer.get_buffer_data(small.handle(), 0, 4),
            vec![0x55, 0x66, 0x77, 0x88]
        );

        // 2) Stage 4 slot 3 (never previously resolved!) binds page 0 + 0x200
        //    AND Stage 0 re-binds small non-granular UBO at a NEW cur_seq with
        //    the SAME guest_cpu_write_gen=1: BOTH skip redundant volatile syncs!
        phys.write_untracked(ARENA_PA + 0x200, &[0x99, 0x88, 0x77, 0x66]);
        phys.write_untracked(SMALL_PA, &[0xAA, 0xBB, 0xCC, 0xDD]);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache_gen,
            cache.sequence_number(),
            (1u8 << 0) | (1u8 << 4),
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(
            diag.ubo_bind_p1_vol_syncs, 2,
            "cross-stage slot and non-granular volatile UBO must share Buffer verified_cpu_gen"
        );
        assert_eq!(diag.ubo_bind_p2_cnt, 0);
        assert_eq!(
            renderer.get_buffer_data(small.handle(), 0, 4),
            vec![0x55, 0x66, 0x77, 0x88]
        );

        // 3) Sync non-adjacent page 2 once (with fresh bytes), then bounce
        //    page 0 <-> page 2 across cur_seq ticks: page 0 remains verified in
        //    Buffer's per-page table.
        phys.write_untracked(ARENA_PA + 0x2000, &[0x33, 0x44, 0x55, 0x66]);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, ARENA_VA + 0x2000, 0x100);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache_gen,
            cache.sequence_number(),
            1u8,
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(diag.ubo_bind_p1_vol_syncs, 3);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, ARENA_VA, 0x100);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache_gen,
            cache.sequence_number(),
            1u8,
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(
            diag.ubo_bind_p1_vol_syncs, 3,
            "bouncing between non-adjacent verified volatile pages must not re-sync"
        );

        // 4) Unrelated inline `force_dirty` on page 5 bumps `fdg`, yet page 0
        //    keeps its per-page verified_cpu_gen skip while binding page 5
        //    immediately flushes page 5's inline dirty bytes.
        phys.write_untracked(ARENA_PA + 0x5000, &[0xCA, 0xFE, 0xBA, 0xBE]);
        cache.force_dirty(ARENA_PA + 0x5000, 4);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache_gen,
            cache.sequence_number(),
            1u8,
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(diag.ubo_bind_p1_vol_syncs, 3);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, ARENA_VA + 0x5000, 0x100);
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache_gen,
            cache.sequence_number(),
            1u8,
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(
            renderer.get_buffer_data(arena.handle(), 0x5000, 4),
            vec![0xCA, 0xFE, 0xBA, 0xBE]
        );

        // 5) GPU write (`signal_modified`) on page 0 invalidates page 0's
        //    volatile CPU-write stamp (re-syncing fresh CPU bytes on the next
        //    bind), while bumping `guest_cpu_write_gen` to 2 re-syncs the
        //    non-granular UBO.
        arena.signal_modified(ARENA_PA, 0x40, BufferStage::Compute);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, ARENA_VA, 0x100);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache_gen,
            cache.sequence_number(),
            1u8,
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(
            diag.ubo_bind_p1_vol_syncs, 4,
            "signal_modified must invalidate affected volatile page stamp"
        );
        assert_eq!(
            renderer.get_buffer_data(arena.handle(), 0x200, 4),
            vec![0x99, 0x88, 0x77, 0x66]
        );

        ctx.guest_cpu_write_gen.fetch_add(1, Ordering::AcqRel);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        BufferManager::bind_buffers_multi(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.gp_uniform_buffers,
            false,
            cache_gen,
            cache.sequence_number(),
            1u8,
            true,
            false,
            (None, 0, 0),
            Some(&mut diag),
        );
        assert_eq!(
            renderer.get_buffer_data(small.handle(), 0, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD],
            "guest_cpu_write_gen bump must immediately re-sync non-granular volatile UBO"
        );
    }

    #[test]
    fn surgical_l0_invalidation_preserves_untouched_ib_vb_l0_slots_and_clears_changed_l0() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));

        // Two distinct 64 MiB L0 slots (slot 4 and slot 6).
        const L0_A_IB_VA: u64 = 4u64 << GPU_VA_L0_SHIFT;
        const L0_A_VB_VA: u64 = L0_A_IB_VA + 0x1_0000;
        const L0_B_IB_VA: u64 = 6u64 << GPU_VA_L0_SHIFT;
        const L0_B_VB_VA: u64 = L0_B_IB_VA + 0x1_0000;

        const PA_A_IB: u64 = 0x1_0000;
        const PA_A_VB: u64 = 0x2_0000;
        const PA_B_IB: u64 = 0x3_0000;
        const PA_B_VB: u64 = 0x4_0000;
        const NEW_PA_A_IB: u64 = 0x10_0000;
        const NEW_PA_A_VB: u64 = 0x11_0000;

        mm.map(PA_A_IB, L0_A_IB_VA, 0x8000, PteKind::Pitch);
        mm.map(PA_A_VB, L0_A_VB_VA, 0x8000, PteKind::Pitch);
        mm.map(PA_B_IB, L0_B_IB_VA, 0x8000, PteKind::Pitch);
        mm.map(PA_B_VB, L0_B_VB_VA, 0x8000, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        for pa in [PA_A_IB, PA_A_VB, PA_B_IB, PA_B_VB] {
            cache.create_buffer(pa, 0x8000, BufferStage::VertexBuffer);
        }

        let mut bm = BufferManager::new();
        bm.set_index_buffer(&mut cache, &mm, L0_A_IB_VA, 0x400, IndexType::UShort);
        bm.set_index_buffer(&mut cache, &mm, L0_B_IB_VA, 0x400, IndexType::UShort);
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, L0_A_VB_VA, 0x400, 16, 0));
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 1, L0_B_VB_VA, 0x400, 16, 0));

        assert_eq!(bm.ib_contiguous_cache.misses, 2);
        assert_eq!(bm.vb_contiguous_cache.misses, 2);
        let ib_epoch_before = bm.ib_l0.epoch;
        let vb_epoch_before = bm.vb_l0.epoch;

        // Remap ONLY L0 slot 4 (1 changed tracked L0 <= SURGICAL_L0_MAX_CHANGED).
        mm.map(NEW_PA_A_IB, L0_A_IB_VA, 0x2000, PteKind::Pitch);
        mm.map(NEW_PA_A_VB, L0_A_VB_VA, 0x2000, PteKind::Pitch);

        // Untouched L0 slot 6 MUST stay hot (0 extra misses, epoch preserved!).
        let ib_hits_before = bm.ib_contiguous_cache.hits;
        let vb_hits_before = bm.vb_contiguous_cache.hits;
        bm.set_index_buffer(
            &mut cache,
            &mm,
            L0_B_IB_VA + 0x400,
            0x400,
            IndexType::UShort,
        );
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 1, L0_B_VB_VA + 0x400, 0x400, 16, 0));
        assert_eq!(bm.ib_l0.epoch, ib_epoch_before);
        assert_eq!(bm.vb_l0.epoch, vb_epoch_before);
        assert_eq!(bm.ib_contiguous_cache.misses, 2);
        assert_eq!(bm.vb_contiguous_cache.misses, 2);
        assert_eq!(bm.ib_contiguous_cache.hits, ib_hits_before + 1);
        assert_eq!(bm.vb_contiguous_cache.hits, vb_hits_before + 1);
        assert_eq!(
            bm.index_buffer.range,
            MultiRange::single(PA_B_IB + 0x400, 0x400)
        );
        assert_eq!(
            bm.vertex_buffers[1].range,
            MultiRange::single(PA_B_VB + 0x400, 0x400)
        );

        // Changed L0 slot 4 MUST have been surgically cleared and re-translated,
        // reusing its tombstoned slot in place so `len` stays compact at 2.
        bm.set_index_buffer(
            &mut cache,
            &mm,
            L0_A_IB_VA + 0x400,
            0x400,
            IndexType::UShort,
        );
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, L0_A_VB_VA + 0x400, 0x400, 16, 0));
        assert_eq!(bm.ib_contiguous_cache.misses, 3);
        assert_eq!(bm.vb_contiguous_cache.misses, 3);
        assert_eq!(bm.ib_contiguous_cache.len, 2);
        assert_eq!(bm.vb_contiguous_cache.len, 2);
        assert_eq!(bm.ib_contiguous_cache.tombstone_count, 0);
        assert_eq!(bm.vb_contiguous_cache.tombstone_count, 0);
        assert_eq!(
            bm.index_buffer.range,
            MultiRange::single(NEW_PA_A_IB + 0x400, 0x400)
        );
        assert_eq!(
            bm.vertex_buffers[0].range,
            MultiRange::single(NEW_PA_A_VB + 0x400, 0x400)
        );

        // Tracking > 64 (up to TRACKED_L0_MAX = 128) distinct L0 slots must not
        // overflow, > SURGICAL_L0_MAX_CHANGED simultaneous changes must fall
        // back to FullReset, and exceeding SURGICAL_L0_MAX_PURGES falls back to
        // a clean FullReset while unrelated remaps always remain Unchanged.
        let mut dom = TrackedL0Domain::new();
        let raw0 = mm.remap_generation();
        assert!(matches!(
            dom.resolve_epoch_surgical(&mm, raw0, true),
            L0ResolveOutcome::FullReset(_)
        ));
        for l0 in 10u16..90u16 {
            dom.track_l0(l0, mm.l0_generation(usize::from(l0)));
        }
        assert!(!dom.overflow);
        assert_eq!(dom.len, 80);
        for i in 0u64..5 {
            let va = (10 + i) << GPU_VA_L0_SHIFT;
            mm.map(0x20_0000 + i * 0x1000, va, 0x1000, PteKind::Pitch);
        }
        let raw1 = mm.remap_generation();
        assert!(matches!(
            dom.resolve_epoch_surgical(&mm, raw1, true),
            L0ResolveOutcome::FullReset(ep) if ep == raw1
        ));
        assert_eq!(dom.len, 0);
        assert_eq!(dom.surgical_purges, 0);

        // Repeated surgical purges cap at SURGICAL_L0_MAX_PURGES then FullReset.
        for purge in 0..=SURGICAL_L0_MAX_PURGES {
            let va = 20u64 << GPU_VA_L0_SHIFT;
            dom.track_l0(20, mm.l0_generation(20));
            dom.track_l0(21, mm.l0_generation(21));
            // Unrelated remap (slot 30) stays Unchanged and does not consume purge budget.
            mm.map(0x22_0000, 30u64 << GPU_VA_L0_SHIFT, 0x1000, PteKind::Pitch);
            assert!(matches!(
                dom.resolve_epoch_surgical(&mm, mm.remap_generation(), true),
                L0ResolveOutcome::Unchanged(_)
            ));
            mm.map(0x21_0000, va, 0x1000, PteKind::Pitch);
            let raw_now = mm.remap_generation();
            let outcome = dom.resolve_epoch_surgical(&mm, raw_now, true);
            if purge < SURGICAL_L0_MAX_PURGES {
                assert!(matches!(
                    outcome,
                    L0ResolveOutcome::Surgical { count: 1, .. }
                ));
            } else {
                assert!(matches!(outcome, L0ResolveOutcome::FullReset(ep) if ep == raw_now));
                assert_eq!(dom.surgical_purges, 0);
            }
        }
    }

    #[test]
    fn clean_ib_arena_expands_on_shifted_base_va_when_limit_exceeds_size() {
        use crate::memory::PteKind;
        use crate::memory::buffer::BufferContextOps;
        use crate::memory::buffer::tests_support::{MockContextOps, make_test_deps};

        let (renderer, phys, _) = make_test_deps(0x10_0000);
        let ctx = Arc::new(MockContextOps::new());
        let ctx_clone = Arc::clone(&ctx);
        let ctx_ops: Arc<dyn BufferContextOps> = ctx_clone;
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));

        const ARENA_PA: u64 = 0x1_0000;
        const ARENA_VA: u64 = 0x4_0000_0000;
        const ARENA_SZ: u64 = 0x4_0000; // 256 KiB clean arena
        const OTHER_PA: u64 = 0x6_0000;
        const OTHER_VA: u64 = 0x5_0000_0000;
        mm.map(ARENA_PA, ARENA_VA, ARENA_SZ, PteKind::Pitch);
        mm.map(OTHER_PA, OTHER_VA, 0x1000, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx_ops);
        cache.create_buffer(ARENA_PA, ARENA_SZ, BufferStage::IndexBuffer);
        cache.create_buffer(OTHER_PA, 0x1000, BufferStage::IndexBuffer);
        let arena_buf = cache
            .find_buffer_arc(ARENA_PA, ARENA_SZ)
            .expect("arena buffer");
        arena_buf.synchronize_memory(ARENA_PA, ARENA_SZ);
        let _ = arena_buf.try_mark_whole_clean_for_seq(cache.sequence_number(), ARENA_SZ);
        assert!(arena_buf.is_whole_buffer_clean_fast());

        let mut bm = BufferManager::new();
        let remap_gen = mm.remap_generation();
        let ib_epoch = bm.resolve_ib_epoch(&mm, remap_gen);
        let cache_gen = cache.removal_generation();
        let frame = cache.frame_number();

        // Warm ARENA_VA then shift away to OTHER_VA so the next ARENA_VA bind
        // hits `ib_region_hash` / `index_buffer_pools` with `gpu_va != prev_gpu_va`.
        let _ = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA,
            0x400,
            0x400,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        let _ = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            OTHER_VA,
            0x400,
            0x1000,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );

        // Even when `gpu_va != prev_gpu_va` (Draw 1 on a shifted base inside a
        // whole-buffer-clean IB arena), `expand_clean_ib_bind_size(..., false)`
        // expands immediately up to `clamped_limit` without scanning granular
        // bitmaps, avoiding a redundant Draw-2 IB rebind.
        let (_, covered_shifted, _) = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA + 0x1000,
            0x400,
            ARENA_SZ - 0x1000,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        assert_eq!(covered_shifted, ARENA_SZ - 0x1000);
        assert_eq!(bm.index_buffer_covering.verified_size, ARENA_SZ - 0x1000);
        bm.index_buffer_dirty = false;

        // Draw 2 growing the same base hits `index_buffer_covering` directly
        // with zero IB rebind (`index_buffer_dirty` remains false).
        let (_, covered, _) = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA + 0x1000,
            0x800,
            ARENA_SZ - 0x1000,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        assert_eq!(covered, ARENA_SZ - 0x1000);
        assert!(!bm.index_buffer_dirty);
    }

    #[test]
    fn ubo_region_hash_four_way_bounded_window_insert_does_not_evict_far_neighbors() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x60_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);

        // Map one contiguous 2 MiB arena at `ARENA_VA` (spanning 16 granules of
        // 128 KiB each), and locate a disjoint granule `collide_va` that hashes
        // into the SAME `ubo_region_hash` set as granule +5 (strictly outside
        // the bounded 4-granule fill window `[0..4)`).
        const ARENA_PA: u64 = 0x10_0000;
        const ARENA_VA: u64 = 0x4_0000_0000;
        const ARENA_SZ: u64 = 0x20_0000;
        mm.map(ARENA_PA, ARENA_VA, ARENA_SZ, PteKind::Pitch);
        cache.create_buffer(ARENA_PA, ARENA_SZ, BufferStage::Vertex);

        let far_granule_set = ubo_region_hash_set(ARENA_VA + (5 << UBO_REGION_HASH_SHIFT));
        assert!(
            !(0..UBO_REGION_HASH_FILL_GRANULES).any(|g| ubo_region_hash_set(
                ARENA_VA + (g << UBO_REGION_HASH_SHIFT)
            ) == far_granule_set)
        );
        let collide_va = (1u64..4096)
            .map(|k| 0x5_0000_0000 + (k << UBO_REGION_HASH_SHIFT))
            .find(|&va| ubo_region_hash_set(va) == far_granule_set)
            .expect("colliding granule VA");

        // Map and create all 4 disjoint 4 KiB UBOs BEFORE binding so `ubo_epoch`
        // stays stable across all 4 hash inserts.
        for i in 0..4u64 {
            let pa = 0x40_0000 + i * 0x1_0000;
            let va = collide_va + i * 0x4000;
            mm.map(pa, va, 0x4000, PteKind::Pitch);
            cache.create_buffer(pa, 0x4000, BufferStage::Vertex);
        }

        // Fill all 4 ways of `far_granule_set` using the 4 disjoint UBOs.
        let mut bm = BufferManager::new();
        for i in 0..4u64 {
            let va = collide_va + i * 0x4000;
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, va, 0x1000);
        }
        let before_neighbor_ways = bm.ubo_region_hash[far_granule_set];
        assert!(
            before_neighbor_ways
                .iter()
                .all(|e| e.va_base != u64::MAX && e.va_end > e.va_base),
            "all 4 ways of colliding neighbor granule set must be populated"
        );

        // Bind the first granule of the 2 MiB arena (`ARENA_VA`): bounded
        // 4-granule fill must populate granules `0..4` without pre-filling into
        // `far_granule_set` (granule +5) or evicting its 4 entries.
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, ARENA_VA, 0x1000);
        assert_eq!(
            bm.ubo_region_hash[far_granule_set].map(|e| (e.va_base, e.va_end, e.pa_base)),
            before_neighbor_ways.map(|e| (e.va_base, e.va_end, e.pa_base)),
            "bounded 4-granule UBO hash insert must not overwrite far granule sets"
        );
        for g in 0..UBO_REGION_HASH_FILL_GRANULES {
            let g_va = ARENA_VA + (g << UBO_REGION_HASH_SHIFT);
            let g_set = ubo_region_hash_set(g_va);
            assert!(
                bm.ubo_region_hash[g_set]
                    .iter()
                    .any(|e| e.va_base <= g_va && e.va_end >= g_va + 0x1000),
                "granule {g} of ARENA_VA must be installed in ubo_region_hash"
            );
        }
    }

    #[test]
    fn compute_layout_hash_skips_identical_programs_and_sync_limits_truncate_ubo_sync() {
        use crate::engine::test_utils::MockProgram;
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::{
            MockContextOps, MockCpuMemory, MockRendererOps,
        };
        use crate::memory::buffer::{BufferContextOps, BufferRendererOps};
        use crate::shader::{GpuChannelComputeState, ShaderSpecializationState};

        let make_cp = |ubos: &[(i32, u8)], ssbos: &[(i32, u8)]| {
            let state = GpuChannelComputeState::default();
            let mut program = CachedShaderProgram::new(
                Arc::new(MockProgram),
                ShaderSpecializationState::new_compute(&state),
                vec![None],
            );
            program.bindings.constant_buffer_bindings = vec![
                ubos.iter()
                    .map(|&(binding, slot)| BufferDescriptor::new(0, binding, slot))
                    .collect(),
            ];
            program.bindings.storage_buffer_bindings = vec![
                ssbos
                    .iter()
                    .map(|&(binding, slot)| BufferDescriptor::new(0, binding, slot))
                    .collect(),
            ];
            Arc::new(program)
        };

        let cp_a = make_cp(&[(0, 0)], &[(0, 0)]);
        let cp_b_same = make_cp(&[(0, 0)], &[(0, 0)]);
        let cp_c_diff = make_cp(&[(0, 0), (1, 1)], &[(0, 0)]);

        let mut bm = BufferManager::new();
        let sizes_256 = [256u32, 512];
        let sizes_512 = [512u32, 512];

        // 1) Distinct compute shaders sharing identical `(UBO, SSBO, ubo_used_sizes)`
        //    must hit `last_cp_buf_layout_hash` and skip `set_bindings_with_sizes`.
        bm.set_compute_program_buffer_bindings_with_sizes(&cp_a, Some(&sizes_256));
        assert_eq!(bm.cp_uniform_buffers.sync_limits[0], 256);
        bm.cp_uniform_buffers.sync_limits[0] = 1; // sentinel overwritten only if set_bindings runs
        bm.set_compute_program_buffer_bindings_with_sizes(&cp_b_same, Some(&sizes_256));
        assert_eq!(
            bm.cp_uniform_buffers.sync_limits[0], 1,
            "identical compute layout hash must skip set_bindings_with_sizes"
        );

        // Changing `ubo_used_sizes` or descriptors must invalidate the hash and re-apply.
        bm.set_compute_program_buffer_bindings_with_sizes(&cp_b_same, Some(&sizes_512));
        assert_eq!(bm.cp_uniform_buffers.sync_limits[0], 512);
        bm.set_compute_program_buffer_bindings_with_sizes(&cp_c_diff, Some(&sizes_512));
        assert_eq!(bm.cp_uniform_buffers.count, 2);

        // `rebind` resets `last_cp_buf_layout_hash` so the next bind re-applies.
        bm.set_compute_program_buffer_bindings_with_sizes(&cp_a, Some(&sizes_256));
        bm.rebind();
        bm.cp_uniform_buffers.sync_limits[0] = 1;
        bm.set_compute_program_buffer_bindings_with_sizes(&cp_b_same, Some(&sizes_256));
        assert_eq!(bm.cp_uniform_buffers.sync_limits[0], 256);

        // 2) `bind_buffers_single` must synchronize only `sync_limits[i]` bytes
        //    (not the entire 16 KiB UBO) and leave trailing pages untouched.
        const UBO_PA: u64 = 0x1_0000;
        const UBO_VA: u64 = 0x2_0000_0000;
        const UBO_SZ: u64 = 0x4000;
        let renderer = Arc::new(MockRendererOps::new());
        let renderer_ops: Arc<dyn BufferRendererOps> = Arc::<MockRendererOps>::clone(&renderer);
        let cpu_mem = Box::new(MockCpuMemory::new(0x4_0000));
        let phys = Arc::new(crate::memory::PhysicalMemory::new(cpu_mem));
        let ctx = Arc::new(MockContextOps::new());
        let ctx_ops: Arc<dyn BufferContextOps> = Arc::<MockContextOps>::clone(&ctx);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(UBO_PA, UBO_VA, UBO_SZ, PteKind::Pitch);
        let mut cache = BufferCache::new(renderer_ops, Arc::clone(&phys), ctx_ops);
        cache.create_buffer(UBO_PA, UBO_SZ, BufferStage::Compute);
        let ubo_buf = cache.find_buffer_arc(UBO_PA, UBO_SZ).expect("ubo buffer");
        // Complete initial cold upload so all 4 pages start clean and tracked.
        ubo_buf.synchronize_memory(UBO_PA, UBO_SZ);

        // Write distinct markers on page 0 (+0x0000) and page 2 (+0x2000),
        // leaving page 1 (+0x1000) clean so forward dirty-span coalescing
        // stops before page 2.
        phys.write(UBO_PA, &[0xAB; 4]);
        phys.write(UBO_PA + 0x2000, &[0xCD; 4]);
        phys.cpu_memory()
            .signal_memory_tracking(UBO_PA, 0x1000, true, false, None);
        phys.cpu_memory()
            .signal_memory_tracking(UBO_PA + 0x2000, 0x1000, true, false, None);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);

        let remap_gen = mm.remap_generation();
        let cache_gen = cache.removal_generation();
        let ubo_epoch = bm.resolve_ubo_epoch(&mm, remap_gen);
        let (post_cache_gen, _) = bm.set_compute_uniform_buffer_with_gens(
            &mut cache, &mm, 0, UBO_VA, UBO_SZ, remap_gen, cache_gen, ubo_epoch,
        );
        assert_eq!(post_cache_gen, cache_gen);
        assert_eq!(
            std::mem::size_of::<CompactPool>(),
            40,
            "cp_ubo_pool must stay zero-Arc 40B CompactPool"
        );

        let mut ranges = Vec::new();
        let seq = cache.sequence_number();
        let (_, _, _, fdg_ubo, _) = crate::memory::buffer::global_buffer_fdg_by_kind();
        BufferManager::bind_buffers_single(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.cp_uniform_buffers,
            false,
            cache_gen,
            seq,
            false,
            false,
            (None, fdg_ubo, fdg_ubo),
        );
        assert_eq!(bm.cp_uniform_buffers.cached[0].last_sync_size, 256);
        assert_eq!(
            renderer.get_buffer_data(ubo_buf.handle(), 0, 4),
            vec![0xAB; 4]
        );
        assert_eq!(
            renderer.get_buffer_data(ubo_buf.handle(), 0x2000, 4),
            vec![0; 4],
            "page 2 past sync_limits[0]=256 must not be synchronized"
        );
        assert_eq!(bm.cp_uniform_buffers.all_active_synced_seq, seq);

        // 3) Unrelated UBO `fdg_ubo` bump with disjoint bloom mask (`0`) must
        //    hit the whole-stage `ubo_dirty_bloom` fast-skip in O(1).
        let next_fdg = fdg_ubo.wrapping_add(1);
        BufferManager::bind_buffers_single(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.cp_uniform_buffers,
            false,
            cache_gen,
            seq,
            true,
            false,
            (Some(0), fdg_ubo, next_fdg),
        );
        assert_eq!(ranges.len(), 0);
        assert_eq!(bm.cp_uniform_buffers.all_active_synced_fdg_ubo, next_fdg);
    }

    #[test]
    fn streaming_volatile_ubo_uploads_full_page_once_and_covers_same_page_slices() {
        use crate::memory::buffer::tests_support::{
            MockContextOps, MockCpuMemory, MockRendererOps,
        };
        use crate::memory::buffer::{BufferContextOps, BufferRendererOps};
        use crate::memory::pte_kind::PteKind;
        use ryujinx_graphics_shader::descriptors::BufferDescriptor;

        const ARENA_PA: u64 = 0x1_0000;
        const ARENA_VA: u64 = 0x2_0000_0000;
        const ARENA_SZ: u64 = 0x4000;

        let renderer = Arc::new(MockRendererOps::new());
        let renderer_ops: Arc<dyn BufferRendererOps> = Arc::<MockRendererOps>::clone(&renderer);
        let cpu_mem = Box::new(MockCpuMemory::new(0x4_0000));
        let phys = Arc::new(crate::memory::PhysicalMemory::new(cpu_mem));
        let ctx = Arc::new(MockContextOps::new());
        ctx.guest_cpu_write_gen.store(1, Ordering::Relaxed);
        let ctx_ops: Arc<dyn BufferContextOps> = Arc::<MockContextOps>::clone(&ctx);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(ARENA_PA, ARENA_VA, ARENA_SZ, PteKind::Pitch);
        let mut cache = BufferCache::new(renderer_ops, Arc::clone(&phys), ctx_ops);
        cache.create_buffer(ARENA_PA, ARENA_SZ, BufferStage::Compute);
        let buf = cache.find_buffer_arc(ARENA_PA, ARENA_SZ).expect("arena");
        buf.synchronize_memory(ARENA_PA, ARENA_SZ);

        // Promote page 0 to volatile and actively changing (`change_score >= 12`),
        // then enter the 14/16 hash-free streaming window (`frame_number == 2`).
        for iter in 0u32..24 {
            ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            phys.write_untracked(ARENA_PA, &iter.to_le_bytes());
            phys.cpu_memory()
                .signal_memory_tracking(ARENA_PA, 0x1000, true, false, None);
            buf.synchronize_memory_exact(ARENA_PA, 0x1000);
        }
        assert!(buf.is_range_volatile_only_fast(ARENA_PA, 0x1000));
        ctx.frame_number.store(2, Ordering::Relaxed);

        let mut bm = BufferManager::new();
        bm.set_compute_buffer_bindings(&CachedShaderBindings {
            texture_bindings: vec![],
            image_bindings: vec![],
            constant_buffer_bindings: vec![vec![BufferDescriptor::new(0, 0, 0)]],
            storage_buffer_bindings: vec![vec![]],
            texture_counts: vec![],
            max_texture_binding: -1,
            max_image_binding: -1,
        });

        // Write distinct data to chunk 0 (+0x000) and chunk 2 (+0x200) on page 0.
        phys.write_untracked(ARENA_PA, &[0x11, 0x22, 0x33, 0x44]);
        phys.write_untracked(ARENA_PA + 0x200, &[0xAA, 0xBB, 0xCC, 0xDD]);
        ctx.guest_cpu_write_gen.fetch_add(1, Ordering::AcqRel);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        let seq = cache.sequence_number();
        let cache_gen = cache.removal_generation();
        let mut ranges = Vec::new();
        renderer.set_data_calls.store(0, Ordering::Relaxed);

        // 1) Bind chunk 0 (`+0x000..+0x100`): hash-free full-page streaming
        //    uploads the entire 4 KiB page ONCE and stamps `verified_page_seq`.
        bm.set_compute_uniform_buffer(&mut cache, &mm, 0, ARENA_VA, 0x100);
        BufferManager::bind_buffers_single(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.cp_uniform_buffers,
            false,
            cache_gen,
            seq,
            false,
            false,
            (None, 0, 0),
        );
        assert_eq!(renderer.set_data_calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            renderer.get_buffer_data(buf.handle(), 0, 4),
            vec![0x11, 0x22, 0x33, 0x44]
        );
        assert_eq!(
            renderer.get_buffer_data(buf.handle(), 0x200, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD],
            "full 4 KiB streaming upload must cover sibling slices on page 0"
        );
        assert_eq!(
            bm.cp_uniform_buffers.cached[0].verified_page_seq, seq,
            "full 4 KiB streaming upload must stamp verified_page_seq"
        );

        // 2) Immediately bind chunk 2 (`+0x200..+0x300`) on the SAME slot, SAME
        //    `cur_seq`, and SAME `cur_cpu_gen`: hits `verified_page_covers`
        //    with ZERO additional uploads.
        bm.set_compute_uniform_buffer(&mut cache, &mm, 0, ARENA_VA + 0x200, 0x100);
        BufferManager::bind_buffers_single(
            &mut ranges,
            &cache,
            &mut bm.phys_buf_cache,
            &mut bm.multi_buf_cache,
            &mut bm.recent_multi_bufs,
            None,
            &mut bm.cp_uniform_buffers,
            false,
            cache_gen,
            seq,
            true,
            true,
            (None, 0, 0),
        );
        assert_eq!(
            renderer.set_data_calls.load(Ordering::Relaxed),
            1,
            "same-page +0x200 bind must hit verified_page_covers with zero extra uploads"
        );
        assert_eq!(
            renderer.get_buffer_data(buf.handle(), 0x200, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD],
        );
    }

    #[test]
    fn contiguous_region_cache_indexes_1_5_mib_arena_in_large_slots() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        assert_eq!(CONTIGUOUS_LARGE_SLOT_MIN_BYTES, 1024 * 1024);
        assert_eq!(std::mem::size_of::<ContiguousHotMeta>(), 32);

        let (renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        const PA: u64 = 0x10_0000;
        const VA: u64 = 0x8_0000_0000;
        const SZ: u64 = 0x18_0000; // 1.5 MiB: strictly inside the former 1..2 MiB dead zone
        mm.map(PA, VA, SZ, PteKind::Pitch);
        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        cache.create_buffer(PA, SZ, BufferStage::Vertex);
        let buf = cache.find_buffer_arc(PA, SZ).expect("1.5 MiB buffer");

        let mut region_cache = ContiguousRegionCache::<256>::new();
        let remap_gen = mm.remap_generation();
        let cache_gen = cache.removal_generation();
        let slot = region_cache
            .insert_with_lookahead(VA, SZ, PA, buf, remap_gen, cache_gen, 1, None, 0, 0)
            .expect("1.5 MiB slot");
        assert!(
            region_cache.large_slots[..usize::from(region_cache.large_len)]
                .contains(&(slot as u16)),
            "1.5 MiB arena must be indexed in large_slots"
        );
        // Probe +0x14_0000 (1.25 MiB, strictly past the 16 x 64 KiB = 1 MiB va_hint cap
        // and not in the final 64 KiB bucket +0x17_0000).
        assert_eq!(
            region_cache
                .lookup_with_index(VA + 0x14_0000, VA + 0x14_1000, remap_gen, cache_gen, 1,),
            Some((PA + 0x14_0000, slot))
        );
    }

    #[test]
    fn precomputed_graphics_program_bindings_skip_unchanged_stages_and_track_ubo_slot_gen() {
        use crate::engine::test_utils::MockProgram;
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::shader::{
            CachedShaderStage, GpuChannelGraphicsState, ShaderSpecializationState,
        };
        use ryujinx_graphics_shader::enums::ShaderStage;
        use ryujinx_graphics_shader::program::ShaderProgramInfo;

        let make_gp = |vs_cb: &[(i32, u8)], fs_cb: &[(i32, u8)]| {
            let gs = GpuChannelGraphicsState::default();
            let vs_info = ShaderProgramInfo {
                stage: ShaderStage::Vertex,
                c_buffers: vs_cb
                    .iter()
                    .map(|&(binding, slot)| BufferDescriptor::new(0, binding, slot))
                    .collect(),
                ..ShaderProgramInfo::default()
            };
            let fs_info = ShaderProgramInfo {
                stage: ShaderStage::Fragment,
                c_buffers: fs_cb
                    .iter()
                    .map(|&(binding, slot)| BufferDescriptor::new(0, binding, slot))
                    .collect(),
                ..ShaderProgramInfo::default()
            };
            let shaders = vec![
                None,
                Some(CachedShaderStage::new(Some(vs_info), None, None)),
                None,
                None,
                None,
                Some(CachedShaderStage::new(Some(fs_info), None, None)),
            ];
            Arc::new(CachedShaderProgram::new(
                Arc::new(MockProgram),
                ShaderSpecializationState::new_graphics(&gs, None, None),
                shaders,
            ))
        };

        let prog_a = make_gp(&[(0, 0), (1, 1)], &[(2, 2)]);
        let prog_b_same_vs = make_gp(&[(0, 0), (1, 1)], &[(2, 3)]);
        let prog_c_same_layout = make_gp(&[(0, 0), (1, 1)], &[(2, 3)]);

        let mut bm = BufferManager::new();
        bm.set_graphics_program_buffer_bindings_precomputed(&prog_a);
        assert_eq!(bm.gp_uniform_buffers[0].count, 2);
        assert_eq!(bm.gp_uniform_buffers[4].count, 1);
        assert_eq!(bm.gp_uniform_buffers[4].bindings[0].slot, 2);

        // Sentinel on VS stage 0: switching to `prog_b_same_vs` changes only FS (stage 4),
        // so VS must skip in one `u64` hash compare while FS updates cleanly.
        bm.gp_uniform_buffers[0].sync_limits[0] = 777;
        bm.set_graphics_program_buffer_bindings_precomputed(&prog_b_same_vs);
        assert_eq!(
            bm.gp_uniform_buffers[0].sync_limits[0], 777,
            "unchanged VS stage must skip via stage_layout_hash"
        );
        assert_eq!(bm.gp_uniform_buffers[4].bindings[0].slot, 3);

        // Distinct program with identical whole layout skips immediately.
        bm.gp_uniform_buffers[4].sync_limits[0] = 888;
        bm.set_graphics_program_buffer_bindings_precomputed(&prog_c_same_layout);
        assert_eq!(
            bm.gp_uniform_buffers[4].sync_limits[0], 888,
            "identical whole layout hash must skip all stages"
        );

        // Verify per-slot `graphics_uniform_slot_generation`.
        let (renderer, phys, ctx) = make_test_deps(0x10_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(0x1_0000, 0x1_0000_0000, 0x1_0000, PteKind::Pitch);
        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        let g00 = bm.graphics_uniform_slot_generation(0, 0);
        let g42 = bm.graphics_uniform_slot_generation(4, 2);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, 0x1_0000_0000, 0x1000);
        assert_ne!(bm.graphics_uniform_slot_generation(0, 0), g00);
        assert_eq!(bm.graphics_uniform_slot_generation(4, 2), g42);
        bm.rebind();
        assert_ne!(bm.graphics_uniform_slot_generation(4, 2), g42);
    }

    #[test]
    fn graphics_ubo_slots_signature_ignores_rebind_compute_and_ib_granular_expand_alternating() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        // 1) `graphics_ubo_slots_signature` must ignore `rebind_compute()` so
        //    compute dispatches never invalidate graphics settled Tier-1, while
        //    full `rebind()` still invalidates it.
        let mut bm = BufferManager::new();
        let masks = [1u32, 0, 0, 0, 1u32];
        let sig0 = bm.graphics_ubo_slots_signature(&masks);
        bm.rebind_compute();
        assert_eq!(
            bm.graphics_ubo_slots_signature(&masks),
            sig0,
            "compute-only rebind_compute must not disturb graphics_ubo_slots_signature"
        );
        bm.rebind();
        assert_ne!(
            bm.graphics_ubo_slots_signature(&masks),
            sig0,
            "full channel rebind must advance graphics_ubo_slots_signature"
        );

        // 2) `allow_granular_scan = true` unconditionally expands clean ranges
        //    even when alternating across IBs in a granular buffer with one
        //    dirty page elsewhere, AND the 2 MiB coarse hash covers multi-MiB
        //    arenas far outside the fine hash fill window.
        const ARENA_PA: u64 = 0x10_0000;
        const ARENA_VA: u64 = 0x3_0000_0000;
        const ARENA_SZ: u64 = 0x40_0000; // 4 MiB (>= 1 MiB coarse threshold, > 1 MiB fine fill)
        let (renderer, phys, ctx) = make_test_deps(0x60_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(ARENA_PA, ARENA_VA, ARENA_SZ, PteKind::Pitch);
        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        cache.create_buffer(ARENA_PA, ARENA_SZ, BufferStage::IndexBuffer);
        let arena_buf = cache
            .find_buffer_arc(ARENA_PA, ARENA_SZ)
            .expect("arena buffer");
        // Sync once so granular pages are clean, then dirty ONLY the very last
        // page (leaving the buffer NOT whole-buffer-clean, while earlier pages
        // remain granular-clean!).
        arena_buf.synchronize_memory(ARENA_PA, ARENA_SZ);
        phys.cpu_memory().signal_memory_tracking(
            ARENA_PA + ARENA_SZ - 0x1000,
            0x1000,
            true,
            false,
            None,
        );
        assert!(arena_buf.is_granular());
        assert!(!arena_buf.is_whole_buffer_clean_fast());

        let remap_gen = mm.remap_generation();
        let ib_epoch = bm.resolve_ib_epoch(&mm, remap_gen);
        let cache_gen = cache.removal_generation();
        let frame = cache.frame_number();

        // Bind IB A at offset 0 (populates fine + 2 MiB coarse IB hash). Because
        // `arena_buf` has no volatile pages, Draw 1 immediately expands up to
        // `clamped_limit` even when alternating across IB bases.
        let (_, cov_a, _) = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA,
            0x400,
            0x1_0000,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        assert!(
            cov_a >= 0x1_0000,
            "clean granular IB A must expand on Draw 1 up to clamped limit (got {cov_a:#x})"
        );

        // Clear inline pools so +3 MiB (outside the 1 MiB fine hash window)
        // MUST resolve via the 2 MiB coarse IB hash and immediately expand on Draw 1.
        bm.index_buffer_pools.fill(CompactPool::EMPTY);
        let misses_before = bm.ib_contiguous_cache.misses;
        let (_, cov_b, _) = bm.set_index_buffer_fast(
            &mut cache,
            &mm,
            ARENA_VA + 0x30_0000,
            0x400,
            0x1_0000,
            IndexType::UShort,
            remap_gen,
            ib_epoch,
            cache_gen,
            frame,
        );
        assert_eq!(
            bm.ib_contiguous_cache.misses, misses_before,
            "2 MiB coarse IB hash must resolve +3 MiB offset without missing"
        );
        assert!(
            cov_b >= 0x1_0000,
            "alternating granular IB B must expand clean range on Draw 1 (got {cov_b:#x})"
        );

        // 3) Fused `probe_vb_region_cached_slot` + `set_vertex_buffer_fast_with_hint`
        //    hits the 2 MiB coarse VB hash across +3 MiB and binds identically.
        let vb_epoch = bm.resolve_vb_epoch(&mm, remap_gen);
        let (mapped_init, cg_vb) = bm.set_vertex_buffer_fast(
            &mut cache, &mm, 0, ARENA_VA, 0x2_0000, 16, 0, remap_gen, vb_epoch, cache_gen, frame,
        );
        assert!(mapped_init);
        bm.vertex_buffers_pool[0].clear();
        bm.vb_shared_pools.fill(CompactPool::EMPTY);
        let frame_tag = (frame & 0x7FFF_FFFF) as u32;
        let hint = bm
            .probe_vb_region_cached_slot(
                0,
                ARENA_VA + 0x30_0000,
                0x2_0000,
                remap_gen,
                vb_epoch,
                cg_vb,
                frame_tag,
            )
            .expect("coarse 2 MiB VB hash must return region hint for +3 MiB offset");
        assert_eq!(hint.src, VB_HINT_SRC_HASH);
        let (mapped_fused, _) = bm.set_vertex_buffer_fast_with_hint(
            &mut cache,
            &mm,
            0,
            ARENA_VA + 0x30_0000,
            0x2_0000,
            16,
            0,
            remap_gen,
            vb_epoch,
            cg_vb,
            frame,
            Some(hint),
        );
        assert!(mapped_fused);
        assert_eq!(
            bm.vertex_buffer_range(0).get_sub_range(0).address(),
            ARENA_PA + 0x30_0000
        );
    }

    #[test]
    fn rebind_host_buffers_preserves_ubo_slot_generations_across_cache_gen() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x10_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        const UBO_VA: u64 = 0x6_0000_0000;
        mm.map(0x1_0000, UBO_VA, 0x4000, PteKind::Pitch);
        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        let mut bm = BufferManager::new();
        bm.enable_lazy_gp_ubos();

        let masks = [1u32 << 0, 0, 0, 0, 0];
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, UBO_VA, 0x1000);
        bm.resolve_pending_gp_ubo_masks(&mut cache, &mm, &masks);
        let g0 = bm.graphics_uniform_slot_generation(0, 0);
        let sig0 = bm.graphics_ubo_slots_signature(&masks);
        let cp_gen0 = bm.compute_uniform_slot_generation(0);

        // 1) Host-only `check_cache_generation` (from an unrelated buffer merge)
        //    must NOT bump `graphics_ubo_slot_gen`, `graphics_ubo_slots_signature`,
        //    or `cp_uniform_slot_gen`.
        let cg_after = cache.removal_generation().wrapping_add(1);
        bm.check_cache_generation(cg_after);
        assert_eq!(bm.graphics_uniform_slot_generation(0, 0), g0);
        assert_eq!(bm.graphics_ubo_slots_signature(&masks), sig0);
        assert_eq!(bm.compute_uniform_slot_generation(0), cp_gen0);

        // 2) Actual `(va, size)` change bumps `graphics_ubo_slot_gen` and signature.
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, UBO_VA + 0x1000, 0x1000);
        bm.resolve_pending_gp_ubo_masks(&mut cache, &mm, &masks);
        assert_ne!(bm.graphics_uniform_slot_generation(0, 0), g0);
        let sig1 = bm.graphics_ubo_slots_signature(&masks);
        assert_ne!(sig1, sig0);

        // 3) Full channel `rebind()` still bumps all slot generations and signature.
        let g1 = bm.graphics_uniform_slot_generation(0, 0);
        bm.rebind();
        assert_ne!(bm.graphics_uniform_slot_generation(0, 0), g1);
        assert_ne!(bm.graphics_ubo_slots_signature(&masks), sig1);
        assert_ne!(bm.compute_uniform_slot_generation(0), cp_gen0);
    }

    #[test]
    fn ubo_surgical_l0_remap_and_live_buffer_reuse_preserve_unaffected_slots() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x20_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        // Two UBO regions in distinct L0 slots (1 GiB apart).
        const VA_A: u64 = 0x1_0000_0000;
        const VA_B: u64 = 0x5_0000_0000;
        mm.map(0x1_0000, VA_A, 0x8000, PteKind::Pitch);
        mm.map(0x4_0000, VA_B, 0x8000, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        cache.create_buffer(0x1_0000, 0x8000, BufferStage::Vertex);
        cache.create_buffer(0x4_0000, 0x8000, BufferStage::Fragment);
        let mut bm = BufferManager::new();
        bm.enable_lazy_gp_ubos();

        let masks = [1u32, 0, 0, 0, 1u32];
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, VA_A, 0x100);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 0, VA_B, 0x100);
        assert_eq!(bm.gp_ubo_pending_stages, (1u8 << 0) | (1u8 << 4));
        bm.resolve_pending_gp_ubo_masks(&mut cache, &mm, &masks);
        assert_eq!(bm.gp_ubo_pending_stages, 0);
        assert_eq!(bm.get_graphics_uniform_buffer_address(0, 0), 0x1_0000);
        assert_eq!(bm.get_graphics_uniform_buffer_address(4, 0), 0x4_0000);

        // 1) Surgical L0 remap on VA_B preserves VA_A's cached UBO pool/hash!
        let misses_before_remap = bm.ubo_contiguous_cache.misses;
        mm.map(0x8_0000, VA_B, 0x8000, PteKind::Pitch);
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, VA_A + 0x100, 0x100);
        bm.resolve_pending_gp_ubo_masks(&mut cache, &mm, &masks);
        assert_eq!(
            bm.ubo_contiguous_cache.misses, misses_before_remap,
            "unrelated L0 remap must preserve unaffected UBO region via surgical L0"
        );
        assert_eq!(bm.get_graphics_uniform_buffer_address(0, 0), 0x1_0100);
        // VA_B itself was invalidated and resolves to its new PA 0x8_0000.
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 4, 0, VA_B, 0x100);
        bm.resolve_pending_gp_ubo_masks(&mut cache, &mm, &masks);
        assert_eq!(bm.get_graphics_uniform_buffer_address(4, 0), 0x8_0000);

        // 2) Unrelated `cache_gen` bump (merging an unrelated PA range 0xC_0000)
        //    reuses VA_A's live backing buffer in O(1) without disposing or
        //    re-allocating it.
        let live_arc = Arc::clone(
            bm.gp_uniform_buffers[0].cached[0].bufs[0]
                .as_ref()
                .expect("cached UBO buffer"),
        );
        assert!(!live_arc.is_disposed());
        cache.create_buffer(0xC_0000, 0x2000, BufferStage::Compute);
        let cg_before = cache.removal_generation();
        cache.create_buffer(0xC_1000, 0x3000, BufferStage::Compute);
        assert!(cache.removal_generation() > cg_before);

        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, VA_A + 0x200, 0x100);
        bm.resolve_pending_gp_ubo_masks(&mut cache, &mm, &masks);
        assert_eq!(bm.get_graphics_uniform_buffer_address(0, 0), 0x1_0200);
        assert!(Arc::ptr_eq(
            bm.gp_uniform_buffers[0].cached[0].bufs[0]
                .as_ref()
                .expect("reused live UBO buffer"),
            &live_arc
        ));
        assert_eq!(
            bm.gp_uniform_buffers[0].cached[0].cache_gen,
            cache.removal_generation()
        );
    }

    #[test]
    fn clean_vb_records_verified_pages_and_preserves_clean_state_on_offset_shift() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x10_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        const VB_VA: u64 = 0x7_0000_0000;
        const VB_PA: u64 = 0x1_0000;
        const VB_SZ: u64 = 0x8000;
        mm.map(VB_PA, VB_VA, VB_SZ, PteKind::Pitch);
        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        cache.create_buffer(VB_PA, VB_SZ, BufferStage::VertexBuffer);
        let buf = cache.find_buffer_arc(VB_PA, VB_SZ).expect("vb buf");
        buf.synchronize_memory(VB_PA, VB_SZ);
        let seq = cache.sequence_number();
        assert!(buf.try_mark_whole_clean_for_seq(seq, VB_SZ));
        assert!(buf.is_granular_bitmap_clean_fast());

        let mut bm = BufferManager::new();
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, VB_VA, 0x400, 16, 0));
        let cg = cache.removal_generation();
        assert_eq!(
            bm.update_vertex_buffers(&cache, cg, seq, false, true),
            Some(1)
        );
        assert_eq!(bm.vertex_buffers_cached[0].verified_page_seq, seq);
        assert_eq!(bm.vertex_buffers_cached[0].buf_clean_seq, seq);

        // Moving offset inside the SAME clean granular buffer invalidates the
        // sub-range unconditionally (zero `Arc<Buffer>` derefs on set) while
        // preserving `buf_clean_seq` and `verified_page_seq` so
        // `update_vertex_buffers` resolves the new offset in O(1).
        assert!(bm.set_vertex_buffer(&mut cache, &mm, 0, VB_VA + 0x400, 0x400, 16, 0));
        assert_eq!(bm.vertex_buffers_cached[0].buf_clean_seq, seq);
        assert_eq!(bm.vertex_buffers_cached[0].verified_page_seq, seq);
        assert_eq!(
            bm.update_vertex_buffers(&cache, cg, seq, false, false),
            Some(1)
        );
        assert_eq!(bm.last_bound_vbs[0].buffer.offset, 0x400);
        assert_eq!(bm.vertex_buffers_cached[0].last_addr, VB_PA + 0x400);
    }

    #[test]
    fn cp_sb_contiguous_cache_and_compute_last_bound_host_survive_cache_gen() {
        use crate::engine::test_utils::MockRenderer;
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;

        const CONTIG_VA: u64 = 0x9_0000_0000;
        const CONTIG_PA: u64 = 0x1_0000;
        const CONTIG_SIZE: u64 = 0x1_0000;
        let (renderer, phys, ctx) = make_test_deps(0x10_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(CONTIG_PA, CONTIG_VA, CONTIG_SIZE, PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        cache.create_buffer(CONTIG_PA, CONTIG_SIZE, BufferStage::Compute);
        let mut bm = BufferManager::new();
        let caps = Capabilities {
            storage_buffer_offset_alignment: 16,
            ..Capabilities::default()
        };
        let mut support = SupportBufferUpdater::new();
        bm.cp_storage_buffers
            .set_bindings(&[BufferDescriptor::new(0, 0, 0)]);

        // Cold bind + commit populates `cp_sb_contiguous_cache`, `cp_sb_region_hash`,
        // `cp_sb_pool`, and compute `last_bound_host[0]`.
        assert!(!bm.set_compute_storage_buffer(
            &mut cache,
            &mm,
            &caps,
            0,
            CONTIG_VA,
            0x1000,
            BufferUsageFlags::empty(),
        ));
        bm.commit_compute_bindings(&MockRenderer, &mut cache, &mut support, false);
        let bound_before = bm.cp_storage_buffers.last_bound_host[0];
        assert_eq!(bound_before.0, 0);
        assert_ne!(bound_before.1, BufferRange::EMPTY);
        let remap_gen = mm.remap_generation();

        // Trigger an unrelated `BufferCache` merge at PA `0x6_0000` to bump
        // `removal_generation` (`cache_gen`) without touching `CONTIG_PA`.
        cache.create_buffer(0x6_0000, 0x2000, BufferStage::Compute);
        let cg_before = cache.removal_generation();
        cache.create_buffer(0x6_1000, 0x3000, BufferStage::Compute);
        let cg_after = cache.removal_generation();
        assert!(cg_after > cg_before);

        // `check_cache_generation` preserves VA->PA translations in
        // `cp_sb_contiguous_cache` / `cp_sb_region_hash` / `cp_sb_pool` and
        // does NOT blindly clear compute `last_bound_host` or set `rebind_compute`.
        bm.check_cache_generation(cg_after);
        assert!(bm.cp_sb_contiguous_cache.len > 0);
        assert_eq!(bm.cp_sb_region_hash_gen, remap_gen);
        assert!(!bm.rebind_compute);
        assert_eq!(bm.cp_storage_buffers.last_bound_host[0], bound_before);

        // Re-committing compute bindings sees the exact same host `BufferHandle`
        // and emits ZERO redundant storage buffer rebinds.
        bm.commit_compute_bindings(&MockRenderer, &mut cache, &mut support, false);
        assert!(
            bm.storage_ranges.is_empty(),
            "unchanged compute host BufferHandle must not re-emit storage rebind after cache_gen"
        );
        assert_eq!(bm.cp_storage_buffers.last_bound_host[0], bound_before);

        // Binding another offset inside `CONTIG_VA` after `cache_gen` hits the
        // preserved VA->PA cache and refreshes the backing buffer in place so
        // subsequent `try_lookup_compute_sb_pool_with_frame` succeeds in O(1).
        let cache_len_before = bm.cp_sb_contiguous_cache.len;
        assert!(!bm.set_compute_storage_buffer(
            &mut cache,
            &mm,
            &caps,
            0,
            CONTIG_VA + 0x200,
            0x1000,
            BufferUsageFlags::empty(),
        ));
        assert_eq!(bm.cp_sb_contiguous_cache.len, cache_len_before);
        assert_eq!(
            bm.cp_storage_buffers.buffers[0]
                .range
                .get_sub_range(0)
                .address(),
            CONTIG_PA + 0x200
        );
        let hit = bm.try_lookup_compute_sb_pool_with_frame(
            &mm,
            16,
            CONTIG_VA + 0x400,
            0x100,
            remap_gen,
            cache.removal_generation(),
            cache.frame_number(),
        );
        assert_eq!(
            hit.map(|(pa, sz, _)| (pa, sz)),
            Some((CONTIG_PA + 0x400, 0x100))
        );
    }

    #[test]
    fn gp_ubo_shared_pools_admits_only_multi_granule_ubo_spans() {
        use crate::memory::PteKind;
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x40_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));

        // Multi-granule (512 KiB = 4 granules) streaming UBO arena.
        const BIG_VA: u64 = 0x10_0000_0000;
        const BIG_PA: u64 = 0x1_0000;
        const BIG_SZ: u64 = 0x8_0000;
        mm.map(BIG_PA, BIG_VA, BIG_SZ, PteKind::Pitch);

        // Many small single-granule (4 KiB inside aligned 128 KiB granules) UBOs
        // — more than `GP_UBO_SHARED_POOL_WAYS` — must NOT evict `BIG_VA`.
        const SMALL_COUNT: usize = GP_UBO_SHARED_POOL_WAYS + 8;
        for i in 0..SMALL_COUNT {
            let va = 0x20_0000_0000 + ((i as u64) << UBO_REGION_HASH_SHIFT);
            let pa = 0x10_0000 + ((i as u64) * 0x1000);
            mm.map(pa, va, 0x1000, PteKind::Pitch);
        }

        let mut cache = BufferCache::new(renderer, Arc::clone(&phys), ctx);
        cache.create_buffer(BIG_PA, BIG_SZ, BufferStage::Vertex);
        for i in 0..SMALL_COUNT {
            let pa = 0x10_0000 + ((i as u64) * 0x1000);
            cache.create_buffer(pa, 0x1000, BufferStage::Vertex);
        }

        let mut bm = BufferManager::new();
        // Bind the multi-granule arena first -> MUST be admitted to `gp_ubo_shared_pools`.
        bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 0, BIG_VA, 0x100);
        assert!(
            bm.gp_ubo_shared_pools
                .iter()
                .any(|p| p.contains_va(BIG_VA, BIG_VA + BIG_SZ)),
            "multi-granule UBO arena must be admitted to gp_ubo_shared_pools"
        );

        // Bind `SMALL_COUNT` single-granule UBOs -> none may be admitted, and
        // `BIG_VA` must remain resident in `gp_ubo_shared_pools`.
        for i in 0..SMALL_COUNT {
            let va = 0x20_0000_0000 + ((i as u64) << UBO_REGION_HASH_SHIFT);
            bm.set_graphics_uniform_buffer(&mut cache, &mm, 0, 1, va, 0x100);
        }
        assert!(
            bm.gp_ubo_shared_pools
                .iter()
                .any(|p| p.contains_va(BIG_VA, BIG_VA + BIG_SZ)),
            "small single-granule UBOs must not evict multi-granule arena from gp_ubo_shared_pools"
        );
        assert!(
            !bm.gp_ubo_shared_pools.iter().any(|p| p.va_end > p.va_base
                && ((p.va_end - 1) >> UBO_REGION_HASH_SHIFT)
                    <= (p.va_base >> UBO_REGION_HASH_SHIFT)),
            "single-granule UBO spans must never be admitted to gp_ubo_shared_pools"
        );
    }
}
