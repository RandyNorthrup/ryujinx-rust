// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Buffer cache -- manages GPU buffer creation, merging, and lookup.
//!
//! Ensures non-overlapping physical buffers and handles overlap resolution
//! by merging small buffers into larger ones.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.BufferCache`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;

use ryujinx_graphics_gal::types::{BufferHandle, BufferRange};
use ryujinx_memory::range::{
    AddressRange, MemoryRange, MultiRange, MultiRangeItem, MultiRangeList, NonOverlappingRange,
    NonOverlappingRangeList,
};

use super::bda_page_table::ExcludedBlRanges;
use super::buffer::{
    BOUND_KIND_TBO, BOUND_KIND_UBO, BdaDirtyQueue, Buffer, BufferContextOps, BufferRendererOps,
    RangeDirtyClass, VirtualBufferDependency,
};
use super::memory_manager::{MemoryManager, PendingUnmaps};
use super::multi_range_buffer::MultiRangeBuffer;
use super::physical_memory::PhysicalMemory;
use super::{BufferStage, PTE_UNMAPPED};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const BUFFER_ALIGNMENT_SIZE: u64 = 0x1000;
const BUFFER_ALIGNMENT_MASK: u64 = BUFFER_ALIGNMENT_SIZE - 1;

/// Alignment required for sparse buffer mappings.
pub const SPARSE_BUFFER_ALIGNMENT_SIZE: u64 = 0x10000;

/// Max speculative growth when extending a buffer sequentially (4 MiB).
const MAX_DYNAMIC_GROWTH_SIZE: u64 = 4 * 1024 * 1024;
/// Soft VRAM budget for cached non-sparse stitched [`MultiRangeBuffer`]s (768 MiB).
const MAX_MULTI_RANGE_BUFFER_BYTES: u64 = 768 * 1024 * 1024;
/// Tighter stitched [`MultiRangeBuffer`] budget on <= 6 GiB VRAM GPUs (256 MiB).
const MAX_MULTI_RANGE_BUFFER_BYTES_LOW_VRAM: u64 = 256 * 1024 * 1024;
/// Soft budget for idle physical host buffers on > 6 GiB GPUs (1024 MiB).
const MAX_PHYSICAL_BUFFER_BYTES: u64 = 1024 * 1024 * 1024;
/// Tighter soft budget for idle physical host buffers on <= 6 GiB GPUs (512 MiB).
const MAX_PHYSICAL_BUFFER_BYTES_LOW_VRAM: u64 = 512 * 1024 * 1024;
/// Minimum physical buffer size eligible for idle pressure eviction (1 MiB).
const MIN_EVICTABLE_PHYSICAL_BUFFER_BYTES: u64 = 1024 * 1024;
/// Minimum untouched presented frames before an idle physical buffer is evicted.
const MIN_PHYSICAL_BUFFER_IDLE_FRAMES: u64 = 180;
/// [`MIN_EVICTABLE_PHYSICAL_BUFFER_BYTES`] on <= 6 GiB GPUs once the budget is exceeded by
/// more than half of it (256 KiB).
const MIN_EVICTABLE_PHYSICAL_BUFFER_BYTES_SEVERE: u64 = 256 * 1024;
/// [`MIN_PHYSICAL_BUFFER_IDLE_FRAMES`] under the same conditions.
const MIN_PHYSICAL_BUFFER_IDLE_FRAMES_SEVERE: u64 = 60;
/// Most bytes of idle physical buffers that one eviction sweep compares with guest memory
/// (64 MiB). The GPU has to copy those the CPU cannot read directly.
const MAX_EVICTION_COMPARE_BYTES: u64 = 64 * 1024 * 1024;
/// [`MAX_EVICTION_COMPARE_BYTES`] for buffers that shaders can still write to (8 MiB).
///
/// Larger ones are never evicted while they can. What the GPU has to copy for this is
/// waited for in the middle of a frame.
const MAX_EXPOSED_EVICTION_COMPARE_BYTES: u64 = 8 * 1024 * 1024;
/// [`MAX_EXPOSED_EVICTION_COMPARE_BYTES`] if the CPU can read all buffers directly (32 MiB).
const MAX_EXPOSED_EVICTION_COMPARE_BYTES_HOST_VISIBLE: u64 = 32 * 1024 * 1024;
/// Minimum presented frames in between two eviction sweeps that look at those buffers, as
/// they may have to wait for the GPU.
const MIN_EXPOSED_EVICTION_INTERVAL_FRAMES: u64 = 30;
/// [`MAX_EVICTION_COMPARE_BYTES`] if the CPU can read all buffers directly (256 MiB).
const MAX_EVICTION_COMPARE_BYTES_HOST_VISIBLE: u64 = 256 * 1024 * 1024;
/// Minimum untouched presented frames before a BDA-exposed buffer is eligible
/// for stale exposed withdrawal/eviction even during continuous `writes_raw`
/// frames (provided a sync point after its last exposure has retired).
const MIN_STALE_EXPOSED_IDLE_FRAMES: u64 = 300;
/// Maximum synchronous unmapped-VRAM `host_equals_guest_memory()` readbacks
/// per exposed-BDA eviction or stale-trim sweep so periodic sweeps never stall
/// a frame.
const MAX_STALE_VRAM_SYNC_READS_PER_TRIM: usize = 2;
/// Wall-clock budget (1.5 ms) for synchronous unmapped-VRAM readbacks in a
/// single exposed-BDA eviction or stale-trim sweep.
const MAX_STALE_VRAM_SYNC_BUDGET_NS: u64 = 1_500_000;
/// Single-candidate size cap (1 MiB) for unmapped-VRAM exposed-BDA candidates
/// while physical buffer usage is at or below half of
/// [`MAX_PHYSICAL_BUFFER_BYTES`] (`<= 512 MiB`).
const MAX_STALE_VRAM_LOW_PRESSURE_CANDIDATE_BYTES: u64 = 1024 * 1024;
/// Physical buffer changes remembered for [`BufferCache::physical_deltas_since`].
const MAX_PHYSICAL_DELTAS: usize = 4096;
/// Number of recent entries at the tail of [`BufferCache::physical_deltas`]
/// checked for overlapping/adjacent range coalescing on push.
const PHYSICAL_DELTA_COALESCE_TAIL: usize = 16;

/// Either of [`Buffer::force_dirty`] and [`Buffer::force_dirty_ubo_inline`].
type ForceDirtyFn = fn(&Buffer, u64, u64);

/// Source of [`BufferCache::id`]s (`0` is never handed out).
static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// BufferRef -- newtype wrapper for orphan-rule compliance
// ---------------------------------------------------------------------------

/// Newtype around `Arc<Buffer>` so we can implement external traits
/// (`AddressRange`, `NonOverlappingRange`) without violating orphan rules.
#[derive(Clone)]
struct BufferRef(Arc<Buffer>);

impl BufferRef {
    const fn inner(&self) -> &Arc<Buffer> {
        &self.0
    }

    fn into_inner(self) -> Arc<Buffer> {
        self.0
    }
}

impl std::ops::Deref for BufferRef {
    type Target = Buffer;
    fn deref(&self) -> &Buffer {
        &self.0
    }
}

impl AddressRange for BufferRef {
    fn address(&self) -> u64 {
        Buffer::address(&self.0)
    }
    fn size(&self) -> u64 {
        Buffer::size(&self.0)
    }
}

impl NonOverlappingRange for BufferRef {
    fn split(&self, _split_address: u64) -> Self {
        // Buffers are never split by the list -- BufferCache removes overlaps
        // before adding, so this is unreachable in practice.
        panic!("Buffer cannot be split");
    }

    fn with_address_size(&self, _address: u64, _size: u64) -> Self {
        panic!("Buffer cannot be resized in place");
    }
}

/// Newtype around `Arc<MultiRangeBuffer>` for storage in [`MultiRangeList`].
#[derive(Clone)]
struct MultiRangeBufferRef(Arc<MultiRangeBuffer>);

impl MultiRangeBufferRef {
    fn into_inner(self) -> Arc<MultiRangeBuffer> {
        self.0
    }
}

impl std::ops::Deref for MultiRangeBufferRef {
    type Target = MultiRangeBuffer;
    fn deref(&self) -> &MultiRangeBuffer {
        &self.0
    }
}

impl PartialEq for MultiRangeBufferRef {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl MultiRangeItem for MultiRangeBufferRef {
    fn range(&self) -> &MultiRange {
        self.0.range()
    }
}

// ---------------------------------------------------------------------------
// BufferCacheEntry -- cached lookup for dirty/modified fast paths
// ---------------------------------------------------------------------------

struct BufferCacheEntry {
    /// Physical address of the buffer region.
    address: u64,
    /// End GPU virtual address (for overlap check).
    end_gpu_address: u64,
    /// Unmapped sequence at time of caching.
    unmapped_sequence: i32,
    /// Cached buffer reference.
    buffer: Arc<Buffer>,
}

impl BufferCacheEntry {
    fn new(address: u64, gpu_va: u64, buffer: Arc<Buffer>) -> Self {
        Self {
            address,
            end_gpu_address: gpu_va.saturating_add(buffer.end_address().saturating_sub(address)),
            unmapped_sequence: buffer.unmapped_sequence(),
            buffer,
        }
    }

    fn new_bounded(address: u64, gpu_va: u64, max_gpu_end: u64, buffer: Arc<Buffer>) -> Self {
        let buf_end = gpu_va.saturating_add(buffer.end_address().saturating_sub(address));
        Self {
            address,
            end_gpu_address: buf_end.min(max_gpu_end),
            unmapped_sequence: buffer.unmapped_sequence(),
            buffer,
        }
    }

    fn is_valid(&self, end_gpu_va: u64) -> bool {
        self.end_gpu_address >= end_gpu_va
            && !self.buffer.is_disposed()
            && self.unmapped_sequence == self.buffer.unmapped_sequence()
    }
}

// ---------------------------------------------------------------------------
// BufferCache
// ---------------------------------------------------------------------------

/// One remembered physical buffer change in [`BufferCache::physical_deltas`].
#[derive(Clone, Copy)]
struct PhysicalDelta {
    /// [`BufferCache::physical_delta_cursor`] value immediately after the most
    /// recent change folded into this entry.
    cursor: u64,
    /// Inclusive start physical address.
    start: u64,
    /// Exclusive end physical address.
    end: u64,
}

/// Per-exposed-buffer tracking metadata used both for O(1)/fast CPU-idle BDA
/// search skipping (detecting write-tracked page faults) and for Pass-3 stale
/// exposed buffer withdrawal after [`MIN_STALE_EXPOSED_IDLE_FRAMES`] idle frames.
struct BdaExposedWatch {
    /// Raw pointer identity (`Arc::as_ptr(&buf) as usize`) for O(1) dedup/removal.
    key: usize,
    /// Weak reference so watching never extends buffer lifetime.
    buf: Weak<Buffer>,
    /// `context.sync_number()` when this buffer was last exposed to BDA.
    exposed_sync: u64,
    /// `context.frame_number()` when this buffer was last exposed to BDA.
    exposed_frame: u64,
    /// `Buffer::granular_dirty_gen()` at the completion of the last full BDA search.
    granular_dirty_gen: u64,
    /// `Buffer::dirty_watch_gen()` at the completion of the last full BDA search.
    dirty_watch_gen: u64,
    /// `Buffer::force_dirty_gen()` at the completion of the last full BDA search.
    force_dirty_gen: u64,
    /// `true` when `buf.size() > BUFFER_ALIGNMENT_SIZE` (granular tracking).
    is_granular: bool,
    /// `true` when `(buf.address() & BUFFER_ALIGNMENT_MASK) != 0`.
    unaligned: bool,
}

/// Buffer cache -- manages creation, lookup, and merging of GPU buffers.
///
/// Buffers are stored in a non-overlapping range list sorted by physical
/// address. When new buffer creation would overlap existing buffers, the
/// existing buffers are removed and a single larger buffer is created that
/// covers the entire range. Data is copied from old buffers to the new one.
/// Non-contiguous GPU VA mappings are backed by [`MultiRangeBuffer`] instances
/// (native sparse buffers when supported, or stitched virtual buffers with
/// two-way physical dependencies otherwise).
pub struct BufferCache {
    /// Non-overlapping list of physical buffers.
    buffers: NonOverlappingRangeList<BufferRef>,
    /// Total bytes held across all live physical buffers in `self.buffers`.
    physical_total_bytes: u64,
    /// Last presented frame at which idle physical buffer eviction ran.
    last_phys_evict_frame: u64,
    /// Whether the last idle physical buffer eviction sweep found nothing to evict.
    last_phys_evict_empty: bool,
    /// Presented frame of the last [`Self::evict_unmodified_exposed_buffers`] that looked at
    /// any buffer.
    last_exposed_evict_frame: Option<u64>,
    /// Presented frame of the last [`Self::trim_stale_exposed_bda_buffers`] check.
    last_stale_bda_trim_frame: Option<u64>,
    /// See [`Self::eviction_generation`].
    eviction_generation: u64,
    /// See [`Self::without_evictions`].
    evictions_paused: bool,
    /// Virtual / sparse buffers spanning multiple non-contiguous physical ranges.
    multi_range_buffers: MultiRangeList<MultiRangeBufferRef>,
    /// Live stitched virtual buffers tracked for LRU eviction under VRAM budget.
    multi_range_entries: Vec<Arc<MultiRangeBuffer>>,
    /// Total bytes held by cached non-sparse stitched virtual buffers.
    multi_range_total_bytes: u64,
    /// Monotonic LRU access counter for `MultiRangeBuffer` eviction.
    multi_range_use_seq: AtomicU64,
    /// Monotonic sequence counter for virtual buffer write-back ordering.
    virtual_modified_sequence: AtomicI32,

    /// Renderer ops (shared across all buffers).
    renderer: Arc<dyn BufferRendererOps>,
    /// Physical memory.
    physical_memory: Arc<PhysicalMemory>,
    /// GPU context ops.
    context: Arc<dyn BufferContextOps>,

    /// Fast-path cache for `ForceDirty` lookups by GPU virtual address.
    dirty_cache: HashMap<u64, BufferCacheEntry>,
    /// Fast-path cache for `CheckModified` lookups.
    modified_cache: HashMap<u64, BufferCacheEntry>,
    /// Whether caches need pruning.
    prune_caches: bool,

    /// Callback invoked when buffers are modified (rebind needed).
    buffers_modified_callback: Option<Box<dyn Fn() + Send + Sync>>,
    /// Monotonic counter incremented whenever an existing host buffer is
    /// replaced/merged/recreated, so channel `BufferManager`s automatically
    /// rebind to live handles instead of keeping stale deleted handles.
    generation: u64,
    /// Part of [`Self::removal_generation`] that is up to this cache.
    removal_generation: u64,
    /// Monotonic generation bumped only when the physical buffer address map
    /// (`self.buffers`) changes (buffer created, merged, or evicted), and not
    /// on data writes, syncs, or handle-only updates.
    struct_gen: u64,
    /// Per-64-MiB physical-address bucket structural generations indexed by
    /// `(pa >> 26) & 63`, bumped whenever a physical buffer overlapping that
    /// bucket is created, merged, or evicted so pushbuffer pages in unrelated
    /// 64 MiB buckets stay valid across buffer-cache churn.
    struct_gen_by_64m: [u64; 64],
    /// Per-4-MiB physical-address bucket structural generations indexed by
    /// `(pa >> 22) & 1023`, bumped whenever a physical buffer overlapping that
    /// bucket is created, merged, or evicted so pushbuffer pages sharing a
    /// 64 MiB region with dynamic UBO/IB/VB allocations stay valid.
    struct_gen_by_4m: Box<[u64; 1024]>,
    /// 8-way MRU range-covering cache `(start, end, Arc<Buffer>)` keyed on
    /// `removal_generation` for O(1) `force_dirty_ubo_inline` and
    /// `is_range_modified` hits across sequential UBO ring offsets without
    /// `HashMap` lookups, `find_overlap`, or `Arc::clone`.
    ubo_inline_cache: [Option<(u64, u64, Arc<Buffer>)>; 8],
    /// `removal_generation` that all live entries in `ubo_inline_cache` belong to.
    ubo_inline_cache_gen: u64,
    /// 16-entry MRU cache of existing physical buffers `(start, end, Arc<Buffer>)`
    /// for O(1) `create_buffer_aligned`, `is_range_modified`,
    /// `resolve_modified_indirect_buffer`, and `get_buffer_range*` fast-path hits
    /// on hot UBO/VB/indirect ring buffers without binary searching
    /// `NonOverlappingRangeList`.
    mru_buffers: [Option<(u64, u64, Arc<Buffer>)>; 16],

    /// Process-unique identity of this cache.
    id: u64,
    /// See [`Self::pending_unmaps`].
    pending_unmaps: Arc<PendingUnmaps>,
    /// See [`Self::check_excluded_bl_ranges`].
    excluded_bl_ranges: ExcludedBlRanges,
    /// Members of `buffers` that shaders can reach through the BDA page table and that
    /// have, or may have, something to upload.
    bda_dirty_queue: Arc<BdaDirtyQueue>,
    /// Sequence number at which those were last checked for tracked CPU writes.
    bda_synced_sequence: Option<i32>,
    /// `true` when `bda_synced_sequence` was advanced via the CPU-idle skip
    /// rather than running [`BdaDirtyQueue::sync_tracked`].
    bda_synced_via_idle_skip: bool,
    /// `true` when `last_bda_*` hold a valid post-sync snapshot from the most
    /// recent [`BdaDirtyQueue::sync_tracked`] search.
    bda_idle_snapshot_valid: bool,
    /// `true` when per-entry generations inside `bda_exposed_watches` were
    /// refreshed by a full watch walk (required before falling back to the
    /// per-entry loop when `cur_cpu_gen` advances or a fault occurs).
    bda_watch_entries_fresh: bool,
    /// `true` when the last BDA idle snapshot observed any exposed buffer with
    /// volatile pages, unaligned bounds, or non-empty tracked queue, requiring
    /// a search whenever `guest_cpu_write_gen` advances.
    bda_snapshot_has_volatile: bool,
    /// `context.guest_cpu_write_gen()` at the last full BDA tracked search.
    last_bda_cpu_write_gen: u64,
    /// [`Self::bda_expose_gen`] at the last full BDA tracked search.
    last_bda_expose_gen: u64,
    /// `bda_dirty_queue.dirty_fault_gen()` at the last full BDA tracked search,
    /// enabling O(1) [`Self::can_skip_bda_search_cpu_idle`] without walking
    /// `bda_exposed_watches`.
    last_bda_fault_gen: u64,
    /// `ryujinx_memory::tracking::global_write_fault_gen()` at the last full
    /// BDA tracked search, allowing O(1) skip even when volatile-mixed buffers
    /// in `bda_dirty_queue.tracked` have unarmed one-shot dirty watchers.
    last_bda_tracking_write_gen: u64,
    /// Count of entries in `bda_exposed_watches` with `unaligned == true`.
    /// When `0` and `dirty_fault_gen == last_bda_fault_gen`, same-`cpu_gen`
    /// sequence advances skip in O(1).
    bda_unaligned_exposed_count: u32,
    /// Monotonic counter incremented ONLY when a cached buffer is marked
    /// GPU-modified (`Buffer::signal_modified`) or when a buffer carrying
    /// GPU-modified ranges is merged/inserted (never on inline UBO flushes).
    gpu_mod_gen: Arc<AtomicU64>,
    /// Per-4 MiB-bucket GPU-modification generations indexed by
    /// `(pa >> 22) & 1023` (parallel to `struct_gen_by_4m`), bumped with
    /// `Release` ordering in `Buffer::signal_modified` and modified merges.
    gpu_mod_gen_4m: Arc<[AtomicU64; 1024]>,
    /// Monotonic counter incremented whenever [`Self::expose_buffer_to_bda`]
    /// exposes a buffer that was not previously exposed.
    bda_expose_gen: AtomicU64,
    /// Newly exposed buffers queued from `&self` [`Self::expose_buffer_to_bda`]
    /// as `(weak_buf, exposed_sync, exposed_frame)`.
    bda_newly_exposed: Mutex<Vec<(Weak<Buffer>, u64, u64)>>,
    /// Live BDA-exposed buffers tracked for fault-free CPU-idle skip verification
    /// and Pass-3 stale exposed buffer withdrawal.
    bda_exposed_watches: Vec<BdaExposedWatch>,
    /// `(exposed_sync, exposed_frame)` keyed by buffer pointer identity for O(1)
    /// Pass-3 retirement checks.
    bda_exposure_meta: HashMap<usize, (u64, u64)>,
    /// Monotonic count incremented on every [`Self::synchronize_bda_buffers`]
    /// call so per-channel BDA sync skip checks detect intervening syncs from
    /// any other channel or graphics draw.
    bda_sync_count: u64,
    /// Number of times [`BdaDirtyQueue::sync_tracked`] actually executed.
    bda_tracked_search_count: u64,
    /// Number of sequence advances skipped in O(1)/fast path due to idle CPU.
    bda_idle_skip_count: u64,
    /// Most recent physical buffer changes, ordered by ascending `cursor`.
    physical_deltas: VecDeque<PhysicalDelta>,
    /// Total number of ranges ever pushed to `physical_deltas`.
    physical_delta_cursor: u64,
    /// Oldest `cursor` for which `physical_deltas` still holds a complete
    /// history (cursors strictly older than this have lost evicted deltas).
    physical_deltas_floor: u64,
    /// Most recent `physical_delta_cursor` observed by a caller of
    /// [`Self::physical_delta_cursor`], keeping pre-observation entries exact
    /// while coalescing overlapping/adjacent deltas within unobserved bursts.
    last_observed_delta_cursor: AtomicU64,
}

impl BufferCache {
    /// Create a new buffer cache.
    pub fn new(
        renderer: Arc<dyn BufferRendererOps>,
        physical_memory: Arc<PhysicalMemory>,
        context: Arc<dyn BufferContextOps>,
    ) -> Self {
        Self {
            buffers: NonOverlappingRangeList::new(),
            physical_total_bytes: 0,
            last_phys_evict_frame: u64::MAX,
            last_phys_evict_empty: false,
            last_exposed_evict_frame: None,
            last_stale_bda_trim_frame: None,
            eviction_generation: 0,
            evictions_paused: false,
            multi_range_buffers: MultiRangeList::new(),
            multi_range_entries: Vec::new(),
            multi_range_total_bytes: 0,
            multi_range_use_seq: AtomicU64::new(1),
            virtual_modified_sequence: AtomicI32::new(0),
            renderer,
            physical_memory,
            context,
            dirty_cache: HashMap::new(),
            modified_cache: HashMap::new(),
            prune_caches: false,
            buffers_modified_callback: None,
            generation: 0,
            removal_generation: 0,
            struct_gen: 0,
            struct_gen_by_64m: [0; 64],
            struct_gen_by_4m: vec![0u64; 1024]
                .into_boxed_slice()
                .try_into()
                .expect("1024 u64 buckets"),
            ubo_inline_cache: [const { None }; 8],
            ubo_inline_cache_gen: u64::MAX,
            mru_buffers: std::array::from_fn(|_| None),
            id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            pending_unmaps: Arc::default(),
            excluded_bl_ranges: ExcludedBlRanges::default(),
            bda_dirty_queue: Arc::new(BdaDirtyQueue::default()),
            bda_synced_sequence: None,
            bda_synced_via_idle_skip: false,
            bda_idle_snapshot_valid: false,
            bda_watch_entries_fresh: false,
            bda_snapshot_has_volatile: true,
            last_bda_cpu_write_gen: 0,
            last_bda_expose_gen: 0,
            last_bda_fault_gen: 0,
            last_bda_tracking_write_gen: 0,
            bda_unaligned_exposed_count: 0,
            gpu_mod_gen: Arc::new(AtomicU64::new(0)),
            gpu_mod_gen_4m: Arc::from(
                Box::<[AtomicU64; 1024]>::try_from(
                    (0..1024)
                        .map(|_| AtomicU64::new(0))
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                )
                .expect("1024 AtomicU64 buckets"),
            ),
            bda_expose_gen: AtomicU64::new(0),
            bda_newly_exposed: Mutex::new(Vec::new()),
            bda_exposed_watches: Vec::new(),
            bda_exposure_meta: HashMap::new(),
            bda_sync_count: 0,
            bda_tracked_search_count: 0,
            bda_idle_skip_count: 0,
            physical_deltas: VecDeque::new(),
            physical_delta_cursor: 0,
            physical_deltas_floor: 0,
            last_observed_delta_cursor: AtomicU64::new(0),
        }
    }

    /// Process-unique identity of this cache, telling apart the cursors and
    /// generations of different caches.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Unmapped memory that this cache and the texture cache of the same process still
    /// have to be told about, before they are used for anything else.
    pub(crate) const fn pending_unmaps(&self) -> &Arc<PendingUnmaps> {
        &self.pending_unmaps
    }

    /// The ranges that BDA page tables have no addresses for because of large block-linear
    /// textures, for those to keep up to date.
    pub(crate) const fn excluded_bl_ranges_mut(&mut self) -> &mut ExcludedBlRanges {
        &mut self.excluded_bl_ranges
    }

    /// Tells BDA page tables to sync, through [`bl_range_removed_gen`], if a large
    /// block-linear texture that they left anything out for is gone.
    ///
    /// To be called ahead of looking at that generation. Costs a single compare unless
    /// `tex_gen` changed, see [`TextureCache::large_block_linear_generation`], and only
    /// calls `collect_large_bl` if anything was left out.
    ///
    /// [`bl_range_removed_gen`]: super::bda_page_table::bl_range_removed_gen
    /// [`TextureCache::large_block_linear_generation`]: crate::image::texture_cache::TextureCache::large_block_linear_generation
    #[inline]
    pub(crate) fn check_excluded_bl_ranges(
        &mut self,
        tex_gen: u64,
        collect_large_bl: impl FnOnce() -> Vec<(u64, u64)>,
    ) {
        self.excluded_bl_ranges.check(tex_gen, collect_large_bl);
    }

    /// Generation of in-place backing replacements, which are not part of
    /// [`Self::physical_deltas_since`].
    #[must_use]
    pub fn backing_generation(&self) -> u64 {
        self.context.buffer_generation()
    }

    /// Monotonic counter incremented ONLY when a cached buffer is marked
    /// GPU-modified (`Buffer::signal_modified`) or when a buffer with existing
    /// GPU-modified ranges is inserted/merged (NOT on inline UBO CPU-dirty
    /// flushes).
    #[inline]
    #[must_use]
    pub fn gpu_mod_generation(&self) -> u64 {
        self.gpu_mod_gen.load(Ordering::Acquire)
    }

    /// GPU-modification generation for the 4 MiB physical bucket containing `pa`
    /// (`(pa >> 22) & 1023`), bumped with `Release` ordering when a cached
    /// buffer overlapping that bucket records a GPU write (`Buffer::signal_modified`)
    /// or merges buffers carrying existing GPU-modified ranges.
    #[inline]
    #[must_use]
    pub fn gpu_mod_gen_for_4m_bucket(&self, pa: u64) -> u64 {
        self.gpu_mod_gen_4m[((pa >> 22) & 1023) as usize].load(Ordering::Acquire)
    }

    /// Cursor to pass to [`Self::physical_deltas_since`] later on.
    #[must_use]
    pub fn physical_delta_cursor(&self) -> u64 {
        self.last_observed_delta_cursor
            .store(self.physical_delta_cursor, Ordering::Relaxed);
        self.physical_delta_cursor
    }

    /// Replace the contents of `out` with the sorted, disjoint `(start, end)`
    /// ranges whose physical buffers changed since `cursor` was taken.
    ///
    /// Returns `false` if some of those changes are no longer remembered.
    #[must_use]
    pub fn physical_deltas_since(&self, cursor: u64, out: &mut Vec<(u64, u64)>) -> bool {
        out.clear();
        if cursor == self.physical_delta_cursor {
            return true;
        }
        let span = self
            .physical_delta_cursor
            .wrapping_sub(self.physical_deltas_floor);
        let missed = self.physical_delta_cursor.wrapping_sub(cursor);
        if missed > span {
            return false;
        }
        for entry in self.physical_deltas.iter().rev() {
            let age = self.physical_delta_cursor.wrapping_sub(entry.cursor);
            if age >= missed {
                break;
            }
            out.push((entry.start, entry.end));
        }
        out.sort_unstable();
        out.dedup_by(|next, merged| {
            let joins = next.0 <= merged.1;
            if joins {
                merged.1 = merged.1.max(next.1);
            }
            joins
        });
        true
    }

    fn record_physical_delta(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let next_cursor = self.physical_delta_cursor.wrapping_add(1);
        let observed = self.last_observed_delta_cursor.load(Ordering::Relaxed);
        let mut merged_start = start;
        let mut merged_end = end;

        // Coalesce overlapping or adjacent ranges within the recent tail of
        // unobserved entries so dense buffer creation/merge passes never
        // overflow the delta ring while keeping observed-cursor queries exact.
        let tail_start = self
            .physical_deltas
            .len()
            .saturating_sub(PHYSICAL_DELTA_COALESCE_TAIL);
        let mut i = self.physical_deltas.len();
        while i > tail_start {
            i -= 1;
            let entry = self.physical_deltas[i];
            let after_observed =
                next_cursor.wrapping_sub(entry.cursor) < next_cursor.wrapping_sub(observed);
            if !after_observed {
                break;
            }
            if merged_start <= entry.end && merged_end >= entry.start {
                merged_start = merged_start.min(entry.start);
                merged_end = merged_end.max(entry.end);
                self.physical_deltas.remove(i);
            }
        }

        // Under extreme pressure where the 4096-entry ring is completely full,
        // coalesce overlapping/adjacent entries across the tail even past the
        // last observed cursor before evicting from the front (supersets remain
        // 100% sound for BDA overlay refreshes and avoid full L2 rebuilds).
        if self.physical_deltas.len() == MAX_PHYSICAL_DELTAS {
            let full_tail = self
                .physical_deltas
                .len()
                .saturating_sub(PHYSICAL_DELTA_COALESCE_TAIL);
            let mut j = self.physical_deltas.len();
            while j > full_tail {
                j -= 1;
                let entry = self.physical_deltas[j];
                if merged_start <= entry.end && merged_end >= entry.start {
                    merged_start = merged_start.min(entry.start);
                    merged_end = merged_end.max(entry.end);
                    self.physical_deltas.remove(j);
                }
            }
        }

        if self.physical_deltas.len() == MAX_PHYSICAL_DELTAS {
            if let Some(evicted) = self.physical_deltas.pop_front() {
                self.physical_deltas_floor = evicted.cursor;
            }
        }
        self.physical_delta_cursor = next_cursor;
        self.physical_deltas.push_back(PhysicalDelta {
            cursor: next_cursor,
            start: merged_start,
            end: merged_end,
        });
    }

    #[inline]
    fn record_mru_buffer(&mut self, buf: &Arc<Buffer>) {
        let start = buf.address();
        let end = buf.end_address();
        if let Some(pos) = self.mru_buffers.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|(s, e, _)| *s == start && *e == end)
        }) {
            if pos != 0 {
                self.mru_buffers[..=pos].rotate_right(1);
            }
            return;
        }
        self.mru_buffers.rotate_right(1);
        self.mru_buffers[0] = Some((start, end, Arc::clone(buf)));
    }

    #[inline]
    fn record_ubo_inline_buffer(&mut self, buf: &Arc<Buffer>) {
        let start = buf.address();
        let end = buf.end_address();
        let cache_gen = self.removal_generation;
        if self.ubo_inline_cache_gen != cache_gen {
            for slot in &mut self.ubo_inline_cache {
                *slot = None;
            }
            self.ubo_inline_cache_gen = cache_gen;
            self.ubo_inline_cache[0] = Some((start, end, Arc::clone(buf)));
            return;
        }
        if let Some(pos) = self.ubo_inline_cache.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|(s, e, _)| *s == start && *e == end)
        }) {
            if pos != 0 {
                self.ubo_inline_cache[..=pos].rotate_right(1);
            }
            return;
        }
        self.ubo_inline_cache.rotate_right(1);
        self.ubo_inline_cache[0] = Some((start, end, Arc::clone(buf)));
    }

    #[inline]
    fn clear_mru_buffers(&mut self) {
        for slot in &mut self.mru_buffers {
            *slot = None;
        }
        for slot in &mut self.ubo_inline_cache {
            *slot = None;
        }
        self.ubo_inline_cache_gen = u64::MAX;
    }

    #[inline]
    fn lookup_mru_buffer(&self, address: u64, end: u64) -> Option<&Arc<Buffer>> {
        for (s, e, buf) in self.mru_buffers.iter().flatten() {
            if address >= *s && end <= *e {
                return Some(buf);
            }
        }
        None
    }

    #[inline]
    fn lookup_mru_buffer_mut(&mut self, address: u64, end: u64) -> Option<&Arc<Buffer>> {
        if self.mru_buffers[0]
            .as_ref()
            .is_some_and(|(s, e, _)| address >= *s && end <= *e)
        {
            return self.mru_buffers[0].as_ref().map(|(_, _, b)| b);
        }
        if let Some(rel) = self.mru_buffers[1..].iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|(s, e, _)| address >= *s && end <= *e)
        }) {
            self.mru_buffers[..=rel + 1].rotate_right(1);
            return self.mru_buffers[0].as_ref().map(|(_, _, b)| b);
        }
        None
    }

    /// Current buffer-backing generation (bumped whenever an existing buffer is
    /// merged or replaced).
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
            .wrapping_add(self.context.buffer_generation())
    }

    /// Generation bumped only when an existing buffer is replaced, merged, evicted, or
    /// has its backing changed (disjoint inserts leave it unchanged so `BufferManager`
    /// caches stay warm).
    #[must_use]
    pub fn removal_generation(&self) -> u64 {
        self.removal_generation
            .wrapping_add(self.context.buffer_generation())
    }

    /// Monotonic generation bumped only when the physical buffer address map
    /// (`self.buffers`) changes (buffer created, merged, or evicted), and not
    /// on data writes, syncs, or handle-only updates.
    #[inline]
    #[must_use]
    pub const fn structure_generation(&self) -> u64 {
        self.struct_gen
    }

    /// Structural generation for the 64 MiB physical bucket containing `pa`
    /// (`(pa >> 26) & 63`).
    #[inline]
    #[must_use]
    pub const fn struct_gen_for_64m_bucket(&self, pa: u64) -> u64 {
        self.struct_gen_by_64m[((pa >> 26) & 63) as usize]
    }

    /// Structural generation for the 4 MiB physical bucket containing `pa`
    /// (`(pa >> 22) & 1023`).
    #[inline]
    #[must_use]
    pub fn struct_gen_for_4m_bucket(&self, pa: u64) -> u64 {
        self.struct_gen_by_4m[((pa >> 22) & 1023) as usize]
    }

    /// Bumps `self.struct_gen` and every 64 MiB and 4 MiB bucket overlapped by
    /// `[address, address + size)`.
    #[inline]
    fn bump_struct_gen_for_range(&mut self, address: u64, size: u64) {
        self.struct_gen = self.struct_gen.wrapping_add(1);
        if size == 0 {
            return;
        }
        let end = address.saturating_add(size).saturating_sub(1);
        let b0 = address >> 26;
        let b1 = end >> 26;
        if b0 == b1 {
            let idx = (b0 & 63) as usize;
            self.struct_gen_by_64m[idx] = self.struct_gen_by_64m[idx].wrapping_add(1);
        } else if b1.saturating_sub(b0) >= 63 {
            for g in &mut self.struct_gen_by_64m {
                *g = g.wrapping_add(1);
            }
        } else {
            for b in b0..=b1 {
                let idx = (b & 63) as usize;
                self.struct_gen_by_64m[idx] = self.struct_gen_by_64m[idx].wrapping_add(1);
            }
        }
        let m0 = address >> 22;
        let m1 = end >> 22;
        if m0 == m1 {
            let idx = (m0 & 1023) as usize;
            self.struct_gen_by_4m[idx] = self.struct_gen_by_4m[idx].wrapping_add(1);
        } else if m1.saturating_sub(m0) >= 1023 {
            for g in &mut *self.struct_gen_by_4m {
                *g = g.wrapping_add(1);
            }
        } else {
            for b in m0..=m1 {
                let idx = (b & 1023) as usize;
                self.struct_gen_by_4m[idx] = self.struct_gen_by_4m[idx].wrapping_add(1);
            }
        }
    }

    /// Bumped when idle physical buffers were evicted. Unlike with every other change that
    /// `removal_generation` stands for, there may be no buffer at all for what is still
    /// bound afterwards.
    #[must_use]
    pub const fn eviction_generation(&self) -> u64 {
        self.eviction_generation
    }

    /// Run `f` without evicting any idle physical buffers for the ones that it creates.
    pub(crate) fn without_evictions<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let paused = std::mem::replace(&mut self.evictions_paused, true);
        let result = f(self);
        self.evictions_paused = paused;
        result
    }

    /// Note that buffers which channels may have bound or cached are gone, or have
    /// another handle from now on.
    ///
    /// New buffers that do not replace any do not count. Only the BDA page table has to
    /// know about those, which is what [`Self::record_physical_delta`] is for.
    fn note_removal(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.removal_generation = self.removal_generation.wrapping_add(1);
        if let Some(ref cb) = self.buffers_modified_callback {
            cb();
        }
    }

    /// Set callback for when buffers are modified and rebind is needed, which is whenever
    /// this cache advances [`Self::removal_generation`].
    pub fn set_buffers_modified_callback(&mut self, cb: Box<dyn Fn() + Send + Sync>) {
        self.buffers_modified_callback = Some(cb);
    }

    /// Print a live `BufferCache` breakdown to stderr (`RYUJINX_DIAG_STATS=1`).
    pub fn dump_diag_stats(&self) {
        let all = self.buffers.find_overlaps(0, u64::MAX);
        let mut total_bytes = 0u64;
        let mut largest: Vec<(u64, u64)> = Vec::new();
        for b in &all {
            let sz = b.size();
            total_bytes = total_bytes.saturating_add(sz);
            if sz >= 4 * 1024 * 1024 {
                largest.push((sz, b.address()));
            }
        }
        largest.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let top: Vec<String> = largest
            .iter()
            .take(10)
            .map(|(sz, addr)| format!("{addr:#x}:{}MiB", sz / (1024 * 1024)))
            .collect();
        eprintln!(
            "[diag-buf] phys_bufs={} total={}MiB | multi_range={}({}MiB) | bda_searches={} bda_idle_skips={} | top=[{}]",
            all.len(),
            total_bytes / (1024 * 1024),
            self.multi_range_entries.len(),
            self.multi_range_total_bytes / (1024 * 1024),
            self.bda_tracked_search_count,
            self.bda_idle_skip_count,
            top.join(", "),
        );
    }

    // -----------------------------------------------------------------------
    // Unmap handler
    // -----------------------------------------------------------------------

    /// Handle memory unmap events -- notify overlapping buffers.
    pub fn memory_unmapped_handler(&self, address: u64, size: u64) {
        let overlaps = self.buffers.find_overlaps(address, size);
        for buf_ref in &overlaps {
            buf_ref.unmapped(address, size);
        }
    }

    // -----------------------------------------------------------------------
    // Buffer creation
    // -----------------------------------------------------------------------

    /// Create a buffer for the given physical address range if it doesn't exist.
    pub fn create_buffer(&mut self, address: u64, size: u64, stage: BufferStage) {
        let end_address = address + size;
        let aligned_address = address & !BUFFER_ALIGNMENT_MASK;
        let mut aligned_end = (end_address + BUFFER_ALIGNMENT_MASK) & !BUFFER_ALIGNMENT_MASK;

        if aligned_end == aligned_address {
            aligned_end += BUFFER_ALIGNMENT_SIZE;
        }

        self.create_buffer_aligned(aligned_address, aligned_end - aligned_address, stage);
    }

    /// Create a buffer for the given physical address range if it doesn't exist
    /// and return the covering [`Arc<Buffer>`] in a single lookup/lock.
    pub fn create_and_get_buffer_arc(
        &mut self,
        address: u64,
        size: u64,
        stage: BufferStage,
    ) -> Arc<Buffer> {
        let end_address = address + size;
        let aligned_address = address & !BUFFER_ALIGNMENT_MASK;
        let mut aligned_end = (end_address + BUFFER_ALIGNMENT_MASK) & !BUFFER_ALIGNMENT_MASK;

        if aligned_end == aligned_address {
            aligned_end += BUFFER_ALIGNMENT_SIZE;
        }

        self.create_buffer_aligned_arc(aligned_address, aligned_end - aligned_address, stage)
    }

    /// Create a buffer with custom alignment (for sparse buffers).
    pub fn create_buffer_with_alignment(
        &mut self,
        address: u64,
        size: u64,
        stage: BufferStage,
        alignment: u64,
    ) {
        let alignment_mask = alignment - 1;
        let end_mask = if alignment >= SPARSE_BUFFER_ALIGNMENT_SIZE {
            alignment_mask
        } else {
            BUFFER_ALIGNMENT_MASK
        };
        let end_address = address + size;

        let aligned_address = address & !alignment_mask;
        let mut aligned_end = (end_address + end_mask) & !end_mask;

        if aligned_end == aligned_address {
            aligned_end += end_mask + 1;
        }

        self.create_buffer_aligned_with_sparse(
            aligned_address,
            aligned_end - aligned_address,
            stage,
            alignment,
        );
    }

    // -----------------------------------------------------------------------
    // GPU-VA translation + buffer creation helpers
    // -----------------------------------------------------------------------

    /// Translate a GPU virtual address to a physical address and create a
    /// single buffer covering the range.
    pub fn translate_and_create_buffer(
        &mut self,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
    ) -> MultiRange {
        if gpu_va == 0 {
            return MultiRange::single(PTE_UNMAPPED, size);
        }

        let address = memory_manager.translate(gpu_va);

        if address != PTE_UNMAPPED {
            self.create_buffer(address, size, stage);
        }

        MultiRange::single(address, size)
    }

    /// Translate a GPU virtual address to physical ranges and create buffers
    /// for each sub-range.
    pub fn translate_and_create_multi_buffers(
        &mut self,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
    ) -> MultiRange {
        if gpu_va == 0 || size == 0 {
            return MultiRange::single(PTE_UNMAPPED, size);
        }

        // TODO: use VirtualRangeCache when wired into MemoryManager.
        let mut range = memory_manager.get_physical_regions(gpu_va, size);

        // Trim trailing `PTE_UNMAPPED` sub-ranges (common on Maxwell/Ampere
        // 64 MiB unknown-size SSBO bindings). Keeping a trailing unmapped tail
        // prevents sparse binding whenever the last mapped page ends on a 4 KiB
        // boundary and forces 64 MiB stitched buffer allocations + copies;
        // Vulkan `robustBufferAccess` already returns 0 for OOB reads and drops
        // OOB writes identically to hardware.
        if range.count() > 1 {
            let mut mapped_len = range.count();
            while mapped_len > 0 && range.get_sub_range(mapped_len - 1).address() == PTE_UNMAPPED {
                mapped_len -= 1;
            }
            if mapped_len == 0 {
                return MultiRange::single(PTE_UNMAPPED, size);
            }
            if mapped_len < range.count() {
                range = if mapped_len == 1 {
                    let sub = range.get_sub_range(0);
                    MultiRange::single(sub.address(), sub.size())
                } else {
                    let mut subs = Vec::with_capacity(mapped_len);
                    for i in 0..mapped_len {
                        subs.push(range.get_sub_range(i));
                    }
                    MultiRange::new(subs)
                };
            }
        }

        self.create_buffer_from_range(&range, stage);

        range
    }

    /// Translate a GPU virtual address to physical ranges and create physical
    /// buffers only (without creating a virtual `MultiRangeBuffer`).
    ///
    /// Mirrors C# `BufferCache.TranslateAndCreateMultiBuffersPhysicalOnly`.
    pub fn translate_and_create_multi_buffers_physical_only(
        &mut self,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
    ) -> MultiRange {
        if gpu_va == 0 || size == 0 {
            return MultiRange::single(PTE_UNMAPPED, size);
        }

        let range = memory_manager.get_physical_regions(gpu_va, size);
        let is_multi = range.count() > 1;
        self.without_evictions(|this| {
            for i in 0..range.count() {
                let sub = range.get_sub_range(i);
                if sub.address() != PTE_UNMAPPED {
                    if is_multi {
                        this.create_buffer_with_alignment(
                            sub.address(),
                            sub.size(),
                            stage,
                            SPARSE_BUFFER_ALIGNMENT_SIZE,
                        );
                    } else {
                        this.create_buffer(sub.address(), sub.size(), stage);
                    }
                }
            }
        });
        range
    }

    /// Create physical (and for non-contiguous ranges, virtual/sparse) buffers
    /// for all mapped sub-ranges within a [`MultiRange`].
    ///
    /// Mirrors C# `BufferCache.CreateBuffer(MultiRange, BufferStage)`.
    pub fn create_buffer_from_range(&mut self, range: &MultiRange, stage: BufferStage) {
        if range.count() > 1 {
            self.create_multi_range_buffer(range, stage);
        } else if range.count() == 1 {
            let sub = range.get_sub_range(0);
            if sub.address() != PTE_UNMAPPED {
                self.create_buffer(sub.address(), sub.size(), stage);
            }
        }
    }

    /// Create a sparse or stitched virtual [`MultiRangeBuffer`] spanning a
    /// non-contiguous [`MultiRange`]. Mirrors C# `CreateMultiRangeBuffer`.
    fn create_multi_range_buffer(&mut self, range: &MultiRange, stage: BufferStage) {
        let alignment_mask = SPARSE_BUFFER_ALIGNMENT_SIZE - 1;
        let can_use_sparse = self.context.supports_sparse_buffer()
            && (0..range.count()).all(|i| {
                let sub = range.get_sub_range(i);
                if sub.address() == PTE_UNMAPPED {
                    i + 1 == range.count() || (sub.size() & alignment_mask) == 0
                } else {
                    let start_ok = i == 0 || (sub.address() & alignment_mask) == 0;
                    let end_ok = i + 1 == range.count()
                        || ((sub.address().wrapping_add(sub.size())) & alignment_mask) == 0;
                    start_ok && end_ok
                }
            });

        // Ensure physical backing buffers exist for every mapped sub-range.
        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            if sub.address() != PTE_UNMAPPED {
                if can_use_sparse {
                    let aligned_addr = sub.address() & !alignment_mask;
                    let aligned_end =
                        (sub.address() + sub.size() + alignment_mask) & !alignment_mask;
                    self.create_buffer_with_alignment(
                        aligned_addr,
                        aligned_end - aligned_addr,
                        stage,
                        SPARSE_BUFFER_ALIGNMENT_SIZE,
                    );
                } else {
                    self.create_buffer(sub.address(), sub.size(), stage);
                }
            }
        }

        let overlaps = self.multi_range_buffers.find_overlaps_multi(range);
        for overlap in &overlaps {
            if overlap.range().contains(range) {
                return;
            }
        }

        let mut removed_any = false;
        for overlap in &overlaps {
            if range.contains(overlap.range()) {
                self.remove_multi_range_buffer(&overlap.0);
                removed_any = true;
            }
        }
        if removed_any {
            self.note_removal();
        }

        let seq = self.multi_range_use_seq.fetch_add(1, Ordering::Relaxed);

        static MRB_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !can_use_sparse
            && range.total_size() >= 16 * 1024 * 1024
            && *MRB_TRACE.get_or_init(|| std::env::var_os("RYUJINX_MRB_TRACE").is_some())
        {
            static FALLBACK_LOG: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let n = FALLBACK_LOG.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 10 || n % 25 == 0 {
                let bad = (0..range.count()).find_map(|i| {
                    let s = range.get_sub_range(i);
                    let ok = if s.address() == PTE_UNMAPPED {
                        i + 1 == range.count() || (s.size() & alignment_mask) == 0
                    } else {
                        (i == 0 || (s.address() & alignment_mask) == 0)
                            && (i + 1 == range.count()
                                || ((s.address().wrapping_add(s.size())) & alignment_mask) == 0)
                    };
                    (!ok).then_some((i, s.address(), s.size()))
                });
                let sub1 = (range.count() > 1).then(|| {
                    let s = range.get_sub_range(1);
                    (s.address() == PTE_UNMAPPED, s.address(), s.size())
                });
                eprintln!(
                    "[mrb-fallback] #{n} stage={stage:?} supports_sparse={} total={}MiB count={} bad={bad:?} sub1={sub1:?}",
                    self.context.supports_sparse_buffer(),
                    range.total_size() / (1024 * 1024),
                    range.count()
                );
            }
        }

        let multi_range_buffer = if can_use_sparse {
            let mut aligned_sub_ranges = Vec::with_capacity(range.count());
            let mut storages = Vec::with_capacity(range.count());

            for i in 0..range.count() {
                let sub = range.get_sub_range(i);
                if sub.address() == PTE_UNMAPPED {
                    let aligned_size = (sub.size() + alignment_mask) & !alignment_mask;
                    aligned_sub_ranges.push(MemoryRange::unmapped(aligned_size));
                    storages.push(BufferRange::new(BufferHandle::NULL, 0, aligned_size as i32));
                } else {
                    let aligned_addr = sub.address() & !alignment_mask;
                    let aligned_end =
                        (sub.address() + sub.size() + alignment_mask) & !alignment_mask;
                    let aligned_size = aligned_end - aligned_addr;

                    let buffer = self
                        .buffers
                        .find_overlap(aligned_addr, aligned_size)
                        .expect("physical buffer created above");
                    let buffer_range = buffer.get_range(aligned_addr, aligned_size, false);
                    aligned_sub_ranges.push(MemoryRange::new(aligned_addr, aligned_size));
                    storages.push(buffer_range);
                }
            }

            let vbuf = MultiRangeBuffer::new_sparse(
                self.renderer.clone(),
                MultiRange::new(aligned_sub_ranges),
                &storages,
            );
            vbuf.touch(seq);
            vbuf
        } else {
            let new_bytes = range.total_size();
            self.evict_multi_range_buffers_for(new_bytes);
            // Non-sparse stitched virtual buffer: preserve exact interior sub-range
            // boundaries so `MultiRange::contains`/`find_offset` work for both 4 KB
            // and 64 KB non-contiguous GPU mappings.
            let vbuf = MultiRangeBuffer::new(self.renderer.clone(), range.clone());
            vbuf.touch(seq);
            self.update_virtual_buffer_dependencies(&vbuf);
            self.multi_range_total_bytes = self.multi_range_total_bytes.saturating_add(new_bytes);
            self.multi_range_entries.push(Arc::clone(&vbuf));
            vbuf
        };

        self.multi_range_buffers
            .add(MultiRangeBufferRef(multi_range_buffer));
    }

    /// Removes and disposes a cached [`MultiRangeBuffer`], flushing any modified
    /// regions back to its physical buffers first.
    fn remove_multi_range_buffer(&mut self, vbuf: &Arc<MultiRangeBuffer>) {
        vbuf.flush_to_physical_dependencies();
        self.multi_range_buffers
            .remove(&MultiRangeBufferRef(Arc::clone(vbuf)));
        let prev_len = self.multi_range_entries.len();
        self.multi_range_entries.retain(|e| !Arc::ptr_eq(e, vbuf));
        if self.multi_range_entries.len() != prev_len {
            self.multi_range_total_bytes = self
                .multi_range_total_bytes
                .saturating_sub(vbuf.range().total_size());
        }
        vbuf.dispose();
    }

    /// Evicts least-recently-used stitched [`MultiRangeBuffer`]s so adding
    /// `incoming_bytes` stays within the active VRAM-tier budget.
    fn evict_multi_range_buffers_for(&mut self, incoming_bytes: u64) {
        let budget = if self.context.is_low_vram_host() {
            MAX_MULTI_RANGE_BUFFER_BYTES_LOW_VRAM
        } else {
            MAX_MULTI_RANGE_BUFFER_BYTES
        };
        let mut evicted_any = false;
        while !self.multi_range_entries.is_empty()
            && self.multi_range_total_bytes.saturating_add(incoming_bytes) > budget
        {
            let Some((oldest_idx, _)) = self
                .multi_range_entries
                .iter()
                .enumerate()
                .min_by_key(|(_, b)| b.last_use_seq())
            else {
                break;
            };
            let oldest = Arc::clone(&self.multi_range_entries[oldest_idx]);
            self.remove_multi_range_buffer(&oldest);
            evicted_any = true;
        }
        if evicted_any {
            self.note_removal();
        }
    }

    /// Evicts large (`>= 1 MiB`), genuinely idle, clean physical buffers when
    /// total cached physical buffer memory exceeds the host VRAM-tier budget
    /// (preventing multi-GiB one-shot staging/texture-pool host buffers from
    /// pinning system RAM indefinitely).
    ///
    /// Smaller ones (`>= 256 KiB`) that were idle for a shorter time follow on hosts with
    /// little VRAM when that is exceeded by far, as do those that shaders can still reach
    /// through their device address.
    fn evict_idle_physical_buffers(&mut self) {
        if self.evictions_paused {
            return;
        }
        let low_vram = self.context.is_low_vram_host();
        let budget = if low_vram {
            MAX_PHYSICAL_BUFFER_BYTES_LOW_VRAM
        } else {
            MAX_PHYSICAL_BUFFER_BYTES
        };
        if self.physical_total_bytes <= budget {
            return;
        }
        let cur_frame = self.context.frame_number();
        let severe = self.physical_total_bytes > (budget * 3) / 2;
        let cooldown = if severe && !self.last_phys_evict_empty {
            15
        } else {
            30
        };
        if self.last_phys_evict_frame != u64::MAX
            && cur_frame.saturating_sub(self.last_phys_evict_frame) < cooldown
        {
            return;
        }
        self.last_phys_evict_frame = cur_frame;
        let (min_idle_frames, min_buf_bytes) = if low_vram && severe {
            (
                MIN_PHYSICAL_BUFFER_IDLE_FRAMES_SEVERE,
                MIN_EVICTABLE_PHYSICAL_BUFFER_BYTES_SEVERE,
            )
        } else {
            (
                MIN_PHYSICAL_BUFFER_IDLE_FRAMES,
                MIN_EVICTABLE_PHYSICAL_BUFFER_BYTES,
            )
        };
        let mut evicted = self.evict_idle_physical_buffers_with_limits(
            budget,
            min_idle_frames,
            min_buf_bytes,
            low_vram && severe,
        );
        // Even on high-VRAM hosts (or non-severe pressure), allow Pass 3 to
        // trim stale exposed buffers that have been idle >= 300 frames once
        // the cache is still above target bytes.
        let target_bytes = (budget * 3) / 4;
        if !(low_vram && severe) && self.physical_total_bytes > target_bytes {
            let stale_evicted = self.evict_unmodified_exposed_buffers(
                target_bytes,
                MIN_STALE_EXPOSED_IDLE_FRAMES,
                min_buf_bytes,
            );
            if stale_evicted > 0 {
                self.finish_physical_eviction();
                evicted += stale_evicted;
            }
        }
        self.last_phys_evict_empty = evicted == 0;
    }

    /// Completes cache invalidation, generation bumps, and BDA queue compaction
    /// after one or more physical buffers were removed by [`Self::evict_physical_buffer`].
    fn finish_physical_eviction(&mut self) {
        self.clear_mru_buffers();
        self.dirty_cache.clear();
        self.modified_cache.clear();
        self.prune_caches = false;
        self.eviction_generation = self.eviction_generation.wrapping_add(1);
        self.note_removal();
        self.bda_dirty_queue.compact_tracked();
        self.compact_bda_exposed_watches();
    }

    /// Evicts idle buffers until the cache is well below `budget_bytes`: first those that
    /// are known to hold nothing but guest memory, then those that turn out to although
    /// shaders could have written to them through their device address. With
    /// `includes_exposed`, also those that they still can write to, if that is not enough.
    fn evict_idle_physical_buffers_with_limits(
        &mut self,
        budget_bytes: u64,
        min_idle_frames: u64,
        min_buf_bytes: u64,
        includes_exposed: bool,
    ) -> usize {
        if self.physical_total_bytes <= budget_bytes {
            return 0;
        }
        let target_bytes = (budget_bytes * 3) / 4;
        let mut evicted = 0usize;
        for (_, sz, buf) in
            self.idle_physical_buffers(min_idle_frames, min_buf_bytes, Buffer::is_safe_to_evict)
        {
            if self.physical_total_bytes <= target_bytes {
                break;
            }
            self.evict_physical_buffer(&buf, sz);
            evicted += 1;
        }
        if self.physical_total_bytes > target_bytes {
            evicted +=
                self.evict_unmodified_bda_buffers(target_bytes, min_idle_frames, min_buf_bytes);
        }
        if includes_exposed && self.physical_total_bytes > target_bytes {
            evicted +=
                self.evict_unmodified_exposed_buffers(target_bytes, min_idle_frames, min_buf_bytes);
        }
        if evicted > 0 {
            self.finish_physical_eviction();
        }
        evicted
    }

    /// The buffers of at least `min_buf_bytes` that were idle for `min_idle_frames` and
    /// that `is_evictable` accepts, along with the frame they were last used in and their
    /// size.
    ///
    /// Oldest first; tie-break largest first to reclaim the most RAM with minimal churn.
    fn idle_physical_buffers(
        &self,
        min_idle_frames: u64,
        min_buf_bytes: u64,
        is_evictable: impl Fn(&Buffer) -> bool,
    ) -> Vec<(u64, u64, Arc<Buffer>)> {
        let cur_frame = self.context.frame_number();
        let mut idle: Vec<(u64, u64, Arc<Buffer>)> = Vec::new();
        self.buffers.for_each(|br| {
            let b = br.inner();
            let sz = b.size();
            if sz >= min_buf_bytes
                && cur_frame.saturating_sub(b.last_used_frame()) >= min_idle_frames
                && is_evictable(b)
            {
                idle.push((b.last_used_frame(), sz, Arc::clone(b)));
            }
        });
        idle.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        idle
    }

    /// Second pass of [`Self::evict_idle_physical_buffers_with_limits`], for buffers that
    /// shaders could have written to through their device address, but cannot anymore.
    ///
    /// Only guest memory can tell whether they did. Those that differ from it are kept:
    /// writing them back would race with the guest CPU, which does not expect that.
    fn evict_unmodified_bda_buffers(
        &mut self,
        target_bytes: u64,
        min_idle_frames: u64,
        min_buf_bytes: u64,
    ) -> usize {
        let completed_sync = self.renderer.get_current_sync();
        // Either nothing completed yet, or the renderer cannot tell.
        if completed_sync == 0 {
            return 0;
        }
        let candidates = self.idle_physical_buffers(min_idle_frames, min_buf_bytes, |b| {
            b.is_safe_to_evict_ignoring_bda()
                && !b.is_bda_exposed()
                && !b.has_pending_cpu_sync()
                && !b.is_known_to_differ_from_guest()
                && completed_sync.wrapping_sub(b.withdrawn_sync()) as i64 >= 0
        });
        let mut compare_bytes_left = if self.renderer.all_buffers_are_host_visible() {
            MAX_EVICTION_COMPARE_BYTES_HOST_VISIBLE
        } else {
            MAX_EVICTION_COMPARE_BYTES
        };
        let mut evicted = 0usize;
        for (_, sz, buf) in candidates {
            if self.physical_total_bytes <= target_bytes {
                break;
            }
            // There may be smaller ones that still fit.
            if sz > compare_bytes_left {
                continue;
            }
            compare_bytes_left -= sz;
            if buf.host_equals_guest_memory() {
                self.evict_physical_buffer(&buf, sz);
                evicted += 1;
            }
        }
        evicted
    }

    /// Third pass of [`Self::evict_idle_physical_buffers_with_limits`], for buffers that
    /// shaders can still write to through their device address.
    ///
    /// Games that keep all of their memory mapped and have shaders which write to it never
    /// withdraw any, however long ago a buffer was last used. The BDA page table has shaders
    /// use guest memory from the next draw on instead, or creates the buffer again.
    ///
    /// The GPU must not write to them while they are compared. When in-flight BDA
    /// writes have not retired yet (`bda_writes_in_flight`), recently-used buffers
    /// are deferred rather than stalling GPU-FE; buffers that have been completely
    /// idle for at least [`MIN_STALE_EXPOSED_IDLE_FRAMES`] frames (both since last
    /// use and since last BDA exposure, with a retired sync after exposure) remain
    /// eligible so continuous `writes_raw` titles do not leak stale exposed buffers.
    fn evict_unmodified_exposed_buffers(
        &mut self,
        target_bytes: u64,
        min_idle_frames: u64,
        min_buf_bytes: u64,
    ) -> usize {
        self.drain_newly_exposed_bda();
        let cur_frame = self.context.frame_number();
        let is_too_early = self.last_exposed_evict_frame.is_some_and(|frame| {
            cur_frame.saturating_sub(frame) < MIN_EXPOSED_EVICTION_INTERVAL_FRAMES
        });
        let completed_sync = self.renderer.get_current_sync();
        if is_too_early || completed_sync == 0 {
            return 0;
        }
        // Either all BDA writes have retired (`!bda_writes_in_flight`), or we
        // are in continuous `writes_raw` frames and restrict eviction strictly
        // to stale buffers idle >= MIN_STALE_EXPOSED_IDLE_FRAMES with a retired
        // exposure sync.
        #[allow(clippy::cast_possible_wrap)]
        let bda_writes_in_flight =
            (completed_sync.wrapping_sub(self.context.last_bda_write_sync()) as i64) < 0;
        let effective_min_idle = if bda_writes_in_flight {
            min_idle_frames.max(MIN_STALE_EXPOSED_IDLE_FRAMES)
        } else {
            min_idle_frames
        };
        let candidates = self.idle_physical_buffers(effective_min_idle, min_buf_bytes, |b| {
            b.is_safe_to_evict_ignoring_bda()
                && b.is_bda_exposed()
                && !b.has_pending_cpu_sync()
                && !b.is_known_to_differ_from_guest()
                && if bda_writes_in_flight {
                    self.is_bda_exposure_retired(b, cur_frame, completed_sync)
                } else {
                    b.are_bda_writes_completed()
                }
        });
        if candidates.is_empty() {
            return 0;
        }
        self.last_exposed_evict_frame = Some(cur_frame);
        let mut compare_bytes_left = if self.renderer.all_buffers_are_host_visible() {
            MAX_EXPOSED_EVICTION_COMPARE_BYTES_HOST_VISIBLE
        } else {
            MAX_EXPOSED_EVICTION_COMPARE_BYTES
        };
        let mut evicted = 0usize;
        for (_, sz, buf) in candidates {
            if self.physical_total_bytes <= target_bytes {
                break;
            }
            // There may be smaller ones that still fit.
            if sz > compare_bytes_left {
                continue;
            }
            let sync_ok = if bda_writes_in_flight {
                self.is_bda_exposure_retired(&buf, cur_frame, completed_sync)
            } else {
                buf.are_bda_writes_completed()
            };
            if !sync_ok {
                continue;
            }
            compare_bytes_left -= sz;
            let eq = if buf.are_bda_writes_completed() {
                buf.host_equals_guest_memory()
            } else {
                buf.host_equals_guest_memory_blocking()
            };
            if eq {
                self.evict_physical_buffer(&buf, sz);
                evicted += 1;
            }
        }
        evicted
    }

    /// Whether `buf` may reside in unmapped VRAM where
    /// [`Buffer::host_equals_guest_memory`] triggers a synchronous GPU
    /// copy + fence stall (`get_buffer_data_synced`).
    #[inline]
    fn is_unmapped_vram_candidate(&self, buf: &Buffer, size: u64) -> bool {
        if self.renderer.all_buffers_are_host_visible() {
            return false;
        }
        match self.context.system_memory_type() {
            ryujinx_graphics_gal::SystemMemoryType::UnifiedMemory => false,
            ryujinx_graphics_gal::SystemMemoryType::BackendManaged => {
                // Backend-managed discrete GPUs place buffers >= 64 KiB in
                // device-local VRAM (and BDA-exposed buffers never migrate to
                // host memory while exposed).
                size >= 64 * 1024
            }
            ryujinx_graphics_gal::SystemMemoryType::DedicatedMemory
            | ryujinx_graphics_gal::SystemMemoryType::DedicatedMemorySlowStorage => {
                buf.is_device_local()
            }
        }
    }

    /// Periodically trims stale BDA-exposed buffers that have been idle for at
    /// least [`MIN_STALE_EXPOSED_IDLE_FRAMES`] frames (with a retired sync after
    /// exposure) even when total VRAM is below budget and even during continuous
    /// `writes_raw` frames.
    ///
    /// MUST be called BEFORE `BdaPageTable::sync` reads `eviction_generation` /
    /// `physical_delta_cursor` (when zero-copy host slabs are active) so the
    /// page table immediately replaces every withdrawn buffer's L2 overlay with
    /// its zero-copy host slab BDA before the upcoming draw/dispatch executes.
    pub(crate) fn trim_stale_exposed_bda_buffers(&mut self) -> usize {
        self.trim_stale_exposed_bda_buffers_with_sync_budget(MAX_STALE_VRAM_SYNC_BUDGET_NS)
    }

    fn trim_stale_exposed_bda_buffers_with_sync_budget(&mut self, max_vram_sync_ns: u64) -> usize {
        if self.evictions_paused {
            return 0;
        }
        let cur_frame = self.context.frame_number();
        if cur_frame < MIN_STALE_EXPOSED_IDLE_FRAMES {
            return 0;
        }
        if self.last_stale_bda_trim_frame.is_some_and(|frame| {
            cur_frame.saturating_sub(frame) < MIN_EXPOSED_EVICTION_INTERVAL_FRAMES
        }) {
            return 0;
        }
        let completed_sync = self.renderer.get_current_sync();
        if completed_sync == 0 {
            return 0;
        }
        self.drain_newly_exposed_bda();
        if self.bda_exposed_watches.is_empty() {
            self.last_stale_bda_trim_frame = Some(cur_frame);
            return 0;
        }
        self.last_stale_bda_trim_frame = Some(cur_frame);

        #[allow(clippy::cast_possible_wrap)]
        let bda_writes_in_flight =
            (completed_sync.wrapping_sub(self.context.last_bda_write_sync()) as i64) < 0;

        let mut candidates: Vec<(u64, u64, Arc<Buffer>)> = Vec::new();
        let mut idx = 0usize;
        while idx < self.bda_exposed_watches.len() {
            let entry = &self.bda_exposed_watches[idx];
            let Some(buf) = entry.buf.upgrade() else {
                self.remove_bda_exposed_watch(idx);
                continue;
            };
            if !buf.is_bda_exposed() {
                self.remove_bda_exposed_watch(idx);
                continue;
            }
            let last_used = buf.last_used_frame();
            let idle_used = cur_frame.saturating_sub(last_used);
            let idle_exposed = cur_frame.saturating_sub(entry.exposed_frame);
            #[allow(clippy::cast_possible_wrap)]
            let exposure_retired = (completed_sync.wrapping_sub(entry.exposed_sync) as i64) >= 0;
            let sync_ok = if bda_writes_in_flight {
                exposure_retired
            } else {
                buf.are_bda_writes_completed() && exposure_retired
            };
            if idle_used >= MIN_STALE_EXPOSED_IDLE_FRAMES
                && idle_exposed >= MIN_STALE_EXPOSED_IDLE_FRAMES
                && sync_ok
                && buf.is_safe_to_evict_ignoring_bda()
                && !buf.has_pending_cpu_sync()
                && !buf.is_known_to_differ_from_guest()
            {
                candidates.push((last_used, buf.size(), buf));
            }
            idx += 1;
        }
        if candidates.is_empty() {
            return 0;
        }
        // Oldest first; tie-break smallest first to remove the maximum number
        // of stale entries from `BdaDirtyQueue::tracked` per compare budget.
        candidates.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut vram_compare_bytes_left = MAX_EXPOSED_EVICTION_COMPARE_BYTES;
        let mut host_compare_bytes_left = MAX_EXPOSED_EVICTION_COMPARE_BYTES_HOST_VISIBLE;
        let mut vram_sync_reads = 0usize;
        let mut vram_sync_ns = 0u64;
        let mut evicted = 0usize;
        for (_, sz, buf) in candidates {
            let is_unmapped_vram = self.is_unmapped_vram_candidate(&buf, sz);
            if is_unmapped_vram {
                if vram_sync_reads >= MAX_STALE_VRAM_SYNC_READS_PER_TRIM
                    || vram_sync_ns >= max_vram_sync_ns
                {
                    continue;
                }
                if self.physical_total_bytes <= MAX_PHYSICAL_BUFFER_BYTES / 2
                    && sz > MAX_STALE_VRAM_LOW_PRESSURE_CANDIDATE_BYTES
                {
                    continue;
                }
                if sz > vram_compare_bytes_left {
                    continue;
                }
                vram_compare_bytes_left -= sz;
                let t0 = std::time::Instant::now();
                let eq = if buf.are_bda_writes_completed() {
                    buf.host_equals_guest_memory()
                } else {
                    buf.host_equals_guest_memory_blocking()
                };
                vram_sync_reads += 1;
                vram_sync_ns = vram_sync_ns
                    .saturating_add(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
                if eq {
                    self.evict_physical_buffer(&buf, sz);
                    evicted += 1;
                }
            } else {
                if sz > host_compare_bytes_left {
                    continue;
                }
                host_compare_bytes_left -= sz;
                let eq = if buf.are_bda_writes_completed() {
                    buf.host_equals_guest_memory()
                } else {
                    buf.host_equals_guest_memory_blocking()
                };
                if eq {
                    self.evict_physical_buffer(&buf, sz);
                    evicted += 1;
                }
            }
        }
        if evicted > 0 {
            self.finish_physical_eviction();
        }
        evicted
    }

    /// Returns `true` when `buf` has been idle for at least
    /// [`MIN_STALE_EXPOSED_IDLE_FRAMES`] frames since both its last use and
    /// its last BDA exposure, and `completed_sync` has retired past the sync
    /// number at which it was exposed.
    #[inline]
    fn is_bda_exposure_retired(&self, buf: &Buffer, cur_frame: u64, completed_sync: u64) -> bool {
        if cur_frame.saturating_sub(buf.last_used_frame()) < MIN_STALE_EXPOSED_IDLE_FRAMES {
            return false;
        }
        let key = std::ptr::from_ref(buf) as usize;
        let Some(&(exposed_sync, exposed_frame)) = self.bda_exposure_meta.get(&key) else {
            return false;
        };
        #[allow(clippy::cast_possible_wrap)]
        let sync_retired = (completed_sync.wrapping_sub(exposed_sync) as i64) >= 0;
        cur_frame.saturating_sub(exposed_frame) >= MIN_STALE_EXPOSED_IDLE_FRAMES && sync_retired
    }

    /// Removes `buf`, which is `size` bytes large. The caller has to drop everything that
    /// may refer to it.
    fn evict_physical_buffer(&mut self, buf: &Buffer, size: u64) {
        let addr = buf.address();
        let key = std::ptr::from_ref(buf) as usize;
        self.bda_exposure_meta.remove(&key);
        self.buffers.remove_range(addr, size);
        self.bump_struct_gen_for_range(addr, size);
        self.physical_total_bytes = self.physical_total_bytes.saturating_sub(size);
        self.record_physical_delta(addr, buf.end_address());
        buf.withdraw_from_bda();
        buf.decrement_reference_count();
    }

    /// Evict every physical buffer that can be, no matter how recently it was used.
    #[cfg(test)]
    pub(crate) fn evict_all_physical_buffers(&mut self) -> usize {
        self.evict_idle_physical_buffers_with_limits(0, 0, 0, false)
    }

    /// Wire two-way dependencies between a virtual [`MultiRangeBuffer`] and all
    /// physical buffers backing its mapped sub-ranges, then stitch initial data.
    ///
    /// Mirrors C# `BufferCache.UpdateVirtualBufferDependencies`.
    fn update_virtual_buffer_dependencies(&self, virtual_buffer: &Arc<MultiRangeBuffer>) {
        virtual_buffer.clear_physical_dependencies();

        let mut dst_offset = 0u64;
        let mut physical_buffers: Vec<Arc<Buffer>> = Vec::new();
        let mut seen: HashSet<usize> = HashSet::new();

        for i in 0..virtual_buffer.range().count() {
            let sub = virtual_buffer.range().get_sub_range(i);
            if sub.address() != PTE_UNMAPPED {
                if let Some(buf_ref) = self.buffers.find_overlap(sub.address(), sub.size()) {
                    let buf = buf_ref.into_inner();
                    buf.synchronize_memory(sub.address(), sub.size());
                    virtual_buffer.add_physical_dependency(
                        Arc::clone(&buf),
                        sub.address(),
                        dst_offset,
                        sub.size(),
                    );
                    let key = Arc::as_ptr(&buf) as usize;
                    if seen.insert(key) {
                        physical_buffers.push(buf);
                    }
                }
            }
            dst_offset += sub.size();
        }

        for buf in &physical_buffers {
            buf.copy_to_dependant_virtual_buffer(virtual_buffer.as_ref());
        }
    }

    /// Attempts to re-wire a non-sparse stitched [`MultiRangeBuffer`] in-place
    /// after physical backing buffers in `[address, address + size)` were
    /// merged or replaced, preserving its existing host `VkBuffer` handle and
    /// copying ONLY the replaced sub-range(s) instead of destroying,
    /// reallocating, and re-copying the entire virtual buffer.
    ///
    /// Returns `false` if `virtual_buffer` is sparse or any mapped sub-range
    /// lacks a covering physical buffer (caller falls back to full recreate).
    fn try_rewire_stitched_multi_range_buffer(
        &self,
        virtual_buffer: &Arc<MultiRangeBuffer>,
        address: u64,
        size: u64,
    ) -> bool {
        if virtual_buffer.is_sparse() || size == 0 {
            return false;
        }
        let req_end = address.saturating_add(size);
        let range = virtual_buffer.range();
        let sub_count = range.count();
        let mut new_deps: Vec<(Arc<Buffer>, u64, u64, u64, bool)> = Vec::with_capacity(sub_count);
        let mut dst_offset = 0u64;

        for i in 0..sub_count {
            let sub = range.get_sub_range(i);
            let sub_addr = sub.address();
            let sub_size = sub.size();
            if sub_addr != PTE_UNMAPPED && sub_size > 0 {
                let Some(buf_ref) = self.buffers.find_overlap(sub_addr, sub_size) else {
                    return false;
                };
                if !buf_ref.fully_contains(sub_addr, sub_size) {
                    return false;
                }
                let sub_end = sub_addr.saturating_add(sub_size);
                let overlaps = sub_addr < req_end && address < sub_end;
                new_deps.push((
                    buf_ref.into_inner(),
                    sub_addr,
                    dst_offset,
                    sub_size,
                    overlaps,
                ));
            }
            dst_offset = dst_offset.saturating_add(sub_size);
        }

        // Re-wire physical dependencies in-place on the existing stitched
        // handle (`add_physical_dependency` preserves pending-virtual-write
        // flags for any modified ranges still live in `virtual_buffer`).
        virtual_buffer.clear_physical_dependencies();
        for (buf, sub_addr, virt_off, sub_size, _) in &new_deps {
            virtual_buffer.add_physical_dependency(
                Arc::clone(buf),
                *sub_addr,
                *virt_off,
                *sub_size,
            );
        }

        // Sync and copy ONLY sub-ranges overlapping `[address, address + size)`.
        for (buf, sub_addr, virt_off, sub_size, overlaps) in &new_deps {
            if !*overlaps {
                continue;
            }
            if virtual_buffer.has_modified_region(*sub_addr, *sub_size) {
                buf.copy_from_dependant_virtual_buffers();
            }
            buf.synchronize_memory(*sub_addr, *sub_size);
            buf.copy_subrange_to_dependant_virtual_buffer(
                virtual_buffer.as_ref(),
                *sub_addr,
                *virt_off,
                *sub_size,
            );
        }

        true
    }

    /// Re-wire or recreate any [`MultiRangeBuffer`] overlapping
    /// `[address, address + size)` after physical backing buffers were merged
    /// or reallocated.
    ///
    /// Non-sparse stitched [`MultiRangeBuffer`]s are re-wired in-place on
    /// their existing host buffer handle (copying only the replaced overlap)
    /// to avoid multi-hundred-MiB reallocation and copy storms; sparse or
    /// structurally unmatched buffers fall back to full recreation.
    ///
    /// Mirrors C# `BufferCache.RecreateMultiRangeBuffers`.
    fn recreate_multi_range_buffers(&mut self, address: u64, size: u64) {
        let overlaps = self.multi_range_buffers.find_overlaps_range(address, size);
        if overlaps.is_empty() {
            return;
        }
        let mut fallback_ranges: Vec<MultiRange> = Vec::new();
        for overlap in &overlaps {
            if !self.try_rewire_stitched_multi_range_buffer(&overlap.0, address, size) {
                fallback_ranges.push(overlap.range().clone());
                self.remove_multi_range_buffer(&overlap.0);
            }
        }
        for range in fallback_ranges {
            self.create_multi_range_buffer(&range, BufferStage::None);
        }
    }

    // -----------------------------------------------------------------------
    // MultiRange convenience accessors
    // -----------------------------------------------------------------------

    /// Get a buffer sub-range from a [`MultiRange`], supporting both contiguous
    /// single-range physical buffers and non-contiguous [`MultiRangeBuffer`]s.
    pub fn get_buffer_range_from_multi(
        &self,
        range: &MultiRange,
        stage: BufferStage,
        write: bool,
    ) -> BufferRange {
        if range.count() == 0 {
            return BufferRange::EMPTY;
        }
        if range.count() > 1 {
            return self
                .get_multi_range_buffer(range, stage, write)
                .map_or(BufferRange::EMPTY, |vbuf| vbuf.get_range(range, write));
        }
        let sub = range.get_sub_range(0);
        if sub.address() == PTE_UNMAPPED {
            return BufferRange::EMPTY;
        }
        self.get_buffer_range(sub.address(), sub.size(), stage, write)
    }

    /// [`Self::get_buffer_range_from_multi`] for a texel buffer. The host view of it
    /// outlives the draw, so the buffer is not going to be evicted from then on.
    pub fn get_buffer_range_for_tbo(
        &self,
        range: &MultiRange,
        stage: BufferStage,
        write: bool,
    ) -> BufferRange {
        // With more than one range, the view is one of the stitched buffer. Those that it
        // consists of are not evicted for as long as it exists.
        if range.count() == 1 {
            let sub = range.get_sub_range(0);
            if sub.address() != PTE_UNMAPPED {
                let _ = self
                    .buffers
                    .with_overlap(sub.address(), sub.size().max(1), |br| {
                        br.mark_bound_kind(BOUND_KIND_TBO);
                    });
            }
        }
        self.get_buffer_range_from_multi(range, stage, write)
    }

    /// Get a buffer sub-range (aligned) from a [`MultiRange`].
    pub fn get_buffer_range_aligned_from_multi(
        &self,
        range: &MultiRange,
        stage: BufferStage,
        write: bool,
    ) -> BufferRange {
        if range.count() == 0 {
            return BufferRange::EMPTY;
        }
        if range.count() > 1 {
            return self
                .get_multi_range_buffer(range, stage, write)
                .map_or(BufferRange::EMPTY, |vbuf| vbuf.get_range(range, write));
        }
        let sub = range.get_sub_range(0);
        if sub.address() == PTE_UNMAPPED {
            return BufferRange::EMPTY;
        }
        self.get_buffer_range_aligned(sub.address(), sub.size(), stage, write)
    }

    /// Monotonic counter incremented whenever a non-sparse [`MultiRangeBuffer`]
    /// records a GPU write.
    #[inline]
    #[must_use]
    pub fn virtual_modified_sequence(&self) -> i32 {
        self.virtual_modified_sequence.load(Ordering::Acquire)
    }

    /// Keep a cached [`MultiRangeBuffer`] fresh for LRU eviction with zero
    /// atomic writes in the steady state.
    #[inline]
    pub fn touch_multi_range_buffer(&self, vbuf: &MultiRangeBuffer) {
        let seq = self.multi_range_use_seq.load(Ordering::Relaxed);
        if vbuf.last_use_seq() != seq {
            vbuf.touch(seq);
        }
    }

    /// Synchronize every mapped physical sub-range of `range` that is not
    /// already clean for `cur_seq`, avoiding redundant `synchronize_memory`
    /// calls. Optionally marks `bound_kind` on each backing physical buffer.
    ///
    /// Returns `true` if every mapped sub-range was already synced for
    /// `cur_seq`.
    pub fn synchronize_multi_range_for_seq(
        &self,
        range: &MultiRange,
        cur_seq: i32,
        bound_kind: u8,
    ) -> bool {
        let mut all_synced = true;
        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            let addr = sub.address();
            let sz = sub.size();
            if addr == PTE_UNMAPPED || sz == 0 {
                continue;
            }
            let end = addr.saturating_add(sz);
            if let Some(sub_buf) = self.lookup_mru_buffer(addr, end) {
                if bound_kind != 0 {
                    sub_buf.mark_bound_kind(bound_kind);
                }
                if !sub_buf.is_synced_for_seq(addr, sz, cur_seq) {
                    sub_buf.synchronize_memory(addr, sz);
                    all_synced = false;
                }
                continue;
            }
            let _ = self.buffers.with_overlap(addr, sz, |sub_buf| {
                if bound_kind != 0 {
                    sub_buf.mark_bound_kind(bound_kind);
                }
                if !sub_buf.is_synced_for_seq(addr, sz, cur_seq) {
                    sub_buf.synchronize_memory(addr, sz);
                    all_synced = false;
                }
            });
        }
        all_synced
    }

    /// Synchronize mapped physical sub-ranges of `range` up to `sync_limit`
    /// bytes (`0` = full `range`) that are not already clean for `cur_seq`,
    /// avoiding redundant `synchronize_memory` calls. Optionally marks
    /// `bound_kind` on each backing physical buffer.
    ///
    /// For read-only UBO bindings (`bound_kind == BOUND_KIND_UBO`) with a
    /// non-zero `cur_cpu_gen`, skips volatile sub-ranges already verified at
    /// `cur_cpu_gen` with no overlapping inline dirty, and uses the fused
    /// volatile UBO sync path when a volatile-only sub-range needs checking.
    ///
    /// Returns `true` if every inspected mapped sub-range was already synced.
    pub fn synchronize_multi_range_for_seq_clamped(
        &self,
        range: &MultiRange,
        cur_seq: i32,
        bound_kind: u8,
        sync_limit: u64,
        cur_cpu_gen: u64,
    ) -> bool {
        let mut all_synced = true;
        let has_limit = sync_limit > 0;
        let mut remaining_sync = sync_limit;
        let compact_gen = if bound_kind == BOUND_KIND_UBO {
            super::buffer::compact_cpu_gen(cur_cpu_gen)
        } else {
            0
        };
        for i in 0..range.count() {
            if has_limit && remaining_sync == 0 {
                break;
            }
            let sub = range.get_sub_range(i);
            let addr = sub.address();
            let raw_sz = sub.size();
            if raw_sz == 0 {
                continue;
            }
            let sz = if has_limit {
                let clamped = raw_sz.min(remaining_sync);
                remaining_sync -= clamped;
                clamped
            } else {
                raw_sz
            };
            if addr == PTE_UNMAPPED || sz == 0 {
                continue;
            }
            let end = addr.saturating_add(sz);
            let sync_one = |sub_buf: &Buffer| -> bool {
                if bound_kind != 0 {
                    sub_buf.mark_bound_kind(bound_kind);
                }
                if compact_gen != 0 && !sub_buf.has_pending_virtual_writes_fast() {
                    if sub_buf.is_range_volatile_verified_for_cpu_gen(addr, sz, compact_gen) {
                        return true;
                    }
                    if !sub_buf.is_synced_for_seq(addr, sz, cur_seq) {
                        if sub_buf.is_granular() {
                            if let RangeDirtyClass::VolatileOnly { all_volatile } =
                                sub_buf.classify_granular_range_fast(addr, sz)
                            {
                                let res = sub_buf.try_sync_volatile_ubo_fused(
                                    addr,
                                    sz,
                                    cur_seq,
                                    compact_gen,
                                    Some(all_volatile),
                                );
                                return !res.uploaded;
                            }
                        } else if sub_buf.is_non_granular_volatile_only() {
                            let res = sub_buf.try_sync_volatile_ubo_fused(
                                addr,
                                sz,
                                cur_seq,
                                compact_gen,
                                Some(true),
                            );
                            return !res.uploaded;
                        }
                        sub_buf.synchronize_memory(addr, sz);
                        return false;
                    }
                    return true;
                }
                if !sub_buf.is_synced_for_seq(addr, sz, cur_seq) {
                    sub_buf.synchronize_memory(addr, sz);
                    return false;
                }
                true
            };
            if let Some(sub_buf) = self.lookup_mru_buffer(addr, end) {
                if !sync_one(sub_buf) {
                    all_synced = false;
                }
                continue;
            }
            let _ = self.buffers.with_overlap(addr, sz, |sub_buf| {
                if !sync_one(sub_buf) {
                    all_synced = false;
                }
            });
        }
        all_synced
    }

    /// Look up both the host [`BufferRange`] and owning [`Arc<MultiRangeBuffer>`]
    /// for a non-contiguous [`MultiRange`] (`range.count() > 1`), skipping
    /// synchronization of physical sub-ranges already clean for `cur_seq` and
    /// optionally marking `bound_kind` on each physical backing buffer.
    #[must_use]
    pub fn get_buffer_range_multi_cached(
        &self,
        range: &MultiRange,
        stage: BufferStage,
        write: bool,
        bound_kind: u8,
        cur_seq: i32,
    ) -> Option<(BufferRange, Arc<MultiRangeBuffer>)> {
        if range.count() <= 1 {
            return None;
        }
        let found = self.get_multi_range_buffer_inner(range, stage, write, bound_kind, cur_seq)?;
        let host_range = found.get_range(range, write);
        Some((host_range, found))
    }

    /// Look up the [`MultiRangeBuffer`] covering `range`, synchronizing all
    /// mapped physical sub-ranges and tracking virtual writes on non-sparse hosts.
    ///
    /// Mirrors C# `BufferCache.GetBuffer(MultiRange, BufferStage, bool)`.
    fn get_multi_range_buffer(
        &self,
        range: &MultiRange,
        stage: BufferStage,
        write: bool,
    ) -> Option<Arc<MultiRangeBuffer>> {
        let cur_seq = self.context.sequence_number();
        self.get_multi_range_buffer_inner(range, stage, write, 0, cur_seq)
    }

    fn get_multi_range_buffer_inner(
        &self,
        range: &MultiRange,
        stage: BufferStage,
        write: bool,
        bound_kind: u8,
        cur_seq: i32,
    ) -> Option<Arc<MultiRangeBuffer>> {
        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            let addr = sub.address();
            let sz = sub.size();
            if addr == PTE_UNMAPPED || sz == 0 {
                continue;
            }
            let end = addr.saturating_add(sz);
            if let Some(sub_buf) = self.lookup_mru_buffer(addr, end) {
                if bound_kind != 0 {
                    sub_buf.mark_bound_kind(bound_kind);
                }
                if !sub_buf.is_synced_for_seq(addr, sz, cur_seq) {
                    sub_buf.synchronize_memory(addr, sz);
                }
                if write {
                    sub_buf.signal_modified(addr, sz, stage);
                }
                continue;
            }
            let _ = self.buffers.with_overlap(addr, sz, |sub_buf| {
                if bound_kind != 0 {
                    sub_buf.mark_bound_kind(bound_kind);
                }
                if !sub_buf.is_synced_for_seq(addr, sz, cur_seq) {
                    sub_buf.synchronize_memory(addr, sz);
                }
                if write {
                    sub_buf.signal_modified(addr, sz, stage);
                }
            });
        }

        let overlaps = self.multi_range_buffers.find_overlaps_multi(range);
        let found = overlaps
            .into_iter()
            .find(|o| o.range().contains(range))
            .map(MultiRangeBufferRef::into_inner)?;
        found.touch(self.multi_range_use_seq.fetch_add(1, Ordering::Relaxed));

        if write && !found.is_sparse() {
            let seq = self
                .virtual_modified_sequence
                .fetch_add(1, Ordering::AcqRel)
                + 1;
            let ctx = Arc::clone(&self.context);
            found.add_modified_region(
                range,
                seq,
                Box::new(|_, _, _| {}),
                Box::new(move || ctx.sync_number()),
            );
        }

        Some(found)
    }

    /// Synchronize guest-to-host memory for all sub-ranges of a [`MultiRange`].
    pub fn synchronize_buffer_range_from_multi(&self, range: &MultiRange) {
        if range.count() == 1 {
            let sub = range.get_sub_range(0);
            if sub.address() != PTE_UNMAPPED {
                self.synchronize_buffer_range_inner(sub.address(), sub.size(), true);
            }
        } else {
            for i in 0..range.count() {
                let sub = range.get_sub_range(i);
                if sub.address() != PTE_UNMAPPED {
                    self.synchronize_buffer_range_inner(sub.address(), sub.size(), false);
                }
            }
        }
    }

    /// Create aligned buffer, merging with overlaps.
    fn create_buffer_aligned(&mut self, address: u64, size: u64, stage: BufferStage) {
        let end = address.saturating_add(size);
        if let Some(buf) = self.lookup_mru_buffer(address, end) {
            buf.touch_used_frame(self.context.frame_number());
            return;
        }
        // Fast path (99.9%+ of draws): existing buffer already covers [address, address + size).
        if let Some(buf) = self
            .buffers
            .with_overlap(address, size, |br| {
                let bs = br.address();
                let be = br.end_address();
                (bs <= address && end <= be).then(|| Arc::clone(br.inner()))
            })
            .flatten()
        {
            buf.touch_used_frame(self.context.frame_number());
            self.record_mru_buffer(&buf);
            return;
        }
        let _ = self.create_buffer_aligned_slow(address, size, stage);
    }

    /// Create aligned buffer, merging with overlaps, and return the covering
    /// [`Arc<Buffer>`] in a single `self.buffers` lock acquisition.
    fn create_buffer_aligned_arc(
        &mut self,
        address: u64,
        size: u64,
        stage: BufferStage,
    ) -> Arc<Buffer> {
        let end = address.saturating_add(size);
        if let Some(buf) = self.lookup_mru_buffer(address, end) {
            buf.touch_used_frame(self.context.frame_number());
            return Arc::clone(buf);
        }
        // Fast path (99.9%+ of draws): existing buffer already covers [address, address + size).
        if let Some(buf) = self
            .buffers
            .with_overlap(address, size, |br| {
                let bs = br.address();
                let be = br.end_address();
                (bs <= address && end <= be).then(|| Arc::clone(br.inner()))
            })
            .flatten()
        {
            buf.touch_used_frame(self.context.frame_number());
            self.record_mru_buffer(&buf);
            return buf;
        }
        self.create_buffer_aligned_slow(address, size, stage)
    }

    /// Cold path for [`Self::create_buffer_aligned`] and
    /// [`Self::create_buffer_aligned_arc`] when creating or merging buffers.
    fn create_buffer_aligned_slow(
        &mut self,
        address: u64,
        size: u64,
        stage: BufferStage,
    ) -> Arc<Buffer> {
        let end = address.saturating_add(size);
        let overlaps = self.buffers.find_overlaps(address, size);

        if overlaps.is_empty() {
            // No overlap, create fresh buffer.
            let buf = Buffer::new(
                self.renderer.clone(),
                self.physical_memory.clone(),
                self.context.clone(),
                address,
                size,
                stage,
                false,
                &[],
            );
            buf.set_cache_gpu_mod_gen(
                Arc::clone(&self.gpu_mod_gen),
                Arc::clone(&self.gpu_mod_gen_4m),
            );
            self.record_mru_buffer(&buf);
            self.buffers.add(BufferRef(Arc::clone(&buf)));
            self.bump_struct_gen_for_range(address, size);
            self.record_physical_delta(address, end);
            self.physical_total_bytes = self.physical_total_bytes.saturating_add(size);
            self.evict_idle_physical_buffers();
            buf
        } else {
            let end_address = address + size;

            if overlaps[0].address() > address || overlaps[0].end_address() < end_address {
                let mut address = address;
                let mut end_address = end_address;
                let mut any_sparse_compatible = false;

                // Growth heuristic: when appending just past the end of a single
                // existing buffer, speculatively grow by min(size/2, 4 MiB)
                // clamped to contiguous mapped memory so streaming writes past a
                // large buffer do not reallocate and copy it on every 4 KiB page.
                let overlaps = if overlaps.len() == 1
                    && address >= overlaps[0].address()
                    && end_address > overlaps[0].end_address()
                    && end_address - overlaps[0].end_address() <= BUFFER_ALIGNMENT_SIZE * 4
                {
                    let base = overlaps[0].address();
                    let existing_size = overlaps[0].size();
                    let extra = existing_size
                        .wrapping_shr(1)
                        .clamp(BUFFER_ALIGNMENT_SIZE, MAX_DYNAMIC_GROWTH_SIZE)
                        & !BUFFER_ALIGNMENT_MASK;
                    let mut target_end = base.saturating_add(existing_size.saturating_add(extra));
                    // Clamp speculative growth ONLY before an adjacent large
                    // (>= 4 MiB), GPU-write/readback/BDA-exposed, or
                    // `MultiRangeBuffer`-backing buffer so small clean
                    // streaming buffers coalesce in O(N) without O(N^2)
                    // fragmentation or `removal_generation` storms, while
                    // streaming buffers never swallow multi-MiB, BDA,
                    // readback, or stitched-MRB neighbors into a mega-buffer.
                    let mut scan = end_address;
                    while scan < target_end {
                        let Some((next_start, next_end, should_clamp)) =
                            self.buffers.with_overlap(scan, target_end - scan, |br| {
                                (
                                    br.address(),
                                    br.end_address(),
                                    br.size() >= MAX_DYNAMIC_GROWTH_SIZE
                                        || br.is_gpu_write_readback_or_bda()
                                        || br.has_virtual_dependencies(),
                                )
                            })
                        else {
                            break;
                        };
                        if should_clamp {
                            target_end = target_end.min(next_start & !BUFFER_ALIGNMENT_MASK);
                            break;
                        }
                        if next_end <= scan {
                            break;
                        }
                        scan = next_end;
                    }
                    let mut probe = end_address;
                    while probe < target_end && self.physical_memory.is_mapped(probe) {
                        probe = probe.saturating_add(BUFFER_ALIGNMENT_SIZE);
                    }
                    end_address = probe.max(end_address);
                    self.buffers.find_overlaps(base, end_address - base)
                } else {
                    overlaps
                };

                let mut overlaps = overlaps;
                address = address.min(overlaps[0].address());
                end_address = end_address.max(overlaps.last().unwrap().end_address());

                for o in &overlaps {
                    any_sparse_compatible |= o.sparse_compatible();
                }

                // Preserve 64 KiB alignment invariants whenever merging into a
                // sparse-compatible physical buffer so `vkQueueBindSparse`
                // offsets stay page-aligned.
                if any_sparse_compatible {
                    let align_mask = SPARSE_BUFFER_ALIGNMENT_SIZE - 1;
                    loop {
                        address = address.min(overlaps[0].address()) & !align_mask;
                        end_address = (end_address.max(overlaps.last().unwrap().end_address())
                            + align_mask)
                            & !align_mask;
                        let old_count = overlaps.len();
                        overlaps = self.buffers.find_overlaps(address, end_address - address);
                        if overlaps.len() == old_count {
                            break;
                        }
                    }
                }

                // Remove overlaps from list.
                let first_addr = overlaps[0].address();
                let last_end = overlaps.last().unwrap().end_address();
                let removed_bytes: u64 = overlaps.iter().map(AddressRange::size).sum();
                self.buffers.remove_range(first_addr, last_end - first_addr);
                self.physical_total_bytes = self.physical_total_bytes.saturating_sub(removed_bytes);
                self.clear_mru_buffers();

                let new_size = end_address - address;
                let new_buffer = self.create_buffer_merged(
                    address,
                    new_size,
                    stage,
                    any_sparse_compatible,
                    &overlaps,
                );
                self.record_mru_buffer(&new_buffer);
                self.buffers.add(BufferRef(Arc::clone(&new_buffer)));
                self.bump_struct_gen_for_range(address, new_size);
                self.physical_total_bytes = self.physical_total_bytes.saturating_add(new_size);
                self.recreate_multi_range_buffers(address, new_size);
                self.evict_idle_physical_buffers();
                new_buffer
            } else {
                // Existing buffer fully contains the range.
                let buf = overlaps
                    .into_iter()
                    .next()
                    .expect("non-empty overlaps")
                    .into_inner();
                buf.touch_used_frame(self.context.frame_number());
                self.record_mru_buffer(&buf);
                buf
            }
        }
    }

    /// Create aligned buffer with sparse alignment constraints.
    fn create_buffer_aligned_with_sparse(
        &mut self,
        address: u64,
        size: u64,
        stage: BufferStage,
        alignment: u64,
    ) {
        let sparse_aligned = alignment >= SPARSE_BUFFER_ALIGNMENT_SIZE;
        let overlaps = self.buffers.find_overlaps(address, size);

        if overlaps.is_empty() {
            let buf = Buffer::new(
                self.renderer.clone(),
                self.physical_memory.clone(),
                self.context.clone(),
                address,
                size,
                stage,
                sparse_aligned,
                &[],
            );
            buf.set_cache_gpu_mod_gen(
                Arc::clone(&self.gpu_mod_gen),
                Arc::clone(&self.gpu_mod_gen_4m),
            );
            self.buffers.add(BufferRef(buf));
            self.bump_struct_gen_for_range(address, size);
            self.record_physical_delta(address, address + size);
            self.physical_total_bytes = self.physical_total_bytes.saturating_add(size);
            self.evict_idle_physical_buffers();
        } else {
            let end_address = address + size;

            if overlaps.len() > 1
                || overlaps[0].address() > address
                || overlaps[0].end_address() < end_address
                || (overlaps[0].address() & (alignment - 1)) != 0
                || (sparse_aligned && (overlaps[0].end_address() & (alignment - 1)) != 0)
                || (!overlaps[0].sparse_compatible() && sparse_aligned)
            {
                // Extend the range to cover all overlapping buffers, aligned
                // down to the required alignment, iterating until convergence.
                let mut address = address;
                let mut end_address = end_address.max(overlaps.last().unwrap().end_address());
                let mut overlaps = overlaps;
                loop {
                    address = address.min(overlaps[0].address());
                    end_address = end_address.max(overlaps.last().unwrap().end_address());
                    address &= !(alignment - 1);
                    if sparse_aligned {
                        end_address = (end_address + alignment - 1) & !(alignment - 1);
                    }

                    let old_count = overlaps.len();
                    overlaps = self.buffers.find_overlaps(address, end_address - address);
                    if overlaps.len() == old_count {
                        break;
                    }
                }

                let first_addr = overlaps[0].address();
                let last_end = overlaps.last().unwrap().end_address();
                let removed_bytes: u64 = overlaps.iter().map(AddressRange::size).sum();
                self.buffers.remove_range(first_addr, last_end - first_addr);
                self.physical_total_bytes = self.physical_total_bytes.saturating_sub(removed_bytes);
                self.clear_mru_buffers();

                let new_size = end_address - address;
                let new_buffer =
                    self.create_buffer_merged(address, new_size, stage, sparse_aligned, &overlaps);
                self.record_mru_buffer(&new_buffer);
                self.buffers.add(BufferRef(new_buffer));
                self.bump_struct_gen_for_range(address, new_size);
                self.physical_total_bytes = self.physical_total_bytes.saturating_add(new_size);
                self.recreate_multi_range_buffers(address, new_size);
                self.evict_idle_physical_buffers();
            }
        }
    }

    /// Create a new merged buffer from overlapping buffers.
    ///
    /// Copies data from old buffers, inherits modified ranges, decrements
    /// their reference counts.
    fn create_buffer_merged(
        &mut self,
        address: u64,
        size: u64,
        stage: BufferStage,
        sparse_compatible: bool,
        overlaps: &[BufferRef],
    ) -> Arc<Buffer> {
        let base_refs: Vec<&Buffer> = overlaps.iter().map(|b| &*b.0).collect();
        let new_buffer = Buffer::new(
            self.renderer.clone(),
            self.physical_memory.clone(),
            self.context.clone(),
            address,
            size,
            stage,
            sparse_compatible,
            &base_refs,
        );
        new_buffer.set_cache_gpu_mod_gen(
            Arc::clone(&self.gpu_mod_gen),
            Arc::clone(&self.gpu_mod_gen_4m),
        );

        let mut any_modified = false;
        for old_buf in overlaps {
            let dst_offset = (old_buf.address() - new_buffer.address()) as i32;
            old_buf.copy_to(&new_buffer, dst_offset);
            if old_buf.is_modified(old_buf.address(), old_buf.size()) {
                any_modified = true;
            }
            new_buffer.inherit_modified_ranges(&old_buf.0);
            let old_key = Arc::as_ptr(&old_buf.0) as usize;
            self.bda_exposure_meta.remove(&old_key);
            old_buf.0.withdraw_from_bda();
            old_buf.decrement_reference_count();
        }
        if any_modified {
            self.gpu_mod_gen.fetch_add(1, Ordering::Release);
            super::buffer::bump_gpu_mod_gen_4m_for_range(&self.gpu_mod_gen_4m, address, size);
        }
        // Covers every buffer that was merged as well.
        self.record_physical_delta(address, address + size);

        new_buffer.synchronize_memory(address, size);

        // Notify rebind needed.
        if !overlaps.is_empty() {
            self.note_removal();
        }

        self.prune_caches = true;

        new_buffer
    }

    // -----------------------------------------------------------------------
    // Buffer lookup
    // -----------------------------------------------------------------------

    /// Current GPU memory-tracking sequence number.
    #[inline]
    #[must_use]
    pub fn sequence_number(&self) -> i32 {
        self.context.sequence_number()
    }

    /// Number of the next guest sync point.
    #[inline]
    #[must_use]
    pub(crate) fn sync_number(&self) -> u64 {
        self.context.sync_number()
    }

    /// Current presented frame number, for [`Buffer::touch_used_frame`].
    #[inline]
    #[must_use]
    pub fn frame_number(&self) -> u64 {
        self.context.frame_number()
    }

    /// Current guest-CPU write visibility generation (bumped on submissions,
    /// CPU-signaled sync waits, explicit CPU syncs, and frame boundaries;
    /// `0` when untracked).
    #[inline]
    #[must_use]
    pub fn guest_cpu_write_gen(&self) -> u64 {
        self.context.guest_cpu_write_gen()
    }

    /// Look up the owning [`Arc<Buffer>`] covering `[address, address + size)`
    /// without synchronizing (used by [`super::buffer_manager::BufferManager`] per-slot caching).
    #[inline]
    #[must_use]
    pub fn find_buffer_arc(&self, address: u64, size: u64) -> Option<Arc<Buffer>> {
        self.buffers.find_overlap(address, size.max(1)).map(|br| {
            let buf = br.into_inner();
            buf.touch_used_frame(self.context.frame_number());
            buf
        })
    }

    /// Get the buffer containing a given physical address range.
    ///
    /// Assumes the buffer already exists (call `create_buffer` first).
    /// Synchronizes guest-to-host memory and optionally marks modified.
    pub fn get_buffer(
        &self,
        address: u64,
        size: u64,
        stage: BufferStage,
        write: bool,
    ) -> Arc<Buffer> {
        let buf_ref = if size != 0 {
            let br = self
                .buffers
                .find_overlap(address, size)
                .expect("Buffer not found for address range");

            br.copy_from_dependant_virtual_buffers();
            br.synchronize_memory(address, size);

            if write {
                br.signal_modified(address, size, stage);
            }

            br
        } else {
            self.buffers
                .find_overlap(address, 1)
                .expect("Buffer not found for address")
        };

        buf_ref.into_inner()
    }

    /// Get a buffer sub-range aligned to page boundaries.
    pub fn get_buffer_range_aligned(
        &self,
        address: u64,
        size: u64,
        stage: BufferStage,
        write: bool,
    ) -> BufferRange {
        if size != 0 {
            self.buffers
                .with_overlap(address, size, |br| {
                    br.copy_from_dependant_virtual_buffers();
                    br.synchronize_memory(address, size);
                    if write {
                        br.signal_modified(address, size, stage);
                    }
                    br.get_range_aligned(address, size, write)
                })
                .expect("Buffer not found for address range")
        } else {
            self.buffers
                .with_overlap(address, 1, |br| br.get_range_aligned(address, size, write))
                .expect("Buffer not found for address")
        }
    }

    /// Get a buffer sub-range for a given physical range.
    pub fn get_buffer_range(
        &self,
        address: u64,
        size: u64,
        stage: BufferStage,
        write: bool,
    ) -> BufferRange {
        let lookup_sz = size.max(1);
        let end = address.saturating_add(lookup_sz);
        if let Some(br) = self.lookup_mru_buffer(address, end) {
            if size != 0 {
                br.copy_from_dependant_virtual_buffers();
                br.synchronize_memory(address, size);
                if write {
                    br.signal_modified(address, size, stage);
                }
            }
            return br.get_range(address, size, write);
        }
        if size != 0 {
            self.buffers
                .with_overlap(address, size, |br| {
                    br.copy_from_dependant_virtual_buffers();
                    br.synchronize_memory(address, size);
                    if write {
                        br.signal_modified(address, size, stage);
                    }
                    br.get_range(address, size, write)
                })
                .expect("Buffer not found for address range")
        } else {
            self.buffers
                .with_overlap(address, 1, |br| br.get_range(address, size, write))
                .expect("Buffer not found for address")
        }
    }

    /// Resolve both the synchronized host [`BufferRange`] and the owning
    /// [`Arc<Buffer>`] in a single MRU or `NonOverlappingRangeList` lookup,
    /// synchronizing only `sync_size` bytes (`<= size`) from guest memory.
    #[must_use]
    pub fn get_buffer_range_with_arc_sync(
        &self,
        address: u64,
        size: u64,
        sync_size: u64,
        stage: BufferStage,
        write: bool,
        aligned: bool,
    ) -> (BufferRange, Arc<Buffer>) {
        let lookup_sz = size.max(1);
        let end = address.saturating_add(lookup_sz);
        if let Some(br) = self.lookup_mru_buffer(address, end) {
            if size != 0 {
                br.copy_from_dependant_virtual_buffers();
                if sync_size != 0 {
                    br.synchronize_memory(address, sync_size);
                }
                if write {
                    br.signal_modified(address, size, stage);
                }
            }
            let range = if aligned {
                br.get_range_aligned(address, size, write)
            } else {
                br.get_range(address, size, write)
            };
            return (range, Arc::clone(br));
        }
        self.buffers
            .with_overlap(address, lookup_sz, |br| {
                if size != 0 {
                    br.copy_from_dependant_virtual_buffers();
                    if sync_size != 0 {
                        br.synchronize_memory(address, sync_size);
                    }
                    if write {
                        br.signal_modified(address, size, stage);
                    }
                }
                let range = if aligned {
                    br.get_range_aligned(address, size, write)
                } else {
                    br.get_range(address, size, write)
                };
                (range, Arc::clone(br.inner()))
            })
            .expect("Buffer not found for address range")
    }

    /// Resolve both the synchronized host [`BufferRange`] and the owning
    /// [`Arc<Buffer>`] in a single MRU or `NonOverlappingRangeList` lookup.
    #[must_use]
    pub fn get_buffer_range_with_arc(
        &self,
        address: u64,
        size: u64,
        stage: BufferStage,
        write: bool,
        aligned: bool,
    ) -> (BufferRange, Arc<Buffer>) {
        self.get_buffer_range_with_arc_sync(address, size, size, stage, write, aligned)
    }

    // -----------------------------------------------------------------------
    // Synchronization
    // -----------------------------------------------------------------------

    /// Synchronize guest-to-host memory for a given physical range.
    pub fn synchronize_buffer_range(&self, address: u64, size: u64) {
        self.synchronize_buffer_range_inner(address, size, true);
    }

    fn synchronize_buffer_range_inner(&self, address: u64, size: u64, copy_back_virtual: bool) {
        if size != 0 {
            let _ = self.buffers.with_overlap(address, size, |buf_ref| {
                if copy_back_virtual {
                    buf_ref.copy_from_dependant_virtual_buffers();
                }
                buf_ref.synchronize_memory(address, size);
            });
        }
    }

    /// Synchronously flush any GPU-modified cached buffers overlapping
    /// `[address, address + size)` back to guest physical memory.
    ///
    /// On the GPU thread, that includes what shaders may have written through the address
    /// of the buffer, see [`Self::may_range_be_modified`]. Others cannot tell whether such
    /// a shader is running, and never counted on getting that.
    pub fn flush_range(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        for buf in self.buffers.find_overlaps(address, size) {
            buf.flush_modified_range(address, size);
            if buf.may_hold_bda_writes_for(address, size) && self.context.is_gpu_thread() {
                buf.flush_bda_writes(address, size, (address, address.saturating_add(size)));
            }
        }
    }

    /// Mark any existing cached buffers overlapping `[address, address + size)`
    /// dirty so their next GPU use uploads the updated guest memory bytes.
    pub fn force_dirty_range(&self, address: u64, size: u64) {
        let _ = self.force_dirty_range_with(address, size, Buffer::force_dirty);
    }

    fn force_dirty_range_with(&self, address: u64, size: u64, force_dirty: ForceDirtyFn) -> bool {
        if size == 0 {
            return false;
        }
        let end = address.saturating_add(size);
        let mut any = false;
        for buf in self.buffers.find_overlaps(address, size) {
            let start = address.max(buf.address());
            let clamped_end = end.min(buf.end_address());
            if start < clamped_end {
                force_dirty(&buf, start, clamped_end - start);
                any = true;
            }
        }
        any
    }

    // -----------------------------------------------------------------------
    // Force dirty / check modified (cached fast paths)
    // -----------------------------------------------------------------------

    /// Force a buffer region dirty (cached lookup by physical address).
    ///
    /// Returns `false` if there is no buffer.
    pub fn force_dirty(&mut self, address: u64, size: u64) -> bool {
        self.force_dirty_with(address, size, Buffer::force_dirty)
    }

    /// [`Self::force_dirty`] for inline uniform buffer updates, see
    /// [`Buffer::force_dirty_ubo_inline`].
    pub fn force_dirty_ubo_inline(&mut self, address: u64, size: u64) -> bool {
        self.force_dirty_ubo_inline_with_line_mask(address, size, u64::MAX)
    }

    /// [`Self::force_dirty_ubo_inline`] tagged with an exact 64-byte cache-line
    /// dirty mask (`dirty_64b_mask`) for single-page UBO dirty-ring filtering
    /// (use `u64::MAX` for multi-page or conservative fallback writers).
    pub fn force_dirty_ubo_inline_with_line_mask(
        &mut self,
        address: u64,
        size: u64,
        dirty_64b_mask: u64,
    ) -> bool {
        self.force_dirty_with(address, size, |buf, addr, sz| {
            buf.force_dirty_ubo_inline_with_line_mask(addr, sz, dirty_64b_mask);
        })
    }

    fn force_dirty_with(
        &mut self,
        address: u64,
        size: u64,
        force_dirty: impl Fn(&Buffer, u64, u64),
    ) -> bool {
        if size == 0 {
            return true;
        }
        if self.prune_caches {
            self.prune();
        }
        let end = address.saturating_add(size);

        // 8-way MRU range-covering fast path (zero HashMap, zero `find_overlap`,
        // zero `Arc::clone` across sequential inline UBO ring offsets).
        if self.ubo_inline_cache_gen == self.removal_generation {
            if let Some((s, e, ref buf)) = self.ubo_inline_cache[0] {
                if address >= s && end <= e {
                    force_dirty(buf, address, size);
                    return true;
                }
            }
            if let Some(rel) = self.ubo_inline_cache[1..].iter().position(|slot| {
                slot.as_ref()
                    .is_some_and(|(s, e, _)| address >= *s && end <= *e)
            }) {
                self.ubo_inline_cache[..=rel + 1].rotate_right(1);
                if let Some((_, _, ref buf)) = self.ubo_inline_cache[0] {
                    force_dirty(buf, address, size);
                    return true;
                }
            }
        }

        if let Some(buf) = self.lookup_mru_buffer_mut(address, end).cloned() {
            force_dirty(&buf, address, size);
            self.record_ubo_inline_buffer(&buf);
            return true;
        }

        // Cache miss -- look up physical buffer.
        let Some(buf_ref) = self.buffers.find_overlap(address, size) else {
            return false;
        };
        let buf = buf_ref.into_inner();
        force_dirty(&buf, address, size);
        if address >= buf.address() && end <= buf.end_address() {
            self.record_ubo_inline_buffer(&buf);
            self.record_mru_buffer(&buf);
        }
        true
    }

    /// Translate a GPU virtual address range and force the overlapping cached
    /// buffer region(s) dirty so their next GPU use uploads the updated bytes.
    ///
    /// Mirrors C# `BufferCache.ForceDirty(MemoryManager, ulong, ulong)`.
    pub fn force_dirty_gpu_va(&mut self, memory_manager: &MemoryManager, gpu_va: u64, size: u64) {
        let _ =
            self.force_dirty_gpu_va_with(memory_manager, gpu_va, size, Buffer::force_dirty, false);
    }

    /// [`Self::force_dirty_gpu_va`] for inline uniform buffer updates, see
    /// [`Buffer::force_dirty_ubo_inline`].
    ///
    /// When no cached buffer overlaps the written physical page(s) (e.g. an
    /// evicted or not-yet-cached inline-updated UBO page), calls
    /// `buffer::note_dma_write` so `SettledStageCache` still observes the write
    /// without creating phantom buffers or polluting `GLOBAL_FORCE_DIRTY_GEN`
    /// on general 2D texture blits.
    pub fn force_dirty_ubo_inline_gpu_va(
        &mut self,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
    ) {
        let _ = self.force_dirty_gpu_va_with(
            memory_manager,
            gpu_va,
            size,
            Buffer::force_dirty_ubo_inline,
            true,
        );
    }

    fn force_dirty_gpu_va_with(
        &mut self,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        force_dirty: ForceDirtyFn,
        note_uncached: bool,
    ) -> bool {
        if size == 0 || gpu_va == 0 {
            return false;
        }
        if self.prune_caches {
            self.prune();
        }

        let end_gpu_va = gpu_va.saturating_add(size);
        if let Some(entry) = self.dirty_cache.get(&gpu_va) {
            if entry.is_valid(end_gpu_va) {
                force_dirty(&entry.buffer, entry.address, size);
                return false;
            }
        }

        // Fast path: range stays within a single 4 KiB GPU page, so it is
        // guaranteed to map to a single contiguous physical range. Translate
        // without creating phantom buffers for uncached (e.g. texture) memory.
        let same_page = (gpu_va ^ end_gpu_va.saturating_sub(1)) < 0x1000;
        if same_page {
            let address = memory_manager.translate(gpu_va);
            if address == PTE_UNMAPPED {
                return false;
            }
            if !self.force_dirty_range_with(address, size, force_dirty) {
                if note_uncached {
                    super::buffer::note_dma_write();
                    return true;
                }
                return false;
            }
            if let Some(buf_ref) = self.buffers.find_overlap(address, size) {
                let buf = buf_ref.inner();
                if address >= buf.address() && address.saturating_add(size) <= buf.end_address() {
                    // Cap cached validity at both the end of this GPU page and
                    // the end of the enclosing buffer so a later larger write
                    // crossing into another page or buffer misses `dirty_cache`.
                    let page_end = (gpu_va & !0xFFF).saturating_add(0x1000);
                    let valid_end =
                        page_end.min(gpu_va.saturating_add(buf.end_address() - address));
                    let entry =
                        BufferCacheEntry::new_bounded(address, gpu_va, valid_end, buf.clone());
                    self.dirty_cache.insert(gpu_va, entry);
                }
            }
            return false;
        }

        // Multi-page path: translate every physical sub-range without creating
        // phantom buffers (handles both contiguous and non-contiguous GPU VAs).
        let range = memory_manager.get_physical_regions(gpu_va, size);
        if range.count() == 1 {
            let sub = range.get_sub_range(0);
            let address = sub.address();
            if address == PTE_UNMAPPED || sub.size() == 0 {
                return false;
            }
            if !self.force_dirty_range_with(address, sub.size(), force_dirty) {
                if note_uncached {
                    super::buffer::note_dma_write();
                    return true;
                }
                return false;
            }
            if let Some(buf_ref) = self.buffers.find_overlap(address, sub.size()) {
                let buf = buf_ref.inner();
                if address >= buf.address()
                    && address.saturating_add(sub.size()) <= buf.end_address()
                {
                    let entry =
                        BufferCacheEntry::new_bounded(address, gpu_va, end_gpu_va, buf.clone());
                    self.dirty_cache.insert(gpu_va, entry);
                }
            }
            false
        } else {
            let mut any_uncached = false;
            for i in 0..range.count() {
                let sub = range.get_sub_range(i);
                let address = sub.address();
                if address == PTE_UNMAPPED || sub.size() == 0 {
                    continue;
                }
                if !self.force_dirty_range_with(address, sub.size(), force_dirty) {
                    any_uncached = true;
                }
            }
            if note_uncached && any_uncached {
                super::buffer::note_dma_write();
                return true;
            }
            false
        }
    }

    /// Returns whether any cached buffer overlapping `[address, address + size)`
    /// has GPU-modified bytes not yet flushed to guest memory.
    ///
    /// Does not include what shaders may have written through the address of the buffer.
    /// Whoever is about to rely on guest memory has to use [`Self::may_range_be_modified`].
    #[must_use]
    pub fn is_range_modified(&self, address: u64, size: u64) -> bool {
        self.is_any_buffer_of_range(address, size, Buffer::is_modified)
    }

    /// Returns whether guest memory may lack anything that the GPU wrote to
    /// `[address, address + size)`, see [`Buffer::may_be_gpu_modified`].
    #[must_use]
    pub fn may_range_be_modified(&self, address: u64, size: u64) -> bool {
        self.is_any_buffer_of_range(address, size, Buffer::may_be_gpu_modified)
    }

    /// Returns whether shaders may have written to `[address, address + size)`
    /// through a raw BDA pointer without guest memory having those bytes yet,
    /// see [`Buffer::may_hold_bda_writes_for`].
    #[must_use]
    pub fn may_range_hold_bda_writes(&self, address: u64, size: u64) -> bool {
        self.is_any_buffer_of_range(address, size, Buffer::may_hold_bda_writes_for)
    }

    /// Whether `is_modified` is true for the part of `[address, address + size)` that is
    /// within any of the cached buffers.
    #[inline]
    fn is_any_buffer_of_range(
        &self,
        address: u64,
        size: u64,
        is_modified: impl Fn(&Buffer, u64, u64) -> bool,
    ) -> bool {
        if size == 0 {
            return false;
        }
        let end = address.saturating_add(size);
        if self.ubo_inline_cache_gen == self.removal_generation {
            for (s, e, buf) in self.ubo_inline_cache.iter().flatten() {
                if address >= *s && end <= *e {
                    return is_modified(buf, address, size);
                }
            }
        }
        if let Some(buf) = self.lookup_mru_buffer(address, end) {
            return is_modified(buf, address, size);
        }
        match self.buffers.with_overlap(address, size, |br| {
            let buf = br.inner();
            if address >= buf.address() && end <= buf.end_address() {
                Some(is_modified(buf, address, size))
            } else {
                None
            }
        }) {
            None => false,
            Some(Some(modified)) => modified,
            Some(None) => {
                for buf_ref in self.buffers.find_overlaps(address, size) {
                    let buf = buf_ref.inner();
                    let start = address.max(buf.address());
                    let overlap_end = end.min(buf.end_address());
                    if start < overlap_end && is_modified(buf, start, overlap_end - start) {
                        return true;
                    }
                }
                false
            }
        }
    }

    /// Checks whether `[address, address + size)` may have GPU-modified bytes, like
    /// [`Self::may_range_be_modified`], and, when modified, ensures a covering host
    /// buffer exists, synchronizes the range, and returns `(host_range,
    /// removal_generation)` in a single MRU or `NonOverlappingRangeList` lookup.
    ///
    /// Returns `None` when no cached buffer overlapping `[address, address + size)`
    /// may have GPU-modified bytes.
    pub fn resolve_modified_indirect_buffer(
        &mut self,
        address: u64,
        size: u64,
    ) -> Option<(BufferRange, u64)> {
        if size == 0 {
            return None;
        }
        let end = address.saturating_add(size);
        let cur_frame = self.context.frame_number();
        let cur_seq = self.context.sequence_number();
        if let Some(buf) = self.lookup_mru_buffer_mut(address, end) {
            let range = Self::resolve_modified_range_of(buf, address, size, cur_frame, cur_seq)?;
            return Some((range, self.removal_generation()));
        }
        let single_enclosing = self.buffers.with_overlap(address, size, |br| {
            let buf = br.inner();
            if address >= buf.address() && end <= buf.end_address() {
                Some(Arc::clone(buf))
            } else {
                None
            }
        });
        match single_enclosing {
            None => None,
            Some(Some(buf)) => {
                self.record_mru_buffer(&buf);
                let range =
                    Self::resolve_modified_range_of(&buf, address, size, cur_frame, cur_seq)?;
                Some((range, self.removal_generation()))
            }
            Some(None) => {
                if !self.may_range_be_modified(address, size) {
                    return None;
                }
                self.create_buffer(address, size, BufferStage::Indirect);
                Some((
                    self.get_buffer_range(address, size, BufferStage::Indirect, false),
                    self.removal_generation(),
                ))
            }
        }
    }

    /// [`Self::resolve_modified_indirect_buffer`] for a range that is all within `buf`.
    #[inline]
    fn resolve_modified_range_of(
        buf: &Buffer,
        address: u64,
        size: u64,
        cur_frame: u64,
        cur_seq: i32,
    ) -> Option<BufferRange> {
        let may_hold_bda_writes = buf.may_hold_bda_writes_for(address, size);
        if !may_hold_bda_writes && !buf.is_modified(address, size) {
            return None;
        }
        buf.touch_used_frame(cur_frame);
        let has_vdeps = buf.has_virtual_deps();
        if has_vdeps {
            buf.copy_from_dependant_virtual_buffers();
        }
        if has_vdeps
            || (!buf.is_whole_buffer_clean_fast()
                && !buf.is_synced_for_seq_after_clean_check(address, size, cur_seq))
        {
            if may_hold_bda_writes {
                buf.synchronize_keeping_bda_writes(address, size);
            } else {
                buf.synchronize_memory(address, size);
            }
        }
        Some(buf.get_range_untouched(address, size, false))
    }

    /// Check if a buffer region has been GPU-modified (cached lookup).
    pub fn check_modified(&mut self, address: u64, size: u64) -> (bool, u64) {
        if self.prune_caches {
            self.prune();
        }

        let mask = BUFFER_ALIGNMENT_MASK;
        let aligned_addr = address & !mask;
        let aligned_end = (address + size + mask) & !mask;
        let aligned_size = aligned_end - aligned_addr;

        if let Some(entry) = self.modified_cache.get(&aligned_addr) {
            if entry.is_valid(aligned_end) {
                let out_addr = entry.address | (address & mask);
                return (
                    entry.buffer.is_modified(entry.address, aligned_size),
                    out_addr,
                );
            }
        }

        // Cache miss.
        if let Some(buf_ref) = self.buffers.find_overlap(aligned_addr, aligned_size) {
            let entry = BufferCacheEntry::new(aligned_addr, aligned_addr, buf_ref.inner().clone());
            let out_addr = entry.address | (address & mask);
            let modified = entry.buffer.is_modified(entry.address, aligned_size);
            self.modified_cache.insert(aligned_addr, entry);
            return (modified, out_addr);
        }

        (false, address)
    }

    /// Translate a GPU virtual address range and check if it has been GPU-modified
    /// (creating a tracked buffer if needed).
    ///
    /// Mirrors C# `BufferCache.CheckModified(MemoryManager, ulong, ulong, out ulong)`.
    pub fn check_modified_gpu_va(
        &mut self,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
    ) -> (bool, u64) {
        if gpu_va == 0 {
            return (false, PTE_UNMAPPED);
        }
        let phys = memory_manager.translate(gpu_va);
        if phys == PTE_UNMAPPED {
            return (false, PTE_UNMAPPED);
        }
        self.create_buffer(phys, size, BufferStage::None);
        self.check_modified(phys, size)
    }

    // -----------------------------------------------------------------------
    // Copy / clear
    // -----------------------------------------------------------------------

    /// Resolve or allocate a contiguous host buffer covering `[dst_va, dst_va + size)`
    /// as the target of a GPU-side transfer (e.g. batched `vkCmdCopyImageToBuffer`
    /// from `DmaClass`), returning `(physical_address, owning_buffer, host_range)`.
    /// Returns `None` if `dst_va` is unmapped or spans multiple non-contiguous
    /// physical pages.
    pub fn prepare_copy_dst_buffer_gpu_va(
        &mut self,
        memory_manager: &MemoryManager,
        dst_va: u64,
        size: u64,
    ) -> Option<(u64, Arc<Buffer>, BufferRange)> {
        if size == 0 || size > i32::MAX as u64 {
            return None;
        }
        let dst_range = self.translate_and_create_multi_buffers_physical_only(
            memory_manager,
            dst_va,
            size,
            BufferStage::Copy,
        );
        if dst_range.count() != 1 {
            return None;
        }
        let sub = dst_range.get_sub_range(0);
        let dst_addr = sub.address();
        if dst_addr == PTE_UNMAPPED || sub.size() < size {
            return None;
        }
        let dst_buf = self.get_buffer(dst_addr, size, BufferStage::Copy, false);
        let dst_offset = dst_addr.checked_sub(dst_buf.address())?;
        let range = BufferRange::new(dst_buf.handle(), dst_offset as i32, size as i32);
        Some((dst_addr, dst_buf, range))
    }

    /// GPU-side copy between two GPU virtual address ranges (handles both
    /// contiguous and multi-range physical mappings).
    ///
    /// Mirrors C# `BufferCache.CopyBuffer(MemoryManager, ulong, ulong, ulong)`.
    pub fn copy_buffer_gpu_va(
        &mut self,
        memory_manager: &MemoryManager,
        src_va: u64,
        dst_va: u64,
        size: u64,
    ) {
        if size == 0 {
            return;
        }
        let src_range = self.translate_and_create_multi_buffers_physical_only(
            memory_manager,
            src_va,
            size,
            BufferStage::Copy,
        );
        let dst_range = self.translate_and_create_multi_buffers_physical_only(
            memory_manager,
            dst_va,
            size,
            BufferStage::Copy,
        );

        if src_range.count() == 1 && dst_range.count() == 1 {
            let src_addr = src_range.get_sub_range(0).address();
            let dst_addr = dst_range.get_sub_range(0).address();
            if src_addr != PTE_UNMAPPED && dst_addr != PTE_UNMAPPED {
                self.copy_buffer(src_addr, dst_addr, size);
            }
            return;
        }

        let mut copied_size = 0u64;
        let mut src_offset = 0u64;
        let mut dst_offset = 0u64;
        let mut src_idx = 0usize;
        let mut dst_idx = 0usize;

        while copied_size < size && src_idx < src_range.count() && dst_idx < dst_range.count() {
            if src_range.get_sub_range(src_idx).size() == src_offset {
                src_idx += 1;
                src_offset = 0;
                if src_idx >= src_range.count() {
                    break;
                }
            }
            if dst_range.get_sub_range(dst_idx).size() == dst_offset {
                dst_idx += 1;
                dst_offset = 0;
                if dst_idx >= dst_range.count() {
                    break;
                }
            }

            let src_sub = src_range.get_sub_range(src_idx);
            let dst_sub = dst_range.get_sub_range(dst_idx);
            let copy_size = (src_sub.size() - src_offset).min(dst_sub.size() - dst_offset);

            if src_sub.address() != PTE_UNMAPPED && dst_sub.address() != PTE_UNMAPPED {
                self.copy_buffer(
                    src_sub.address() + src_offset,
                    dst_sub.address() + dst_offset,
                    copy_size,
                );
            }

            src_offset += copy_size;
            dst_offset += copy_size;
            copied_size += copy_size;
        }
    }

    /// GPU-side copy between two physical buffer ranges.
    pub fn copy_buffer(&self, src_address: u64, dst_address: u64, size: u64) {
        if size == 0 {
            return;
        }
        // When the source range is purely CPU-sourced (fully covered by a
        // single unmodified, non-virtual-dep buffer that no shader may have
        // written to through its address since, and non-overlapping with `dst`),
        // upload the CPU bytes straight to `dst` via
        // `set_buffer_data` instead of uploading `src` and immediately issuing
        // a GPU `copy_buffer` that hits `RPE_BCP_COPY_SRC_GPU` and breaks the
        // active render pass.
        let src_end = src_address.saturating_add(size);
        let dst_end = dst_address.saturating_add(size);
        let non_overlapping = src_end <= dst_address || dst_end <= src_address;
        if let Some(src_buffer) = self.buffers.find_overlap(src_address, size) {
            // Volatile pages would be uploaded over what shaders wrote to them otherwise,
            // whether the guest changed them or not. They are not checked once more below.
            // What the guest wrote after the shaders is known to be in its memory then.
            if src_buffer.may_hold_bda_writes_for(src_address, size) {
                src_buffer.copy_from_dependant_virtual_buffers();
                src_buffer.synchronize_keeping_bda_writes(src_address, size);
            }
        }
        let src_cpu_only = non_overlapping
            && self
                .buffers
                .with_overlap(src_address, size, |br| {
                    br.address() <= src_address
                        && br.end_address() >= src_end
                        && !br.has_virtual_deps()
                        && !br.may_be_gpu_modified(src_address, size)
                })
                .unwrap_or(false);
        if src_cpu_only {
            let dst_buffer = self.get_buffer(dst_address, size, BufferStage::Copy, false);
            let dst_offset = (dst_address - dst_buffer.address()) as i32;
            dst_buffer.clear_modified(dst_address, size);
            let len = size as usize;
            if len <= 16_384 {
                let mut stack_buf = [0u8; 16_384];
                self.physical_memory
                    .read_bytes(src_address, &mut stack_buf[..len]);
                let data = &stack_buf[..len];
                self.physical_memory.write_untracked(dst_address, data);
                self.renderer
                    .set_buffer_data(dst_buffer.handle(), dst_offset, data);
                dst_buffer.copy_bytes_to_dependant_virtual_buffers(dst_address, data);
            } else {
                let src_data = self.physical_memory.get_span(src_address, len, false);
                self.physical_memory.write_untracked(dst_address, &src_data);
                self.renderer
                    .set_buffer_data(dst_buffer.handle(), dst_offset, &src_data);
                dst_buffer.copy_bytes_to_dependant_virtual_buffers(dst_address, &src_data);
            }
            return;
        }

        let src_buffer = self.get_buffer(src_address, size, BufferStage::Copy, false);
        let dst_buffer = self.get_buffer(dst_address, size, BufferStage::Copy, false);

        let src_offset = (src_address - src_buffer.address()) as i32;
        let dst_offset = (dst_address - dst_buffer.address()) as i32;

        self.renderer.copy_buffer(
            src_buffer.handle(),
            dst_buffer.handle(),
            src_offset,
            dst_offset,
            size as i32,
        );

        // Guest memory does not have what shaders wrote to the source through its address,
        // but nobody knows if they did. The guest only is to wait for that if it is known to
        // read what gets copied there.
        let may_hold_bda_writes = src_buffer.may_hold_bda_writes_for(src_address, size);
        if src_buffer.is_modified(src_address, size)
            || (may_hold_bda_writes && dst_buffer.had_guest_readback())
        {
            dst_buffer.signal_modified(dst_address, size, BufferStage::Copy);
            dst_buffer.copy_to_dependant_virtual_buffers(dst_address, size);
        } else if may_hold_bda_writes {
            let src_data = self
                .physical_memory
                .get_span(src_address, size as usize, false);
            dst_buffer.note_copy_of_bda_writes(dst_address, &src_data);
            dst_buffer.copy_to_dependant_virtual_buffers(dst_address, size);
        } else {
            dst_buffer.clear_modified(dst_address, size);
            // Write source data directly to guest memory for the destination.
            let len = size as usize;
            if len <= 16_384 {
                let mut stack_buf = [0u8; 16_384];
                self.physical_memory
                    .read_bytes(src_address, &mut stack_buf[..len]);
                let data = &stack_buf[..len];
                self.physical_memory.write_untracked(dst_address, data);
                dst_buffer.copy_bytes_to_dependant_virtual_buffers(dst_address, data);
            } else {
                let src_data = self.physical_memory.get_span(src_address, len, false);
                self.physical_memory.write_untracked(dst_address, &src_data);
                dst_buffer.copy_bytes_to_dependant_virtual_buffers(dst_address, &src_data);
            }
        }
    }

    /// GPU-side clear of a GPU virtual address range with a 32-bit pattern.
    ///
    /// Mirrors C# `BufferCache.ClearBuffer(MemoryManager, ulong, ulong, uint)`.
    pub fn clear_buffer_gpu_va(
        &mut self,
        memory_manager: &MemoryManager,
        dst_va: u64,
        size: u64,
        value: u32,
    ) {
        if size == 0 {
            return;
        }
        let range = self.translate_and_create_multi_buffers_physical_only(
            memory_manager,
            dst_va,
            size,
            BufferStage::Copy,
        );
        let fill_bytes = value.to_ne_bytes();

        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            if sub.address() == PTE_UNMAPPED || sub.size() == 0 {
                continue;
            }
            let buf = self.get_buffer(sub.address(), sub.size(), BufferStage::Copy, false);
            let offset = (sub.address() - buf.address()) as i32;
            self.renderer
                .clear_buffer(buf.handle(), offset, sub.size() as i32, value);
            buf.clear_modified(sub.address(), sub.size());

            // Mirror C# `FillTrackedResource(..., ResourceKind.Buffer)` by filling guest RAM
            // using a stack 16 KiB chunk buffer (zero heap allocations for multi-MiB clears).
            const CHUNK_BYTES: usize = 16_384;
            let len = sub.size() as usize;
            let mut stack_buf = [0u8; CHUNK_BYTES];
            let chunk_init = len.min(CHUNK_BYTES);
            if value != 0 {
                for chunk in stack_buf[..chunk_init].chunks_exact_mut(4) {
                    chunk.copy_from_slice(&fill_bytes);
                }
            }
            let mut written = 0usize;
            while written < len {
                let n = (len - written).min(CHUNK_BYTES);
                self.physical_memory
                    .write_untracked(sub.address() + written as u64, &stack_buf[..n]);
                written += n;
            }
            buf.copy_to_dependant_virtual_buffers(sub.address(), sub.size());
        }
    }

    // -----------------------------------------------------------------------
    // Backing change notification
    // -----------------------------------------------------------------------

    /// Notify that a buffer's backing handle changed (rebind required) and
    /// recreate any overlapping multi-range virtual buffers.
    pub fn buffer_backing_changed(&mut self, buffer: &Buffer) {
        self.record_physical_delta(buffer.address(), buffer.end_address());
        self.note_removal();
        self.recreate_multi_range_buffers(buffer.address(), buffer.size());
    }

    /// Number of multi-range virtual buffers currently cached.
    #[must_use]
    pub fn multi_range_buffer_count(&self) -> usize {
        self.multi_range_buffers.count()
    }

    // -----------------------------------------------------------------------
    // Cache pruning
    // -----------------------------------------------------------------------

    /// Queue cache pruning on next access.
    pub const fn queue_prune(&mut self) {
        self.prune_caches = true;
    }

    /// Prune invalid entries from lookup caches.
    fn prune(&mut self) {
        self.dirty_cache.retain(|_, entry| {
            !entry.buffer.is_disposed()
                && entry.unmapped_sequence == entry.buffer.unmapped_sequence()
        });
        self.modified_cache.retain(|_, entry| {
            !entry.buffer.is_disposed()
                && entry.unmapped_sequence == entry.buffer.unmapped_sequence()
        });
        self.prune_caches = false;
    }

    // -----------------------------------------------------------------------
    // Stats
    // -----------------------------------------------------------------------

    /// Number of buffers in the cache.
    pub fn buffer_count(&self) -> usize {
        self.buffers.count()
    }

    /// Returns all cached physical buffers overlapping `[pa, pa + size)`.
    #[must_use]
    pub fn find_physical_buffer_overlaps(&self, pa: u64, size: u64) -> Vec<Arc<Buffer>> {
        self.buffers
            .find_overlaps(pa, size)
            .into_iter()
            .map(BufferRef::into_inner)
            .collect()
    }

    /// Whether any cached physical buffer overlaps `[pa, pa + size)`.
    #[must_use]
    pub fn has_physical_buffer_overlap(&self, pa: u64, size: u64) -> bool {
        if size != 0 {
            let end = pa.saturating_add(size);
            if self
                .mru_buffers
                .iter()
                .flatten()
                .any(|(s, e, _)| pa < *e && end > *s)
            {
                return true;
            }
        }
        self.buffers.with_overlap(pa, size, |_| ()).is_some()
    }

    /// Returns the `[start, end)` physical bounds of a cached physical buffer
    /// overlapping `[pa, pa + size)`, if any.
    #[must_use]
    pub fn lookup_physical_buffer_bounds(&self, pa: u64, size: u64) -> Option<(u64, u64)> {
        if size == 0 {
            return None;
        }
        let end = pa.saturating_add(size);
        for (s, e, _) in self.mru_buffers.iter().flatten() {
            if pa < *e && end > *s {
                return Some((*s, *e));
            }
        }
        self.buffers
            .with_overlap(pa, size, |br| (br.address(), br.end_address()))
    }

    /// Replace the contents of `out` with all cached physical buffers
    /// overlapping `[pa, pa + size)`, in address order.
    pub fn find_physical_buffer_overlaps_into(
        &self,
        pa: u64,
        size: u64,
        out: &mut Vec<Arc<Buffer>>,
    ) {
        out.clear();
        self.append_physical_buffer_overlaps_into(pa, size, out);
    }

    /// Append all cached physical buffers overlapping `[pa, pa + size)` in
    /// address order into `out` without clearing existing entries.
    pub fn append_physical_buffer_overlaps_into(
        &self,
        pa: u64,
        size: u64,
        out: &mut Vec<Arc<Buffer>>,
    ) {
        if size == 0 {
            return;
        }
        let end = pa.saturating_add(size);
        // Because `self.buffers` is non-overlapping, any single MRU buffer that
        // completely contains `[pa, end)` is guaranteed to be the sole overlap.
        for (s, e, buf) in self.mru_buffers.iter().flatten() {
            if *s <= pa && *e >= end {
                out.push(Arc::clone(buf));
                return;
            }
        }
        let mut start = pa;
        let mut found = 0usize;
        while start < end {
            if found >= 2 {
                for br in self.buffers.find_overlaps(start, end - start) {
                    out.push(br.into_inner());
                }
                break;
            }
            let Some(buf) = self
                .buffers
                .with_overlap(start, end - start, |br| Arc::clone(br.inner()))
            else {
                break;
            };
            start = buf.end_address();
            out.push(buf);
            found += 1;
        }
    }

    /// Note that shaders can reach `buf` (a member of this cache) through the
    /// BDA page table, so [`Self::synchronize_bda_buffers`] has to cover it.
    pub fn expose_buffer_to_bda(&self, buf: &Arc<Buffer>) {
        if buf.expose_to_bda(&self.bda_dirty_queue) {
            let exposed_sync = self.context.sync_number();
            let exposed_frame = self.context.frame_number();
            self.bda_newly_exposed
                .lock()
                .push((Arc::downgrade(buf), exposed_sync, exposed_frame));
            self.bda_expose_gen.fetch_add(1, Ordering::Release);
        }
    }

    /// Removes `self.bda_exposed_watches[idx]` via swap-remove while keeping
    /// `bda_unaligned_exposed_count` and `bda_exposure_meta` in sync.
    #[inline]
    fn remove_bda_exposed_watch(&mut self, idx: usize) {
        let removed = self.bda_exposed_watches.swap_remove(idx);
        if removed.unaligned {
            self.bda_unaligned_exposed_count = self.bda_unaligned_exposed_count.saturating_sub(1);
        }
        self.bda_exposure_meta.remove(&removed.key);
    }

    /// Moves buffers queued by `&self` [`Self::expose_buffer_to_bda`] into
    /// `self.bda_exposed_watches` and `self.bda_exposure_meta`.
    ///
    /// Returns `true` if any drained buffer updated an already-present entry
    /// in `self.bda_exposed_watches` rather than appending at the tail.
    fn drain_newly_exposed_bda(&mut self) -> bool {
        let mut pending = {
            let mut guard = self.bda_newly_exposed.lock();
            if guard.is_empty() {
                return false;
            }
            std::mem::take(&mut *guard)
        };
        let mut updated_existing = false;
        #[allow(clippy::iter_with_drain)]
        for (weak, exposed_sync, exposed_frame) in pending.drain(..) {
            let Some(buf) = weak.upgrade() else {
                continue;
            };
            if !buf.is_bda_exposed() {
                continue;
            }
            let key = Arc::as_ptr(&buf) as usize;
            let size = buf.size();
            let is_granular = size > BUFFER_ALIGNMENT_SIZE;
            let unaligned = (buf.address() & BUFFER_ALIGNMENT_MASK) != 0;
            let granular_dirty_gen = buf.granular_dirty_gen();
            let dirty_watch_gen = buf.dirty_watch_gen();
            let force_dirty_gen = buf.force_dirty_gen();
            let existed = self
                .bda_exposure_meta
                .insert(key, (exposed_sync, exposed_frame))
                .is_some();
            if existed {
                if let Some(entry) = self.bda_exposed_watches.iter_mut().find(|e| e.key == key) {
                    if entry.unaligned != unaligned {
                        if unaligned {
                            self.bda_unaligned_exposed_count =
                                self.bda_unaligned_exposed_count.saturating_add(1);
                        } else {
                            self.bda_unaligned_exposed_count =
                                self.bda_unaligned_exposed_count.saturating_sub(1);
                        }
                    }
                    entry.buf = weak;
                    entry.exposed_sync = exposed_sync;
                    entry.exposed_frame = exposed_frame;
                    entry.granular_dirty_gen = granular_dirty_gen;
                    entry.dirty_watch_gen = dirty_watch_gen;
                    entry.force_dirty_gen = force_dirty_gen;
                    entry.is_granular = is_granular;
                    entry.unaligned = unaligned;
                    updated_existing = true;
                    continue;
                }
            }
            if unaligned {
                self.bda_unaligned_exposed_count =
                    self.bda_unaligned_exposed_count.saturating_add(1);
            }
            self.bda_exposed_watches.push(BdaExposedWatch {
                key,
                buf: weak,
                exposed_sync,
                exposed_frame,
                granular_dirty_gen,
                dirty_watch_gen,
                force_dirty_gen,
                is_granular,
                unaligned,
            });
        }
        let mut guard = self.bda_newly_exposed.lock();
        if guard.is_empty() {
            *guard = pending;
        }
        updated_existing
    }

    /// Drops dead or withdrawn entries from `self.bda_exposed_watches` and
    /// `self.bda_exposure_meta`.
    fn compact_bda_exposed_watches(&mut self) {
        let mut idx = 0usize;
        while idx < self.bda_exposed_watches.len() {
            let keep = self.bda_exposed_watches[idx]
                .buf
                .upgrade()
                .is_some_and(|b| b.is_bda_exposed());
            if keep {
                idx += 1;
            } else {
                self.remove_bda_exposed_watch(idx);
            }
        }
    }

    /// O(1) check that global CPU-write, BDA-exposure, and per-queue BDA
    /// dirty/fault generations are unchanged since the last full tracked
    /// search (or all exposed buffers are write-tracked volatile-free with an
    /// empty tracked queue). Pending inline BDA queue entries are always
    /// drained directly by [`Self::synchronize_bda_buffers`].
    #[inline]
    fn are_bda_idle_globals_unchanged(&self) -> bool {
        if !self.bda_idle_snapshot_valid || self.bda_synced_sequence.is_none() {
            return false;
        }
        if self.bda_expose_gen.load(Ordering::Acquire) != self.last_bda_expose_gen
            || self.bda_dirty_queue.dirty_fault_gen() != self.last_bda_fault_gen
        {
            return false;
        }
        if self.bda_snapshot_has_volatile
            && ryujinx_memory::tracking::global_write_fault_gen()
                != self.last_bda_tracking_write_gen
            && !self.bda_dirty_queue.all_tracked_dirty_gens_unchanged()
        {
            return false;
        }
        let cur_cpu_gen = self.context.guest_cpu_write_gen();
        if cur_cpu_gen == 0 {
            return false;
        }
        if cur_cpu_gen == self.last_bda_cpu_write_gen {
            return true;
        }
        // Even when `cur_cpu_gen` bumped (e.g. on `begin_submission`), if zero
        // exposed buffers have volatile pages and `BdaDirtyQueue::tracked` is
        // empty (no write-tracked page faulted since the last search), skip.
        !self.bda_snapshot_has_volatile
            && (!self.bda_dirty_queue.has_tracked()
                || self.bda_dirty_queue.all_tracked_volatile_free_and_clean())
    }

    /// Returns `true` when `sequence_number` advanced with zero per-buffer
    /// `force_dirty` bumps, zero write-tracked page faults across all live
    /// exposed buffers, and either zero guest CPU visibility edges (including
    /// aligned newly exposed buffers drained directly via `bda_dirty_queue.drain()`)
    /// OR every exposed buffer (and `BdaDirtyQueue::tracked`) is volatile-free
    /// and whole-buffer clean.
    fn can_skip_bda_search_cpu_idle(&mut self, sequence_number: i32) -> bool {
        if !self.bda_idle_snapshot_valid || self.bda_synced_sequence.is_none() {
            return false;
        }
        let cur_cpu_gen = self.context.guest_cpu_write_gen();
        if cur_cpu_gen == 0 {
            return false;
        }
        let cpu_gen_same = cur_cpu_gen == self.last_bda_cpu_write_gen;
        let cur_expose_gen = self.bda_expose_gen.load(Ordering::Acquire);
        if cur_expose_gen != self.last_bda_expose_gen {
            if !cpu_gen_same
                || self.bda_dirty_queue.dirty_fault_gen() != self.last_bda_fault_gen
                || self.bda_unaligned_exposed_count != 0
            {
                return false;
            }
            let prev_len = self.bda_exposed_watches.len();
            let updated_existing = self.drain_newly_exposed_bda();
            if self.bda_unaligned_exposed_count != 0 {
                return false;
            }
            // Upload newly exposed dirty buffers immediately via `drain()` so
            // their dirty watchers are armed and `bda_synced_dirty_gen` is
            // stamped before any `all_tracked_dirty_gens_unchanged` check.
            self.bda_dirty_queue.drain();
            let mut any_new_vol_or_dirty = updated_existing;
            for entry in &mut self.bda_exposed_watches[prev_len..] {
                if let Some(buf) = entry.buf.upgrade() {
                    if buf.is_bda_exposed() {
                        entry.granular_dirty_gen = buf.granular_dirty_gen();
                        entry.dirty_watch_gen = buf.dirty_watch_gen();
                        entry.force_dirty_gen = buf.force_dirty_gen();
                        if buf.has_volatile_pages() || !buf.is_whole_buffer_clean_with_refresh() {
                            any_new_vol_or_dirty = true;
                        }
                    }
                }
            }
            if any_new_vol_or_dirty {
                self.bda_snapshot_has_volatile = true;
                self.bda_watch_entries_fresh = false;
            }
            self.last_bda_expose_gen = cur_expose_gen;
        }
        let cur_fault_gen = self.bda_dirty_queue.dirty_fault_gen();
        let cur_tracking_write_gen = ryujinx_memory::tracking::global_write_fault_gen();
        // O(1) lock-free fast path (zero `Weak::upgrade` loop): when `cur_cpu_gen`
        // did not advance, zero write-tracked CPU faults or `force_dirty` bumps
        // occurred on any BDA-exposed buffer in this cache, and no exposed buffer
        // is sub-page unaligned, no exposed buffer can have newly visible writes.
        // When volatile-mixed buffers exist (whose one-shot `dirty_watcher` is
        // unarmed), also check `global_write_fault_gen()` in O(1), falling back
        // ONLY to `bda_dirty_queue.all_tracked_dirty_gens_unchanged()` if an
        // unrelated write fault bumped the global counter.
        if cpu_gen_same
            && cur_fault_gen == self.last_bda_fault_gen
            && self.bda_unaligned_exposed_count == 0
        {
            if !self.bda_snapshot_has_volatile
                || cur_tracking_write_gen == self.last_bda_tracking_write_gen
            {
                return true;
            }
            if self.bda_dirty_queue.all_tracked_dirty_gens_unchanged() {
                self.last_bda_tracking_write_gen = cur_tracking_write_gen;
                return true;
            }
            return false;
        }
        if !self.bda_watch_entries_fresh {
            return false;
        }
        if !cpu_gen_same
            && self.bda_dirty_queue.has_tracked()
            && !self.bda_dirty_queue.all_tracked_volatile_free_and_clean()
        {
            return false;
        }
        let compact_gen = super::buffer::compact_cpu_gen(self.last_bda_cpu_write_gen);
        if compact_gen == 0 {
            return false;
        }
        let mut idx = 0usize;
        while idx < self.bda_exposed_watches.len() {
            let entry = &self.bda_exposed_watches[idx];
            let Some(buf) = entry.buf.upgrade() else {
                self.remove_bda_exposed_watch(idx);
                continue;
            };
            if !buf.is_bda_exposed() {
                self.remove_bda_exposed_watch(idx);
                continue;
            }
            if entry.unaligned
                || buf.dirty_watch_gen() != entry.dirty_watch_gen
                || buf.force_dirty_gen() != entry.force_dirty_gen
            {
                return false;
            }
            if !cpu_gen_same && (buf.has_volatile_pages() || !buf.is_whole_buffer_clean_fast()) {
                return false;
            }
            if entry.is_granular {
                if buf.granular_dirty_gen() != entry.granular_dirty_gen
                    || buf.has_inline_dirty_overlapping(buf.address(), buf.size())
                {
                    return false;
                }
            } else if buf.has_pending_cpu_sync_for_seq(sequence_number)
                && !(cpu_gen_same
                    && buf.is_non_granular_volatile_only()
                    && buf.is_range_volatile_verified_for_cpu_gen(
                        buf.address(),
                        buf.size(),
                        compact_gen,
                    ))
            {
                return false;
            }
            idx += 1;
        }
        if !cpu_gen_same {
            self.last_bda_cpu_write_gen = cur_cpu_gen;
            self.last_bda_fault_gen = cur_fault_gen;
            self.last_bda_tracking_write_gen = cur_tracking_write_gen;
            self.bda_snapshot_has_volatile = false;
        }
        true
    }

    /// Prunes dead `Weak<Buffer>` entries from `self.bda_exposed_watches`
    /// without atomic `Weak::upgrade()` / `Arc::drop()` refcount churn.
    fn prune_dead_bda_exposed_watches(&mut self) {
        let mut idx = 0usize;
        while idx < self.bda_exposed_watches.len() {
            if self.bda_exposed_watches[idx].buf.strong_count() == 0 {
                self.remove_bda_exposed_watch(idx);
                continue;
            }
            idx += 1;
        }
    }

    /// Captures post-sync per-buffer tracked dirty generations after a full
    /// [`BdaDirtyQueue::sync_tracked`] + [`BdaDirtyQueue::drain`] pass so
    /// subsequent GPU-only or volatile-free submission advances can skip
    /// `sync_tracked` safely.
    fn refresh_bda_idle_snapshot(
        &mut self,
        cpu_gen_before: u64,
        expose_before: u64,
        fault_gen_before: u64,
        tracking_write_gen_before: u64,
    ) {
        if cpu_gen_before == 0
            || self.context.guest_cpu_write_gen() != cpu_gen_before
            || self.bda_expose_gen.load(Ordering::Acquire) != expose_before
            || self.bda_dirty_queue.dirty_fault_gen() != fault_gen_before
        {
            self.bda_idle_snapshot_valid = false;
            self.bda_watch_entries_fresh = false;
            self.bda_snapshot_has_volatile = true;
            return;
        }
        let mut any_volatile_or_dirty = self.bda_dirty_queue.has_tracked()
            && !self.bda_dirty_queue.all_tracked_volatile_free_and_clean();
        // On submission-driven searches (`cpu_gen` advanced) where tracked BDA
        // buffers are already known to have volatile/dirty pages, skip the
        // full `bda_exposed_watches` walk while KEEPING `bda_idle_snapshot_valid`
        // armed so subsequent GPU-only sequence advances at the SAME `cur_cpu_gen`
        // skip in O(1) via `last_bda_fault_gen` + `last_bda_tracking_write_gen`
        // instead of re-searching!
        if any_volatile_or_dirty && cpu_gen_before != self.last_bda_cpu_write_gen {
            self.last_bda_cpu_write_gen = cpu_gen_before;
            self.last_bda_expose_gen = expose_before;
            self.last_bda_fault_gen = fault_gen_before;
            self.last_bda_tracking_write_gen = tracking_write_gen_before;
            self.bda_snapshot_has_volatile = true;
            self.bda_idle_snapshot_valid = true;
            self.bda_watch_entries_fresh = false;
            if (self.bda_tracked_search_count & 63) == 0 {
                self.prune_dead_bda_exposed_watches();
            }
            return;
        }
        let mut idx = 0usize;
        while idx < self.bda_exposed_watches.len() {
            if self.bda_exposed_watches[idx].buf.strong_count() == 0 {
                self.remove_bda_exposed_watch(idx);
                continue;
            }
            let Some(buf) = self.bda_exposed_watches[idx].buf.upgrade() else {
                self.remove_bda_exposed_watch(idx);
                continue;
            };
            if !buf.is_bda_exposed() {
                self.remove_bda_exposed_watch(idx);
                continue;
            }
            let entry = &mut self.bda_exposed_watches[idx];
            entry.granular_dirty_gen = buf.granular_dirty_gen();
            entry.dirty_watch_gen = buf.dirty_watch_gen();
            entry.force_dirty_gen = buf.force_dirty_gen();
            if !any_volatile_or_dirty
                && (entry.unaligned
                    || buf.has_volatile_pages()
                    || !buf.is_whole_buffer_clean_with_refresh())
            {
                any_volatile_or_dirty = true;
            }
            idx += 1;
        }
        self.last_bda_cpu_write_gen = cpu_gen_before;
        self.last_bda_expose_gen = expose_before;
        self.last_bda_fault_gen = fault_gen_before;
        self.last_bda_tracking_write_gen = tracking_write_gen_before;
        self.bda_snapshot_has_volatile = any_volatile_or_dirty;
        self.bda_idle_snapshot_valid = true;
        self.bda_watch_entries_fresh = true;
    }

    /// Whether [`Self::synchronize_bda_buffers`] is going to look for tracked CPU
    /// writes, rather than having done so for `sequence_number` already.
    #[must_use]
    pub fn is_bda_search_due(&self, sequence_number: i32) -> bool {
        if self.bda_synced_sequence == Some(sequence_number) {
            self.bda_synced_via_idle_skip && !self.are_bda_idle_globals_unchanged()
        } else {
            true
        }
    }

    /// Whether [`Self::synchronize_bda_buffers`] has any pending work (either
    /// a tracked search for `sequence_number` or freshly dirtied inline spans).
    #[inline]
    #[must_use]
    pub fn has_pending_bda_sync(&self, sequence_number: i32) -> bool {
        self.is_bda_search_due(sequence_number) || self.bda_dirty_queue.has_pending()
    }

    /// Monotonic count of [`Self::synchronize_bda_buffers`] calls on this cache.
    #[inline]
    #[must_use]
    pub const fn bda_sync_count(&self) -> u64 {
        self.bda_sync_count
    }

    /// Number of full [`BdaDirtyQueue::sync_tracked`] searches executed on this cache.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn bda_tracked_search_count(&self) -> u64 {
        self.bda_tracked_search_count
    }

    /// Number of GPU-only sequence advances skipped via the CPU-idle fast path.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn bda_idle_skip_count(&self) -> u64 {
        self.bda_idle_skip_count
    }

    /// Upload guest writes to all BDA-exposed buffers, so that
    /// `PhysicalStorageBuffer64` reads observe up-to-date data.
    ///
    /// Tracked CPU writes are looked for once per `sequence_number`, and only in
    /// buffers that have dirty or volatile pages; within one sequence only the spans
    /// dirtied since the last call are uploaded. When `sequence_number` advances
    /// with zero CPU visibility edges, zero force-dirty bumps, zero newly exposed
    /// buffers, and zero tracked page faults since the last full search, the
    /// search is skipped in O(1) without locking or walking `BdaDirtyQueue::tracked`.
    pub fn synchronize_bda_buffers(&mut self, sequence_number: i32) {
        self.bda_sync_count = self.bda_sync_count.wrapping_add(1);
        if self.is_bda_search_due(sequence_number) {
            if self.can_skip_bda_search_cpu_idle(sequence_number) {
                self.bda_synced_sequence = Some(sequence_number);
                self.bda_synced_via_idle_skip = true;
                self.bda_idle_skip_count = self.bda_idle_skip_count.wrapping_add(1);
            } else {
                self.drain_newly_exposed_bda();
                let cpu_gen_before = self.context.guest_cpu_write_gen();
                let expose_before = self.bda_expose_gen.load(Ordering::Acquire);
                let fault_gen_before = self.bda_dirty_queue.dirty_fault_gen();
                let tracking_write_gen_before = ryujinx_memory::tracking::global_write_fault_gen();
                self.bda_synced_sequence = Some(sequence_number);
                self.bda_synced_via_idle_skip = false;
                self.bda_tracked_search_count = self.bda_tracked_search_count.wrapping_add(1);
                self.bda_dirty_queue.sync_tracked(sequence_number);
                self.bda_dirty_queue.drain();
                self.refresh_bda_idle_snapshot(
                    cpu_gen_before,
                    expose_before,
                    fault_gen_before,
                    tracking_write_gen_before,
                );
                return;
            }
        }
        self.bda_dirty_queue.drain();
    }

    /// Synchronizes CPU-dirty pages across all cached physical buffers (zero
    /// heap allocations when clean) so `PhysicalStorageBuffer64` BDA reads
    /// observe up-to-date data.
    pub fn synchronize_dirty_buffers(&self) {
        let mut dirty: Vec<Arc<Buffer>> = Vec::new();
        self.buffers.for_each(|buf_ref| {
            let buf = buf_ref.inner();
            if buf.has_pending_cpu_sync() {
                dirty.push(Arc::clone(buf));
            }
        });
        for buf in dirty {
            buf.synchronize_memory(buf.address(), buf.size());
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::buffer::tests_support::make_test_deps;

    #[test]
    fn create_single_buffer() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        assert_eq!(cache.buffer_count(), 1);
    }

    #[test]
    fn multi_range_buffer_stitches_non_contiguous_physical_ranges() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        phys.write_untracked(0x1000, &[0xAA, 0xBB, 0xCC, 0xDD]);
        phys.write_untracked(0x5000, &[0x11, 0x22, 0x33, 0x44]);

        let mut cache = BufferCache::new(renderer.clone(), phys, ctx);
        let multi = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x5000, 0x1000),
        ]);

        cache.create_buffer_from_range(&multi, BufferStage::VertexBuffer);
        assert_eq!(cache.multi_range_buffer_count(), 1);

        let stitched = cache.get_buffer_range_from_multi(&multi, BufferStage::VertexBuffer, false);
        assert_ne!(stitched.handle, BufferHandle::NULL);
        assert_eq!(stitched.offset, 0);
        assert_eq!(stitched.size, 0x2000);

        assert_eq!(
            renderer.get_buffer_data(stitched.handle, 0, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD]
        );
        assert_eq!(
            renderer.get_buffer_data(stitched.handle, 0x1000, 4),
            vec![0x11, 0x22, 0x33, 0x44]
        );
    }

    #[test]
    fn merge_overlapping_buffer_with_multi_range_does_not_panic() {
        let (renderer, phys, ctx) = make_test_deps(0x20000);
        phys.write_untracked(0x1000, &[0x11, 0x22, 0x33, 0x44]);
        phys.write_untracked(0x5000, &[0xAA, 0xBB, 0xCC, 0xDD]);

        let mut cache = BufferCache::new(renderer.clone(), phys, ctx);
        let multi = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x5000, 0x1000),
        ]);
        cache.create_buffer_from_range(&multi, BufferStage::VertexBuffer);
        assert_eq!(cache.multi_range_buffer_count(), 1);

        // Merging `[0x1000..0x2000)` into a larger `[0x0000..0x3000)` buffer
        // triggers `recreate_multi_range_buffers`; the merged buffer must be
        // inserted into `self.buffers` BEFORE recreating multi-range views so
        // physical sub-range recreation never collides with `self.buffers.add`.
        cache.create_buffer(0x0000, 0x3000, BufferStage::Compute);
        assert_eq!(cache.multi_range_buffer_count(), 1);

        let stitched = cache.get_buffer_range_from_multi(&multi, BufferStage::VertexBuffer, false);
        assert_ne!(stitched.handle, BufferHandle::NULL);
        assert_eq!(
            renderer.get_buffer_data(stitched.handle, 0, 4),
            vec![0x11, 0x22, 0x33, 0x44]
        );
        assert_eq!(
            renderer.get_buffer_data(stitched.handle, 0x1000, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD]
        );
    }

    #[test]
    fn create_non_overlapping_buffers() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        cache.create_buffer(0x3000, 0x1000, BufferStage::None);
        assert_eq!(cache.buffer_count(), 2);
    }

    #[test]
    fn overlapping_buffers_merge() {
        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        cache.create_buffer(0x1800, 0x1000, BufferStage::None);

        // Should merge into one buffer covering both ranges.
        assert_eq!(cache.buffer_count(), 1);
    }

    #[test]
    fn contained_buffer_no_merge() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x2000, BufferStage::None);
        // This range is fully contained.
        cache.create_buffer(0x1000, 0x1000, BufferStage::None);

        assert_eq!(cache.buffer_count(), 1);
    }

    #[test]
    fn get_buffer_after_create() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        let buf = cache.get_buffer(0x1000, 0x1000, BufferStage::None, false);
        assert_eq!(buf.address(), 0x1000);
    }

    #[test]
    fn force_dirty_caches() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        cache.force_dirty(0x1000, 0x100);

        // Second call should use cache.
        cache.force_dirty(0x1000, 0x100);
    }

    #[test]
    fn check_modified_returns_false_initially() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        let (modified, _addr) = cache.check_modified(0x1000, 0x100);
        assert!(!modified);
    }

    #[test]
    fn check_modified_after_signal() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);

        // Signal modified via get_buffer with write=true.
        let _buf = cache.get_buffer(0x1000, 0x100, BufferStage::Compute, true);

        let (modified, _addr) = cache.check_modified(0x1000, 0x100);
        assert!(modified);
    }

    #[test]
    fn copy_buffer_gpu_side() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        cache.create_buffer(0x3000, 0x1000, BufferStage::None);

        cache.copy_buffer(0x1000, 0x3000, 0x100);
    }

    #[test]
    fn memory_unmapped_handler() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        cache.memory_unmapped_handler(0x1000, 0x1000);
    }

    #[test]
    fn prune_caches() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        cache.force_dirty(0x1000, 0x100);

        cache.queue_prune();
        // Next force_dirty triggers prune.
        cache.force_dirty(0x1000, 0x100);
    }

    #[test]
    fn buffer_backing_changed_callback() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let called_clone = called.clone();
        cache.set_buffers_modified_callback(Box::new(move || {
            called_clone.store(true, std::sync::atomic::Ordering::Relaxed);
        }));

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        let buf = cache.get_buffer(0x1000, 0x1000, BufferStage::None, false);
        cache.buffer_backing_changed(&buf);

        assert!(called.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn multiple_overlaps_merge_into_one() {
        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        cache.create_buffer(0x3000, 0x1000, BufferStage::None);
        cache.create_buffer(0x5000, 0x1000, BufferStage::None);

        assert_eq!(cache.buffer_count(), 3);
        let gen_before = cache.generation();

        // Create a buffer spanning all three.
        cache.create_buffer(0x1000, 0x5000, BufferStage::None);

        assert_eq!(cache.buffer_count(), 1);
        assert!(
            cache.generation() > gen_before,
            "buffer merge must bump generation so BufferManagers rebind"
        );
    }

    #[test]
    fn removal_generation_only_advances_once_existing_buffers_are_affected() {
        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mut cache = BufferCache::new(renderer, phys, ctx);
        let calls = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&calls);
        cache.set_buffers_modified_callback(Box::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        }));
        // Channels are told about it every time, and never without a reason.
        let removals = |cache: &BufferCache| {
            assert_eq!(calls.load(Ordering::Relaxed), cache.removal_generation());
            cache.removal_generation()
        };

        // Only the BDA page table has to know about new or already covered ranges.
        let cursor = cache.physical_delta_cursor();
        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        cache.create_buffer(0x3000, 0x1000, BufferStage::None);
        cache.create_buffer_with_alignment(
            0x10000,
            0x10000,
            BufferStage::None,
            SPARSE_BUFFER_ALIGNMENT_SIZE,
        );
        cache.create_buffer(0x1000, 0x100, BufferStage::None);
        assert_eq!(cache.buffer_count(), 3);
        assert_eq!(cache.physical_delta_cursor(), cursor + 3);
        assert_eq!(removals(&cache), 0);

        cache.create_buffer(0x1000, 0x3000, BufferStage::None);
        assert_eq!(cache.buffer_count(), 2);
        assert_eq!(removals(&cache), 1);

        let merged = cache.find_buffer_arc(0x1000, 0x3000).unwrap();
        cache.buffer_backing_changed(&merged);
        assert_eq!(removals(&cache), 2);

        // Same for virtual buffers: first a new one, then another that replaces it.
        let mut parts = vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x3000, 0x1000),
        ];
        cache.create_buffer_from_range(&MultiRange::new(parts.clone()), BufferStage::None);
        assert_eq!(cache.multi_range_buffer_count(), 1);
        assert_eq!(removals(&cache), 2);
        parts.push(MemoryRange::new(0x6000, 0x1000));
        cache.create_buffer_from_range(&MultiRange::new(parts), BufferStage::None);
        assert_eq!(cache.multi_range_buffer_count(), 1);
        assert_eq!(removals(&cache), 3);

        cache.evict_multi_range_buffers_for(u64::MAX);
        assert_eq!(cache.multi_range_buffer_count(), 0);
        assert_eq!(removals(&cache), 4);
        cache.evict_multi_range_buffers_for(u64::MAX);
        assert_eq!(removals(&cache), 4, "nothing left to evict");
    }

    #[test]
    fn physical_deltas_cover_every_buffer_change() {
        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mut cache = BufferCache::new(renderer, phys, ctx);
        let mut deltas = Vec::new();

        let start = cache.physical_delta_cursor();
        cache.create_buffer(0x8000, 0x1000, BufferStage::None);
        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        assert!(cache.physical_deltas_since(start, &mut deltas));
        assert_eq!(deltas, vec![(0x1000, 0x2000), (0x8000, 0x9000)]);

        // Already covered ranges change nothing.
        let cursor = cache.physical_delta_cursor();
        cache.create_buffer(0x1000, 0x100, BufferStage::None);
        assert!(cache.physical_deltas_since(cursor, &mut deltas));
        assert_eq!(deltas, []);

        // A merge reports the merged range, including the replaced buffers.
        cache.create_buffer(0x0000, 0x9000, BufferStage::None);
        assert_eq!(cache.buffer_count(), 1);
        assert!(cache.physical_deltas_since(cursor, &mut deltas));
        assert_eq!(deltas, vec![(0x0000, 0x9000)]);

        // A cursor older than the remembered disjoint changes is rejected.
        for i in 0..=MAX_PHYSICAL_DELTAS {
            let base = (i as u64 + 0x10) * 0x2000;
            cache.record_physical_delta(base, base + 0x1000);
        }
        assert!(!cache.physical_deltas_since(start, &mut deltas));
        assert_eq!(deltas, []);
    }

    #[test]
    fn find_physical_buffer_overlaps_into_matches_allocating_lookup() {
        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mut cache = BufferCache::new(renderer, phys, ctx);
        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        cache.create_buffer(0x2000, 0x1000, BufferStage::None);
        cache.create_buffer(0x6000, 0x2000, BufferStage::None);

        let mut found = Vec::new();
        for (pa, size) in [
            (0x0, 0x1000),
            (0x1800, 0x1000),
            (0x3000, 0x3000),
            (0x0, 0x10000),
        ] {
            cache.find_physical_buffer_overlaps_into(pa, size, &mut found);
            let expected = cache.find_physical_buffer_overlaps(pa, size);
            assert_eq!(found.len(), expected.len());
            assert!(found.iter().zip(&expected).all(|(a, b)| Arc::ptr_eq(a, b)));
            assert_eq!(
                cache.has_physical_buffer_overlap(pa, size),
                !expected.is_empty()
            );
        }
    }

    #[test]
    fn bda_sync_covers_only_exposed_live_buffers() {
        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mut cache = BufferCache::new(Arc::clone(&renderer), Arc::clone(&phys), ctx);
        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        cache.create_buffer(0x4000, 0x1000, BufferStage::None);
        let exposed = cache.find_buffer_arc(0x1000, 0x1000).unwrap();
        let hidden = cache.find_buffer_arc(0x4000, 0x1000).unwrap();
        phys.write_untracked(0x1000, &[0x11; 4]);
        phys.write_untracked(0x4000, &[0x22; 4]);

        cache.expose_buffer_to_bda(&exposed);
        cache.synchronize_bda_buffers(0);
        assert_eq!(
            renderer.get_buffer_data(exposed.handle(), 0, 4),
            vec![0x11; 4]
        );
        assert_eq!(renderer.get_buffer_data(hidden.handle(), 0, 4), vec![0; 4]);

        // Inline updates are picked up within the same sequence.
        phys.write_untracked(0x1000, &[0x33; 4]);
        cache.force_dirty(0x1000, 4);
        cache.synchronize_bda_buffers(0);
        assert_eq!(
            renderer.get_buffer_data(exposed.handle(), 0, 4),
            vec![0x33; 4]
        );

        // Merging withdraws the replaced buffer.
        cache.create_buffer(0x0000, 0x3000, BufferStage::None);
        assert!(!exposed.is_bda_exposed());
        phys.write_untracked(0x1000, &[0x44; 4]);
        exposed.force_dirty(0x1000, 4);
        cache.synchronize_bda_buffers(1);
        assert_eq!(cache.bda_dirty_queue.tracked_len(), 0);
        assert!(exposed.has_dirty(), "left alone");
    }

    #[test]
    fn synchronize_buffer_range_no_crash() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        cache.synchronize_buffer_range(0x1000, 0x100);
    }

    #[test]
    fn force_dirty_gpu_va_marks_overlapping_cached_buffer_dirty() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mm = crate::memory::MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(0x1000, 0x8000_0000, 0x4000, crate::memory::PteKind::Pitch);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        cache.create_buffer(0x1000, 0x2000, BufferStage::None);
        cache.synchronize_buffer_range(0x1000, 0x2000);
        // Dirty via GPU VA translation (0x8000_0400 -> PA 0x1400) and verify sync stays clean.
        cache.force_dirty_gpu_va(&mm, 0x8000_0400, 0x100);
        cache.synchronize_buffer_range(0x1000, 0x2000);
        assert_eq!(cache.buffer_count(), 1);
    }

    #[test]
    fn force_dirty_by_physical_address_and_by_gpu_va_do_not_alias() {
        // The GPU VA of the second buffer is the physical address of the first one.
        const FIRST: u64 = 0x1000;
        const SECOND: u64 = 0x8000;

        for physical_first in [false, true] {
            let (renderer, phys, ctx) = make_test_deps(0x10000);
            let mm = crate::memory::MemoryManager::new(Box::new(Arc::clone(&phys)));
            mm.map(SECOND, FIRST, 0x1000, crate::memory::PteKind::Pitch);
            let mut cache = BufferCache::new(renderer, phys, ctx);
            for address in [FIRST, SECOND] {
                cache.create_buffer(address, 0x1000, BufferStage::None);
                cache.synchronize_buffer_range(address, 0x1000);
            }
            let is_pending = |cache: &BufferCache, address| {
                cache
                    .find_buffer_arc(address, 0x1000)
                    .is_some_and(|buffer| buffer.has_pending_cpu_sync())
            };
            assert!(!is_pending(&cache, FIRST) && !is_pending(&cache, SECOND));

            if physical_first {
                cache.force_dirty(FIRST, 0x100);
                assert!(is_pending(&cache, FIRST) && !is_pending(&cache, SECOND));
                cache.force_dirty_gpu_va(&mm, FIRST, 0x100);
            } else {
                cache.force_dirty_gpu_va(&mm, FIRST, 0x100);
                assert!(!is_pending(&cache, FIRST) && is_pending(&cache, SECOND));
                cache.force_dirty(FIRST, 0x100);
            }
            assert!(is_pending(&cache, FIRST) && is_pending(&cache, SECOND));
        }
    }

    /// Presents frames whenever the test says so.
    struct FrameCtx {
        frame: Arc<AtomicU64>,
        low_vram: bool,
    }

    impl BufferContextOps for FrameCtx {
        fn sync_number(&self) -> u64 {
            1
        }
        fn sequence_number(&self) -> i32 {
            1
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
            self.frame.load(Ordering::Relaxed)
        }
        fn is_low_vram_host(&self) -> bool {
            self.low_vram
        }
    }

    /// Cache for 1 MiB of memory together with its frame number, which starts at 1.
    fn make_cache_with_frames(low_vram: bool) -> (BufferCache, Arc<AtomicU64>) {
        let (renderer, phys, _) = make_test_deps(0x10_0000);
        let frame = Arc::new(AtomicU64::new(1));
        let ctx = Arc::new(FrameCtx {
            frame: Arc::clone(&frame),
            low_vram,
        });
        (BufferCache::new(renderer, phys, ctx), frame)
    }

    #[test]
    fn idle_large_physical_buffer_evicted_when_over_budget_and_recreated_on_use() {
        let (mut cache, frame) = make_cache_with_frames(true);

        // Two 64 KiB physical buffers created at frame 1.
        cache.create_buffer(0x10000, 0x10000, BufferStage::None);
        cache.create_buffer(0x30000, 0x10000, BufferStage::None);
        assert_eq!(cache.buffer_count(), 2);

        // Advance to frame 200 and touch only the second buffer so the first is idle.
        frame.store(200, Ordering::Relaxed);
        let _ = cache.find_buffer_arc(0x30000, 0x10000).unwrap();

        let gen_before = cache.generation();
        assert_eq!(cache.removal_generation(), 0);
        let evicted = cache.evict_idle_physical_buffers_with_limits(0x10000, 100, 0x10000, false);
        assert_eq!(evicted, 1, "only the idle physical buffer must be evicted");
        assert_eq!(cache.buffer_count(), 1);
        assert!(cache.find_buffer_arc(0x10000, 0x10000).is_none());
        assert!(cache.find_buffer_arc(0x30000, 0x10000).is_some());
        assert!(
            cache.generation() > gen_before,
            "physical buffer eviction must bump generation so channels rebind"
        );
        assert_eq!(cache.removal_generation(), 1);

        // Re-creating the evicted range succeeds cleanly.
        cache.create_buffer(0x10000, 0x10000, BufferStage::None);
        assert_eq!(cache.buffer_count(), 2);
        assert_eq!(cache.removal_generation(), 1);
    }

    #[test]
    fn evict_idle_reclaims_bound_and_bda_buffers_and_bumps_removal_gen() {
        use crate::memory::buffer::{
            BOUND_KIND_IB, BOUND_KIND_SSBO, BOUND_KIND_UBO, BOUND_KIND_VB,
        };

        const SIZE: u64 = 0x10000;
        const BDA: u64 = 0x50000;
        const TBO: u64 = 0x60000;

        let (mut cache, frame) = make_cache_with_frames(true);
        let kinds = [
            BOUND_KIND_VB,
            BOUND_KIND_IB,
            BOUND_KIND_UBO,
            BOUND_KIND_SSBO,
        ];
        let mut idle = Vec::new();
        for (address, kind) in (SIZE..).step_by(SIZE as usize).zip(kinds) {
            cache.create_buffer(address, SIZE, BufferStage::None);
            let buf = cache.find_buffer_arc(address, SIZE).unwrap();
            buf.mark_bound_kind(kind);
            // Remembered by address, which must not keep it alive.
            assert!(cache.force_dirty(address, 4));
            idle.push(Arc::downgrade(&buf));
        }
        cache.create_buffer(BDA, SIZE, BufferStage::None);
        let exposed = cache.find_buffer_arc(BDA, SIZE).unwrap();
        cache.expose_buffer_to_bda(&exposed);
        idle.push(Arc::downgrade(&exposed));
        drop(exposed);
        cache.create_buffer(TBO, SIZE, BufferStage::None);
        let range = MultiRange::single(TBO, SIZE);
        let texels = cache.get_buffer_range_for_tbo(&range, BufferStage::Fragment, false);
        assert_eq!(
            texels,
            cache.get_buffer_range_from_multi(&range, BufferStage::Fragment, false)
        );

        frame.store(200, Ordering::Relaxed);
        let cursor = cache.physical_delta_cursor();
        assert_eq!(cache.bda_dirty_queue.tracked_len(), 1);
        assert_eq!(
            cache.evict_idle_physical_buffers_with_limits(0, 100, SIZE, false),
            5
        );
        assert_eq!(cache.buffer_count(), 1);
        assert!(cache.has_physical_buffer_overlap(TBO, SIZE));
        assert!(idle.iter().all(|buf| buf.strong_count() == 0));
        assert_eq!(cache.physical_total_bytes, SIZE);

        assert_eq!(cache.removal_generation(), 1);
        assert_eq!(cache.eviction_generation(), 1);
        assert_eq!(cache.bda_dirty_queue.tracked_len(), 0);
        let mut changed = Vec::new();
        assert!(cache.physical_deltas_since(cursor, &mut changed));
        assert_eq!(changed, [(SIZE, TBO)]);
        assert!(!cache.force_dirty(SIZE, 4));

        // There is nothing left to evict, so nothing changes.
        assert_eq!(
            cache.evict_idle_physical_buffers_with_limits(0, 100, SIZE, false),
            0
        );
        assert_eq!(cache.removal_generation(), 1);
        assert_eq!(cache.eviction_generation(), 1);
    }

    #[test]
    fn pass2_eviction_reclaims_retired_withdrawn_unmodified_bda_buffer_and_preserves_modified() {
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

        // More than what is compared at once if the CPU can read it directly.
        const SIZE: u64 = 0x6_0000;
        const CLEAN: u64 = SIZE;
        const UNMODIFIED: u64 = SIZE * 3;
        const MODIFIED: u64 = SIZE * 4;
        const EXPOSED: u64 = SIZE * 5;

        let (_, phys, _) = make_test_deps(0x24_0000);
        let renderer = Arc::new(MockRendererOps::new());
        let ctx = Arc::new(MockContextOps::new());
        ctx.frame_number.store(1, Ordering::Relaxed);
        ctx.sync_number.store(5, Ordering::Relaxed);
        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx.clone());
        for (address, size) in [
            (CLEAN, SIZE * 2),
            (UNMODIFIED, SIZE),
            (MODIFIED, SIZE),
            (EXPOSED, SIZE),
        ] {
            phys.write_untracked(address, &vec![0xA5; size as usize]);
            cache.create_buffer(address, size, BufferStage::None);
            cache.synchronize_buffer_range(address, size);
        }
        let find = |cache: &BufferCache, address| {
            cache
                .find_physical_buffer_overlaps(address, SIZE)
                .into_iter()
                .next()
        };
        // All but one are within reach of a shader that writes to just one of them.
        let written: Vec<_> = [UNMODIFIED, MODIFIED, EXPOSED]
            .into_iter()
            .map(|address| find(&cache, address).unwrap())
            .collect();
        for buf in &written {
            cache.expose_buffer_to_bda(buf);
        }
        ctx.bda_write_epoch.store(1, Ordering::Relaxed);
        let modified = Arc::clone(&written[1]);
        renderer.set_buffer_data(modified.handle(), SIZE as i32 - 1, &[0x5A]);
        written[0].withdraw_from_bda();
        written[1].withdraw_from_bda();
        drop(written);

        let sweep = |cache: &mut BufferCache, frame, budget| {
            ctx.frame_number.store(frame, Ordering::Relaxed);
            let reads = renderer.get_data_calls.load(Ordering::Relaxed);
            let evicted = cache.evict_idle_physical_buffers_with_limits(budget, 100, SIZE, false);
            let reads = renderer.get_data_calls.load(Ordering::Relaxed) - reads;
            (evicted, reads)
        };
        // Nothing has to be compared if it is enough to evict the others.
        renderer.current_sync.store(5, Ordering::Relaxed);
        assert_eq!(sweep(&mut cache, 200, SIZE * 4), (1, 0));
        assert!(find(&cache, CLEAN).is_none());

        // The GPU may still be writing to them, or it is not known.
        for completed_sync in [0, 4] {
            renderer
                .current_sync
                .store(completed_sync, Ordering::Relaxed);
            assert_eq!(sweep(&mut cache, 200, 0), (0, 0));
        }
        assert_eq!(cache.eviction_generation(), 1);

        renderer.current_sync.store(5, Ordering::Relaxed);
        assert_eq!(sweep(&mut cache, 200, 0), (1, 2));
        assert!(find(&cache, UNMODIFIED).is_none());
        assert_eq!(cache.eviction_generation(), 2);
        assert_eq!(cache.physical_total_bytes, SIZE * 2);
        assert!(find(&cache, EXPOSED).unwrap().is_bda_exposed());
        assert!(Arc::ptr_eq(&find(&cache, MODIFIED).unwrap(), &modified));
        assert_eq!(
            renderer.get_buffer_data(modified.handle(), SIZE as i32 - 2, 2),
            [0xA5, 0x5A]
        );

        // Compared again only if anyone used it since.
        assert_eq!(sweep(&mut cache, 300, 0), (0, 0));
        assert!(cache.find_buffer_arc(MODIFIED, SIZE).is_some());
        assert_eq!(sweep(&mut cache, 500, 0), (0, 1));
        phys.write_untracked(MODIFIED + SIZE - 1, &[0x5A]);
        assert_eq!(sweep(&mut cache, 500, 0), (0, 0));
        assert!(cache.find_buffer_arc(MODIFIED, SIZE).is_some());
        assert_eq!(sweep(&mut cache, 700, 0), (1, 1));
        assert!(find(&cache, MODIFIED).is_none());
        assert_eq!(cache.buffer_count(), 1);
    }

    #[test]
    fn idle_gpu_written_buffers_are_evicted_once_guest_memory_has_it_all() {
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

        const SIZE: u64 = 0x1_0000;
        const FLUSHED: u64 = SIZE;
        const MODIFIED: u64 = SIZE * 2;
        const UNMAPPED: u64 = SIZE * 3;

        let (_, phys, _) = make_test_deps(0x10_0000);
        let renderer = Arc::new(MockRendererOps::new());
        let ctx = Arc::new(MockContextOps::new());
        ctx.frame_number.store(1, Ordering::Relaxed);
        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx.clone());
        let written = vec![0x5A; SIZE as usize];
        for address in [FLUSHED, MODIFIED, UNMAPPED] {
            cache.create_buffer(address, SIZE, BufferStage::None);
            let buf = cache.get_buffer(address, SIZE, BufferStage::Compute, true);
            renderer.set_buffer_data(buf.handle(), 0, &written);
        }
        ctx.run_sync_actions();
        cache.flush_range(FLUSHED, SIZE);
        cache.memory_unmapped_handler(UNMAPPED, SIZE);
        assert!(!cache.is_range_modified(FLUSHED, SIZE));
        assert!(cache.is_range_modified(MODIFIED, SIZE));
        assert!(!cache.is_range_modified(UNMAPPED, SIZE));

        let sweep = |cache: &mut BufferCache, frame| {
            ctx.frame_number.store(frame, Ordering::Relaxed);
            cache.evict_idle_physical_buffers_with_limits(0, 100, SIZE, true)
        };
        assert_eq!(sweep(&mut cache, 100), 0, "used recently");
        // The guest lacks what the GPU wrote to the other two.
        renderer.current_sync.store(1, Ordering::Relaxed);
        assert_eq!(sweep(&mut cache, 200), 1);
        assert!(!cache.has_physical_buffer_overlap(FLUSHED, SIZE));
        assert_eq!(cache.physical_total_bytes, SIZE * 2);

        // Nothing is lost.
        cache.create_buffer(FLUSHED, SIZE, BufferStage::None);
        let buf = cache.get_buffer(FLUSHED, SIZE, BufferStage::None, false);
        assert_eq!(
            renderer.get_buffer_data(buf.handle(), 0, SIZE as i32),
            written
        );
        drop(buf);

        cache.flush_range(MODIFIED, SIZE);
        phys.write_untracked(UNMAPPED, &written);
        for address in [FLUSHED, MODIFIED, UNMAPPED] {
            let _ = cache.find_buffer_arc(address, SIZE);
        }
        assert_eq!(sweep(&mut cache, 400), 3);
        assert_eq!(cache.buffer_count(), 0);
    }

    #[test]
    fn raw_writes_are_visible_to_whoever_relies_on_guest_memory() {
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

        const SRC: u64 = 0x1_0000;
        const DST: u64 = 0x3_0000;
        const SIZE: u64 = 0x2000;

        let (_, phys, _) = make_test_deps(0x10_0000);
        let renderer = Arc::new(MockRendererOps::new());
        let ctx = Arc::new(MockContextOps::new());
        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx.clone());
        for address in [SRC, DST] {
            cache.create_buffer(address, SIZE, BufferStage::None);
            cache.synchronize_buffer_range(address, SIZE);
        }
        let host = |cache: &BufferCache, address| {
            let buf = cache.find_physical_buffer_overlaps(address, 1).pop();
            renderer.get_buffer_data(buf.unwrap().handle(), 0, 1)[0]
        };
        let guest = |address| phys.get_span(address, 1, false)[0];

        // Without any such shader, guest memory is used right away.
        phys.write_untracked(SRC, &[1]);
        cache.copy_buffer(SRC, DST, SIZE);
        assert!(renderer.copy_log.lock().unwrap().is_empty());
        assert_eq!((host(&cache, DST), guest(DST)), (1, 1));

        // Neither the modified ranges nor guest memory have this.
        let src = cache.find_buffer_arc(SRC, SIZE).unwrap();
        cache.expose_buffer_to_bda(&src);
        ctx.bda_write_epoch.fetch_add(1, Ordering::Release);
        renderer.set_buffer_data(src.handle(), 0, &[2; SIZE as usize]);
        assert!(!cache.is_range_modified(SRC, SIZE));
        assert!(cache.may_range_be_modified(SRC, SIZE));
        // Across the end of the buffer as well.
        assert!(cache.may_range_be_modified(SRC + SIZE - 4, 8));
        assert!(!cache.may_range_be_modified(SRC + SIZE, 8));
        assert!(!cache.may_range_be_modified(DST, SIZE));
        let (range, _) = cache
            .resolve_modified_indirect_buffer(SRC + 0x10, 0x10)
            .unwrap();
        assert_eq!((range.handle, range.offset), (src.handle(), 0x10));
        assert!(cache.resolve_modified_indirect_buffer(DST, 0x10).is_none());

        cache.copy_buffer(SRC, DST, SIZE);
        assert_eq!(renderer.copy_log.lock().unwrap().len(), 1);
        assert_eq!((host(&cache, DST), guest(DST)), (2, 1));
        assert!(cache.may_range_be_modified(DST, SIZE));
        cache.flush_range(DST, SIZE);
        assert_eq!(guest(DST), 2);
        assert!(!cache.may_range_be_modified(DST, SIZE));

        // Others than the GPU thread do not know if such a shader is running.
        ctx.is_gpu_thread.store(false, Ordering::Relaxed);
        cache.flush_range(SRC, 0x1000);
        assert_eq!(guest(SRC), 1);
        ctx.is_gpu_thread.store(true, Ordering::Relaxed);
        cache.flush_range(SRC, 0x1000);
        assert_eq!(guest(SRC), 2);
        assert!(!cache.may_range_be_modified(SRC, 0x1000));
        assert!(cache.may_range_be_modified(SRC, SIZE));
        cache.flush_range(SRC, SIZE);

        // All of it is in guest memory, which can be used again until the next one.
        cache.copy_buffer(SRC, DST, SIZE);
        assert!(!cache.may_range_be_modified(DST, SIZE));
        assert_eq!((host(&cache, DST), guest(DST)), (2, 2));
        ctx.bda_write_epoch.fetch_add(1, Ordering::Release);
        assert!(cache.may_range_be_modified(SRC, 4));
    }

    /// Buffers of [`CopyFixture::SIZE`] bytes, each of which is synchronized.
    struct CopyFixture {
        cache: BufferCache,
        renderer: Arc<crate::memory::buffer::tests_support::MockRendererOps>,
        phys: Arc<PhysicalMemory>,
        ctx: Arc<crate::memory::buffer::tests_support::MockContextOps>,
    }

    impl CopyFixture {
        const SIZE: u64 = 0x4000;

        fn new(addresses: &[u64]) -> Self {
            use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

            let (_, phys, _) = make_test_deps(0x10_0000);
            let renderer = Arc::new(MockRendererOps::new());
            let ctx = Arc::new(MockContextOps::new());
            let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx.clone());
            for &address in addresses {
                cache.create_buffer(address, Self::SIZE, BufferStage::None);
                cache.synchronize_buffer_range(address, Self::SIZE);
            }
            Self {
                cache,
                renderer,
                phys,
                ctx,
            }
        }

        fn buffer(&self, address: u64) -> Arc<Buffer> {
            self.cache.find_buffer_arc(address, Self::SIZE).unwrap()
        }

        fn host(&self, address: u64, offset: u64) -> u8 {
            let buf = self.buffer(address);
            self.renderer
                .get_buffer_data(buf.handle(), offset as i32, 1)[0]
        }

        fn guest(&self, address: u64) -> u8 {
            self.phys.get_span(address, 1, false)[0]
        }

        fn guest_write(&self, address: u64, data: &[u8]) {
            self.phys.cpu_memory().signal_memory_tracking(
                address,
                data.len() as u64,
                true,
                false,
                None,
            );
            self.phys.write_untracked(address, data);
            self.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        }

        /// A shader fills the buffer through its address, if there is a value, and may have
        /// written to it otherwise.
        fn dispatch(&self, address: u64, value: Option<u8>) {
            self.ctx.bda_write_epoch.fetch_add(1, Ordering::Release);
            if let Some(value) = value {
                let buf = self.buffer(address);
                let data = [value; Self::SIZE as usize];
                self.renderer.set_buffer_data(buf.handle(), 0, &data);
            }
        }

        /// Returns whether that was done on the GPU.
        fn copy(&mut self, from: u64, to: u64, size: u64) -> bool {
            let before = self.renderer.copy_log.lock().unwrap().len();
            self.cache.copy_buffer(from, to, size);
            self.renderer.copy_log.lock().unwrap().len() != before
        }
    }

    #[test]
    fn copies_of_guest_writes_to_exposed_buffers_stay_on_the_cpu() {
        const SRC: u64 = 0x1_0000;
        const DST: u64 = 0x3_0000;
        const NEXT: u64 = 0x5_0000;
        let mut f = CopyFixture::new(&[SRC, DST, NEXT]);

        // No shader wrote to anything while it was exposed.
        f.dispatch(SRC, None);
        f.cache.expose_buffer_to_bda(&f.buffer(SRC));
        f.guest_write(SRC, &[1; 0x1000]);
        assert!(!f.copy(SRC, DST, 0x1000));
        assert_eq!((f.host(DST, 0), f.guest(DST)), (1, 1));

        // The guest wrote after all of those that may have, as it does to what it uploads.
        for value in 2..5 {
            f.dispatch(SRC, None);
            assert!(f.cache.may_range_be_modified(SRC, 0x1000));
            f.guest_write(SRC, &[value; 0x1000]);
            assert!(!f.copy(SRC, DST, 0x1000));
            assert!(!f.copy(SRC + 0x10, DST + 0x1000, 0xC), "a part of it");
            assert_eq!((f.host(DST, 0), f.guest(DST)), (value, value));
            assert_eq!((f.host(DST, 0x1000), f.guest(DST + 0x1000)), (value, value));

            // There is nothing to wait for in the destination, nor in copies of it.
            assert!(!f.cache.may_range_be_modified(DST, CopyFixture::SIZE));
            assert!(!f.copy(DST, NEXT, CopyFixture::SIZE));
            assert!(!f.cache.may_range_be_modified(NEXT, CopyFixture::SIZE));
            assert_eq!(f.host(NEXT, 0), value);
        }

        // Not for the page next to it, though.
        assert!(f.copy(SRC, DST, 0x1001));
    }

    #[test]
    fn possible_raw_writes_get_to_copies_without_making_them_modified() {
        const SRC: u64 = 0x1_0000;
        const DST: u64 = 0x3_0000;
        const NEXT: u64 = 0x5_0000;
        const CLEAN: u64 = 0x7_0000;
        const SIZE: u64 = CopyFixture::SIZE;
        let mut f = CopyFixture::new(&[SRC, DST, NEXT, CLEAN]);
        f.cache.expose_buffer_to_bda(&f.buffer(SRC));
        f.guest_write(CLEAN, &[9; SIZE as usize]);

        for value in 1..4 {
            // From one to the next, none of which guest memory has.
            f.dispatch(SRC, Some(value));
            for (from, to) in [(SRC, DST), (DST, NEXT)] {
                assert!(f.copy(from, to, 0x100));
                assert_eq!(f.host(to, 0), value);
                assert_ne!(f.guest(to), value);
                assert!(f.cache.may_range_be_modified(to, 0x100));
                assert!(!f.cache.is_range_modified(to, SIZE));
                // What was not copied has no part in that.
                assert!(!f.cache.may_range_be_modified(to + 0x100, SIZE - 0x100));
            }
            assert!(!f.copy(DST + 0x100, NEXT + 0x100, 0x100));

            // The guest does not get to see it by other means than a flush.
            f.cache.flush_range(NEXT, 0x100);
            assert_eq!(f.guest(NEXT), value);
            assert!(!f.cache.may_range_be_modified(NEXT, SIZE));

            // Copies of other things do away with it.
            assert!(!f.copy(CLEAN, DST, 0x100));
            assert!(!f.cache.may_range_be_modified(DST, SIZE));
            assert!(!f.copy(DST, NEXT, 0x100));
            assert_eq!((f.host(NEXT, 0), f.guest(NEXT)), (9, 9));
        }

        // The GPU certainly wrote to this one.
        f.buffer(SRC)
            .signal_modified(SRC, 0x100, BufferStage::Compute);
        assert!(f.copy(SRC, DST, 0x100));
        assert!(f.cache.is_range_modified(DST, 0x100));
        assert!(!f.cache.is_range_modified(DST + 0x100, SIZE - 0x100));
    }

    #[test]
    fn possible_raw_writes_are_flushed_where_the_guest_reads_them_back() {
        use crate::memory::buffer::tests_support::note_guest_readback;

        const SRC: u64 = 0x1_0000;
        const DST: u64 = 0x3_0000;
        let mut f = CopyFixture::new(&[SRC, DST]);
        f.cache.expose_buffer_to_bda(&f.buffer(SRC));
        note_guest_readback(&f.buffer(DST));
        f.dispatch(SRC, Some(1));
        assert!(f.copy(SRC, DST, 0x100));
        assert!(f.cache.is_range_modified(DST, 0x100));

        // But not if they were replaced before that.
        f.guest_write(SRC, &[2; 0x1000]);
        assert!(!f.copy(SRC, DST, 0x100));
        assert!(!f.cache.may_range_be_modified(DST, 0x100));
        assert_eq!((f.host(DST, 0), f.guest(DST)), (2, 2));
    }

    #[test]
    fn severe_eviction_reclaims_unmodified_exposed_idle_buffers() {
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

        const SIZE: u64 = 0x1_0000;
        const UNMODIFIED: [u64; 2] = [SIZE, SIZE * 2];
        const MODIFIED: u64 = SIZE * 3;
        const USED: u64 = SIZE * 4;
        const PENDING: u64 = SIZE * 5;

        let (_, phys, _) = make_test_deps(0x10_0000);
        let renderer = Arc::new(MockRendererOps::new());
        let ctx = Arc::new(MockContextOps::new());
        ctx.frame_number.store(1, Ordering::Relaxed);
        ctx.sync_number.store(5, Ordering::Relaxed);
        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx.clone());
        let find = |cache: &BufferCache, address| {
            let mut found = cache.find_physical_buffer_overlaps(address, SIZE);
            found.pop()
        };
        for address in [UNMODIFIED[0], UNMODIFIED[1], MODIFIED, USED, PENDING] {
            phys.write_untracked(address, &vec![0xA5; SIZE as usize]);
            cache.create_buffer(address, SIZE, BufferStage::None);
            cache.synchronize_buffer_range(address, SIZE);
            cache.expose_buffer_to_bda(&find(&cache, address).unwrap());
        }
        cache.synchronize_bda_buffers(0);
        // A shader could have written to any of them, but only did so to one. The sync that
        // is part of was not even created yet.
        ctx.bda_write_epoch.store(1, Ordering::Relaxed);
        ctx.last_bda_write_sync.store(5, Ordering::Relaxed);
        let modified = find(&cache, MODIFIED).unwrap();
        renderer.set_buffer_data(modified.handle(), SIZE as i32 - 1, &[0x5A]);
        phys.write_tracked_resource(PENDING, &[0x5A]);

        let waits = || std::mem::take(&mut *renderer.waits.lock().unwrap());
        let sweep = |cache: &mut BufferCache, frame, includes_exposed| {
            ctx.frame_number.store(frame, Ordering::Relaxed);
            find(cache, USED).unwrap().touch_used_frame(frame);
            cache.evict_idle_physical_buffers_with_limits(0, 100, SIZE, includes_exposed)
        };
        // Not without pressure, if there is no telling what the GPU is done with,
        // or while BDA writes have not retired yet (deferred without blocking GPU-FE).
        renderer.current_sync.store(4, Ordering::Relaxed);
        assert_eq!(sweep(&mut cache, 200, false), 0);
        renderer.current_sync.store(0, Ordering::Relaxed);
        assert_eq!(sweep(&mut cache, 200, true), 0);
        assert_eq!(renderer.get_data_calls.load(Ordering::Relaxed), 0);
        renderer.current_sync.store(4, Ordering::Relaxed);
        assert_eq!(sweep(&mut cache, 200, true), 0);
        assert_eq!(renderer.get_data_calls.load(Ordering::Relaxed), 0);
        assert_eq!(waits(), [] as [u64; 0]);
        assert_eq!(cache.eviction_generation(), 0);

        // Once the GPU retires the BDA write sync, eviction proceeds immediately on
        // the next frame with zero blocking `wait_sync` calls.
        renderer.current_sync.store(5, Ordering::Relaxed);
        let handles = UNMODIFIED.map(|address| find(&cache, address).unwrap().handle());
        let tracked = cache.bda_dirty_queue.tracked_len();
        assert_eq!(sweep(&mut cache, 201, true), 2);
        assert_eq!(waits(), [] as [u64; 0], "non-blocking exposed eviction");
        assert_eq!(cache.eviction_generation(), 1);
        assert_eq!(cache.physical_total_bytes, SIZE * 3);
        assert!(cache.bda_dirty_queue.tracked_len() <= tracked);
        for (address, handle) in UNMODIFIED.into_iter().zip(handles) {
            assert!(find(&cache, address).is_none());
            let buffers = renderer.buffers.lock().unwrap();
            assert!(!buffers.iter().any(|(other, _)| *other == handle));
        }
        for address in [MODIFIED, USED, PENDING] {
            assert!(find(&cache, address).unwrap().is_bda_exposed());
        }
        assert_eq!(
            renderer.get_buffer_data(modified.handle(), SIZE as i32 - 2, 2),
            [0xA5, 0x5A]
        );

        // Cooldown gates immediate re-sweeps; what the guest wrote has to be uploaded first.
        assert_eq!(sweep(&mut cache, 230, true), 0);
        assert_eq!(sweep(&mut cache, 260, true), 0);
        cache.synchronize_bda_buffers(1);
        assert_eq!(sweep(&mut cache, 400, true), 1);
        assert_eq!(waits(), [] as [u64; 0]);
        assert!(find(&cache, PENDING).is_none());
        assert_eq!(cache.buffer_count(), 2);
    }

    /// The GPU has to copy what is compared unless the CPU can read it directly, which this
    /// waits for in the middle of a frame.
    #[test]
    fn exposed_eviction_compares_little_if_the_gpu_has_to_copy_it() {
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

        const MIB: u64 = 1024 * 1024;

        // Sizes in MiB, and which of the buffers are evicted with how many reads.
        for (all_host_visible, sizes, evicted, reads) in [
            (false, [4, 4, 4], vec![0, 1], 2),
            // Those that do not fit are left out in favor of others that do.
            (false, [6, 3, 2], vec![0, 2], 3),
            (false, [9, 8, 1], vec![1], 2),
            (true, [9, 8, 1], vec![0, 1, 2], 18),
        ] {
            let (_, phys, _) = make_test_deps(24 * MIB as usize);
            let renderer = Arc::new(MockRendererOps::new());
            renderer
                .all_host_visible
                .store(all_host_visible, Ordering::Relaxed);
            let ctx = Arc::new(MockContextOps::new());
            ctx.backend_managed.store(true, Ordering::Relaxed);
            ctx.frame_number.store(1, Ordering::Relaxed);
            renderer.current_sync.store(1, Ordering::Relaxed);
            let mut cache = BufferCache::new(renderer.clone(), phys, ctx.clone());
            let mut address = 0;
            let addresses = sizes.map(|size| {
                // Not next to each other, and the first ones were not used for longer.
                address += MIB;
                let start = address;
                cache.create_buffer(start, size * MIB, BufferStage::None);
                cache.synchronize_buffer_range(start, size * MIB);
                let buf = cache.find_buffer_arc(start, size * MIB).unwrap();
                cache.expose_buffer_to_bda(&buf);
                ctx.frame_number.fetch_add(1, Ordering::Relaxed);
                address += size * MIB;
                start
            });
            cache.synchronize_bda_buffers(0);

            // A shader could have written to any of them.
            ctx.bda_write_epoch.store(1, Ordering::Relaxed);
            ctx.frame_number.store(200, Ordering::Relaxed);
            let count = cache.evict_idle_physical_buffers_with_limits(0, 100, MIB, true);
            assert_eq!(count, evicted.len(), "{sizes:?}");
            let is_gone = |&index: &usize| !cache.has_physical_buffer_overlap(addresses[index], 1);
            let gone: Vec<usize> = (0..sizes.len()).filter(is_gone).collect();
            assert_eq!(gone, evicted, "{sizes:?}");
            assert_eq!(renderer.get_data_calls.load(Ordering::Relaxed), reads);
        }
    }

    #[test]
    fn low_vram_hosts_evict_smaller_and_less_idle_buffers_when_far_over_budget() {
        const SIZE: u64 = MIN_EVICTABLE_PHYSICAL_BUFFER_BYTES_SEVERE;
        const LOW: u64 = MAX_PHYSICAL_BUFFER_BYTES_LOW_VRAM;
        const HIGH: u64 = MAX_PHYSICAL_BUFFER_BYTES;

        let is_evicted = |low_vram, idle_frames, total_bytes| {
            let (mut cache, frame) = make_cache_with_frames(low_vram);
            cache.create_buffer(SIZE, SIZE, BufferStage::None);
            frame.fetch_add(idle_frames, Ordering::Relaxed);
            cache.physical_total_bytes = total_bytes;
            cache.without_evictions(BufferCache::evict_idle_physical_buffers);
            assert_eq!(cache.buffer_count(), 1);
            cache.evict_idle_physical_buffers();
            cache.buffer_count() == 0
        };
        let severe = LOW / 2 * 3 + 1;
        assert!(is_evicted(true, 60, severe));
        assert!(!is_evicted(true, 59, severe));
        assert!(!is_evicted(true, 1000, severe - 1));
        assert!(!is_evicted(false, 1000, HIGH / 2 * 3 + 1));
    }

    #[test]
    fn copy_buffer_skips_cpu_shortcut_on_partial_src_coverage_or_overlap() {
        let (renderer, phys, ctx) = make_test_deps(0x10_0000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(0x10000, 0x8000_0000, 0x2000, crate::memory::PteKind::Pitch);
        mm.map(0x20000, 0x8001_0000, 0x2000, crate::memory::PteKind::Pitch);

        let mut cache = BufferCache::new(Arc::clone(&renderer), Arc::clone(&phys), ctx);

        // Buffer A [0x10000..0x11000) is clean (CPU-only), while adjacent
        // Buffer B [0x11000..0x12000) has GPU-only modified bytes (`DE AD BE EF`)
        // that are NOT mirrored back to guest RAM yet.
        cache.create_buffer(0x10000, 0x1000, BufferStage::None);
        cache.create_buffer(0x11000, 0x1000, BufferStage::None);
        let buf_b = cache.find_buffer_arc(0x11000, 0x1000).unwrap();
        renderer.set_buffer_data(buf_b.handle(), 0, &[0xDE, 0xAD, 0xBE, 0xEF]);
        buf_b.signal_modified(0x11000, 0x1000, BufferStage::Compute);

        // Copying [0x10000..0x12000) spans both A and B: must NOT take the
        // CPU-only shortcut (must merge & GPU-copy so `DE AD BE EF` lands in dst
        // and dst is marked GPU-modified).
        cache.copy_buffer_gpu_va(&mm, 0x8000_0000, 0x8001_0000, 0x2000);
        let dst = cache.find_buffer_arc(0x20000, 0x2000).unwrap();
        assert!(
            dst.is_modified(0x20000, 0x2000),
            "dst must be marked GPU-modified when src spans a GPU-modified buffer"
        );
        let dst_offset = (0x21000 - dst.address()) as i32;
        assert_eq!(
            renderer.get_buffer_data(dst.handle(), dst_offset, 4),
            vec![0xDE, 0xAD, 0xBE, 0xEF],
            "GPU-modified tail of partial-coverage copy must survive intact"
        );

        // Overlapping src/dst within a clean buffer: seed [0x30000..0x30004)
        // on CPU, copy [0x30000..0x31000) -> [0x30800..0x31800) and verify
        // bytes copy cleanly via the GPU path without panicking or corrupting.
        phys.write_untracked(0x30000, &[0x11, 0x22, 0x33, 0x44]);
        cache.create_buffer(0x30000, 0x2000, BufferStage::None);
        cache.synchronize_buffer_range(0x30000, 0x2000);
        cache.copy_buffer(0x30000, 0x30800, 0x1000);
        let ov = cache.find_buffer_arc(0x30000, 0x2000).unwrap();
        assert_eq!(
            renderer.get_buffer_data(ov.handle(), 0x800, 4),
            vec![0x11, 0x22, 0x33, 0x44]
        );
    }

    #[test]
    fn get_buffer_range_multi_cached_syncs_only_dirty_subranges_and_bumps_gen_on_subsume() {
        let (renderer, phys, ctx) = make_test_deps(0x20000);
        phys.write_untracked(0x1000, &[0x11, 0x22, 0x33, 0x44]);
        phys.write_untracked(0x5000, &[0xAA, 0xBB, 0xCC, 0xDD]);
        phys.write_untracked(0x9000, &[0x55, 0x66, 0x77, 0x88]);

        let mut cache = BufferCache::new(Arc::clone(&renderer), Arc::clone(&phys), ctx);
        let small = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x5000, 0x1000),
        ]);
        cache.create_buffer_from_range(&small, BufferStage::Fragment);

        let cur_seq = cache.sequence_number();
        let (range1, mrb1) = cache
            .get_buffer_range_multi_cached(&small, BufferStage::Fragment, false, 0, cur_seq)
            .expect("cached multi-range buffer should exist");
        assert_eq!(range1.handle, mrb1.handle());
        assert_eq!(
            renderer.get_buffer_data(range1.handle, 0, 4),
            vec![0x11, 0x22, 0x33, 0x44]
        );
        assert_eq!(
            renderer.get_buffer_data(range1.handle, 0x1000, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD]
        );

        // Second check at the same sequence reports every sub-range already synced.
        assert!(cache.synchronize_multi_range_for_seq(&small, cur_seq, 0));

        // Force-dirtying sub-range 1 marks it needing sync and propagates the update.
        phys.write_untracked(0x5000, &[0xFE, 0xED, 0xFA, 0xCE]);
        cache.force_dirty(0x5000, 4);
        assert!(!cache.synchronize_multi_range_for_seq(&small, cur_seq, 0));
        assert_eq!(
            renderer.get_buffer_data(range1.handle, 0x1000, 4),
            vec![0xFE, 0xED, 0xFA, 0xCE]
        );
        assert!(cache.synchronize_multi_range_for_seq(&small, cur_seq, 0));

        // Subsuming `small` inside a larger MultiRange disposes `mrb1` and MUST
        // bump `cache.generation()` so per-slot caches never retain a deleted handle.
        let gen_before = cache.generation();
        let large = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x5000, 0x1000),
            MemoryRange::new(0x9000, 0x1000),
        ]);
        cache.create_buffer_from_range(&large, BufferStage::Fragment);
        assert!(
            cache.generation() > gen_before,
            "subsuming a MultiRangeBuffer must bump cache generation"
        );
        let (range2, mrb2) = cache
            .get_buffer_range_multi_cached(&small, BufferStage::Fragment, false, 0, cur_seq)
            .expect("subsuming multi-range buffer should cover small range");
        assert!(!Arc::ptr_eq(&mrb1, &mrb2));
        assert_ne!(range2.handle, range1.handle);
        assert_eq!(
            renderer.get_buffer_data(range2.handle, range2.offset + 0x1000, 4),
            vec![0xFE, 0xED, 0xFA, 0xCE]
        );
    }

    #[test]
    fn force_dirty_gpu_va_does_not_create_phantom_buffers_for_uncached_ranges() {
        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mm = crate::memory::MemoryManager::new(Box::new(Arc::clone(&phys)));
        // Single-page and multi-page contiguous + non-contiguous mapped ranges.
        mm.map(0x1000, 0x8000_0000, 0x4000, crate::memory::PteKind::Pitch);
        mm.map(0x8000, 0x9000_0000, 0x1000, crate::memory::PteKind::Pitch);
        mm.map(0xA000, 0x9000_1000, 0x1000, crate::memory::PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, phys, ctx);
        assert_eq!(cache.buffer_count(), 0);
        assert_eq!(cache.multi_range_buffer_count(), 0);

        // Single-page, multi-page contiguous, and multi-page non-contiguous
        // `force_dirty_gpu_va` calls on uncached (e.g. texture) memory must
        // create ZERO buffers or multi-range buffers.
        cache.force_dirty_gpu_va(&mm, 0x8000_0100, 0x100);
        cache.force_dirty_gpu_va(&mm, 0x8000_0000, 0x4000);
        cache.force_dirty_gpu_va(&mm, 0x9000_0000, 0x2000);
        assert_eq!(cache.buffer_count(), 0);
        assert_eq!(cache.multi_range_buffer_count(), 0);

        // Pre-existing overlapping buffers must still be dirtied without
        // creating any extra buffers for the uncached portions of the VA span.
        cache.create_buffer(0x2000, 0x1000, BufferStage::None);
        cache.synchronize_buffer_range(0x2000, 0x1000);
        let existing = cache
            .find_buffer_arc(0x2000, 0x1000)
            .expect("existing buffer");
        assert!(!existing.has_pending_cpu_sync());

        cache.force_dirty_gpu_va(&mm, 0x8000_0000, 0x4000);
        assert!(existing.has_pending_cpu_sync());
        assert_eq!(cache.buffer_count(), 1);
        assert_eq!(cache.multi_range_buffer_count(), 0);
    }

    #[test]
    fn struct_gen_4m_buckets_isolate_pushbuffer_from_sibling_64m_allocations() {
        const FOUR_MIB: u64 = 4 * 1024 * 1024;
        let (renderer, phys, ctx) = make_test_deps((4 * FOUR_MIB) as usize);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        let pb_pa = 0x0001_0000_u64; // 4 MiB bucket 0, 64 MiB bucket 0
        let sib_pa = FOUR_MIB + 0x2000; // 4 MiB bucket 1, SAME 64 MiB bucket 0
        let far_pa = 3 * FOUR_MIB + 0x1000; // 4 MiB bucket 3, SAME 64 MiB bucket 0

        let pb_4m_before = cache.struct_gen_for_4m_bucket(pb_pa);
        let pb_64m_before = cache.struct_gen_for_64m_bucket(pb_pa);
        let sib_4m_before = cache.struct_gen_for_4m_bucket(sib_pa);
        let b2_4m_before = cache.struct_gen_for_4m_bucket(2 * FOUR_MIB);
        let far_4m_before = cache.struct_gen_for_4m_bucket(far_pa);

        // Creating a dynamic buffer in 4 MiB bucket 1 bumps the shared 64 MiB
        // bucket and 4 MiB bucket 1, but leaves bucket 0 (pushbuffer) untouched.
        cache.create_buffer(sib_pa, 0x4000, BufferStage::None);
        assert_ne!(cache.struct_gen_for_64m_bucket(pb_pa), pb_64m_before);
        assert_eq!(cache.struct_gen_for_4m_bucket(pb_pa), pb_4m_before);
        assert_ne!(cache.struct_gen_for_4m_bucket(sib_pa), sib_4m_before);
        assert_eq!(cache.struct_gen_for_4m_bucket(2 * FOUR_MIB), b2_4m_before);

        // A buffer straddling the 8 MiB boundary (buckets 1 and 2) bumps both
        // buckets 1 and 2 while still isolating buckets 0 and 3.
        let sib_4m_mid = cache.struct_gen_for_4m_bucket(sib_pa);
        cache.create_buffer(2 * FOUR_MIB - 0x1000, 0x2000, BufferStage::None);
        assert_eq!(cache.struct_gen_for_4m_bucket(pb_pa), pb_4m_before);
        assert_ne!(cache.struct_gen_for_4m_bucket(sib_pa), sib_4m_mid);
        assert_ne!(cache.struct_gen_for_4m_bucket(2 * FOUR_MIB), b2_4m_before);
        assert_eq!(cache.struct_gen_for_4m_bucket(far_pa), far_4m_before);

        // Evicting buffers bumps their 4 MiB buckets while keeping bucket 0 untouched.
        let b2_before_evict = cache.struct_gen_for_4m_bucket(2 * FOUR_MIB);
        assert!(cache.evict_all_physical_buffers() >= 2);
        assert_eq!(cache.struct_gen_for_4m_bucket(pb_pa), pb_4m_before);
        assert_ne!(
            cache.struct_gen_for_4m_bucket(2 * FOUR_MIB),
            b2_before_evict
        );
    }

    #[test]
    fn force_dirty_ubo_inline_gpu_va_notes_dma_write_only_when_uncached() {
        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mm = crate::memory::MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(0x1000, 0x8000_0000, 0x2000, crate::memory::PteKind::Pitch);
        mm.map(0x5000, 0x9000_0000, 0x1000, crate::memory::PteKind::Pitch);
        mm.map(0x7000, 0x9000_1000, 0x1000, crate::memory::PteKind::Pitch);

        let mut cache = BufferCache::new(renderer, phys, ctx);

        // General `force_dirty_gpu_va` (used by 2D blits) must NOT trigger
        // `note_dma_write()` on uncached pages.
        assert!(!cache.force_dirty_gpu_va_with(
            &mm,
            0x8000_0100,
            0x100,
            Buffer::force_dirty,
            false,
        ));
        assert!(!cache.force_dirty_gpu_va_with(
            &mm,
            0x8000_0000,
            0x2000,
            Buffer::force_dirty,
            false,
        ));
        assert!(!cache.force_dirty_gpu_va_with(
            &mm,
            0x9000_0000,
            0x2000,
            Buffer::force_dirty,
            false,
        ));

        // `force_dirty_ubo_inline_gpu_va` MUST call `note_dma_write()` (bumping
        // `global_force_dirty_gen()`) for uncached single-page, multi-page
        // contiguous, and multi-page non-contiguous ranges without creating
        // phantom buffers.
        for (va, sz) in [
            (0x8000_0100_u64, 0x100_u64),
            (0x8000_0000_u64, 0x2000_u64),
            (0x9000_0000_u64, 0x2000_u64),
        ] {
            let gen_before = crate::memory::buffer::global_force_dirty_gen();
            cache.force_dirty_ubo_inline_gpu_va(&mm, va, sz);
            assert!(
                crate::memory::buffer::global_force_dirty_gen() > gen_before,
                "uncached inline UBO write at {va:#x}+{sz:#x} must advance global_force_dirty_gen"
            );
        }
        assert_eq!(cache.buffer_count(), 0);

        // Once a buffer caches the page, inline force-dirty marks the buffer
        // dirty directly and does not take the uncached `note_dma_write()` path.
        cache.create_buffer(0x1000, 0x1000, BufferStage::None);
        cache.synchronize_buffer_range(0x1000, 0x1000);
        let buf = cache.find_buffer_arc(0x1000, 0x1000).expect("buffer");
        assert!(!buf.has_pending_cpu_sync());
        assert!(!cache.force_dirty_gpu_va_with(
            &mm,
            0x8000_0100,
            0x100,
            Buffer::force_dirty_ubo_inline,
            true,
        ));
        assert!(buf.has_pending_cpu_sync());
    }

    #[test]
    fn create_and_get_buffer_arc_returns_covering_buffer_across_create_hit_and_merge() {
        let (renderer, phys, ctx) = make_test_deps(0x40000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        // Fresh creation returns covering buffer.
        let b1 = cache.create_and_get_buffer_arc(0x1200, 0x400, BufferStage::IndexBuffer);
        assert!(b1.fully_contains(0x1200, 0x400));
        assert_eq!(b1.address(), 0x1000);
        assert_eq!(b1.size(), 0x1000);

        // Repeated MRU hit returns the exact same `Arc<Buffer>`.
        let b1_mru = cache.create_and_get_buffer_arc(0x1400, 0x200, BufferStage::IndexBuffer);
        assert!(Arc::ptr_eq(&b1, &b1_mru));

        // Clearing MRU still returns the same `Arc<Buffer>` from the range list.
        cache.clear_mru_buffers();
        let b1_list = cache.create_and_get_buffer_arc(0x1000, 0x1000, BufferStage::IndexBuffer);
        assert!(Arc::ptr_eq(&b1, &b1_list));

        // Overlapping merge returns the newly merged covering buffer.
        let merged = cache.create_and_get_buffer_arc(0x1800, 0x1800, BufferStage::IndexBuffer);
        assert!(!Arc::ptr_eq(&b1, &merged));
        assert!(merged.fully_contains(0x1000, 0x2000));
    }

    #[test]
    fn speculative_growth_stops_before_adjacent_existing_buffer() {
        // 12 MiB mapped arena covering large (>= 4 MiB), GPU-write/BDA-exposed,
        // and small clean adjacent buffers.
        let (renderer, phys, ctx) = make_test_deps(12 * 1024 * 1024);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        // 1) Adjacent LARGE (>= 4 MiB) buffer:
        // Buffer A: `[0x10_0000, 0x20_0000)` (1 MiB -> speculative `extra = 512 KiB`,
        // uncapped `target_end = 0x28_0000`).
        // Buffer B: `[0x24_0000, 0x64_0000)` (4 MiB, `>= MAX_DYNAMIC_GROWTH_SIZE`).
        cache.create_buffer(0x10_0000, 0x10_0000, BufferStage::None);
        let buf_b =
            cache.create_and_get_buffer_arc(0x24_0000, MAX_DYNAMIC_GROWTH_SIZE, BufferStage::None);
        assert_eq!(cache.buffer_count(), 2);

        // Append 4 KiB past the tail of Buffer A (`[0x1F_F000, 0x20_1000)`):
        // speculative growth must clamp at large Buffer B's start (`0x24_0000`)
        // and NEVER swallow Buffer B into a mega-buffer.
        let grown = cache.create_and_get_buffer_arc(0x1F_F000, 0x2000, BufferStage::None);
        assert_eq!(grown.address(), 0x10_0000);
        assert_eq!(grown.end_address(), 0x24_0000);
        assert_eq!(cache.buffer_count(), 2);
        let buf_b_after = cache
            .find_buffer_arc(0x24_0000, MAX_DYNAMIC_GROWTH_SIZE)
            .expect("adjacent large buffer B preserved");
        assert!(Arc::ptr_eq(&buf_b, &buf_b_after));

        // 2) Small clean buffer FOLLOWED by a small GPU-written buffer inside
        //    the speculative growth window: the small clean buffer coalesces
        //    while growth still stops before the GPU-written buffer.
        cache.create_buffer(0x70_0000, 0x10_0000, BufferStage::None);
        cache.create_buffer(0x82_0000, 0x4000, BufferStage::None);
        let buf_d = cache.create_and_get_buffer_arc(0x84_0000, 0x1_0000, BufferStage::Compute);
        buf_d.signal_modified(0x84_0000, 0x1000, BufferStage::Compute);
        let grown_c = cache.create_and_get_buffer_arc(0x7F_F000, 0x2000, BufferStage::None);
        assert_eq!(grown_c.address(), 0x70_0000);
        assert_eq!(grown_c.end_address(), 0x84_0000);
        let buf_d_after = cache
            .find_buffer_arc(0x84_0000, 0x1_0000)
            .expect("adjacent GPU-written buffer D preserved");
        assert!(Arc::ptr_eq(&buf_d, &buf_d_after));

        // 3) Small BDA-exposed buffer starting right at `end_address` (zero gap):
        //    speculative growth stops at `end_address` without touching it.
        cache.create_buffer(0x88_0000, 0x8_0000, BufferStage::None);
        let buf_f = cache.create_and_get_buffer_arc(0x90_1000, 0x1_0000, BufferStage::None);
        cache.expose_buffer_to_bda(&buf_f);
        let grown_e = cache.create_and_get_buffer_arc(0x8F_F000, 0x2000, BufferStage::None);
        assert_eq!(grown_e.address(), 0x88_0000);
        assert_eq!(grown_e.end_address(), 0x90_1000);
        let buf_f_after = cache
            .find_buffer_arc(0x90_1000, 0x1_0000)
            .expect("immediately adjacent BDA-exposed buffer F preserved");
        assert!(Arc::ptr_eq(&buf_f, &buf_f_after));

        // 4) Small clean adjacent buffer (`< 4 MiB`, non-BDA/non-readback/non-GPU-write):
        //    speculative growth coalesces smoothly without O(N^2) fragmentation.
        cache.create_buffer(0xA0_0000, 0x10_0000, BufferStage::None);
        cache.create_buffer(0xB4_0000, 0x1_0000, BufferStage::None);
        let count_before_coalesce = cache.buffer_count();
        let grown_g = cache.create_and_get_buffer_arc(0xAF_F000, 0x2000, BufferStage::None);
        assert_eq!(grown_g.address(), 0xA0_0000);
        assert_eq!(grown_g.end_address(), 0xB8_0000);
        assert_eq!(cache.buffer_count(), count_before_coalesce - 1);
        let coalesced_h = cache
            .find_buffer_arc(0xB4_0000, 0x1_0000)
            .expect("small clean buffer H coalesced into grown G");
        assert!(Arc::ptr_eq(&grown_g, &coalesced_h));
    }

    #[test]
    fn stitched_mrb_rewires_in_place_and_clamps_speculative_growth() {
        let (renderer, phys, ctx) = make_test_deps(4 * 1024 * 1024);
        phys.write_untracked(0x1_0000, &[0x11, 0x22, 0x33, 0x44]);
        phys.write_untracked(0x8_0000, &[0xAA, 0xBB, 0xCC, 0xDD]);

        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx);
        let multi = MultiRange::new(vec![
            MemoryRange::new(0x1_0000, 0x2000),
            MemoryRange::new(0x8_0000, 0x2000),
        ]);
        cache.create_buffer_from_range(&multi, BufferStage::VertexBuffer);
        assert_eq!(cache.multi_range_buffer_count(), 1);
        let before = cache.get_buffer_range_from_multi(&multi, BufferStage::VertexBuffer, false);
        let orig_handle = before.handle;
        assert_ne!(orig_handle, BufferHandle::NULL);

        // Mutate the first sub-range in guest RAM, then merge `[0x1_0000..0x1_2000)`
        // into `[0x0_F000..0x1_3000)`: stitched MRB must re-wire in-place on
        // the EXACT same host `BufferHandle` without touching the second sub-range.
        phys.write_untracked(0x1_0000, &[0x55, 0x66, 0x77, 0x88]);
        cache.create_buffer(0x0_F000, 0x4000, BufferStage::Compute);
        assert_eq!(cache.multi_range_buffer_count(), 1);

        let after = cache.get_buffer_range_from_multi(&multi, BufferStage::VertexBuffer, false);
        assert_eq!(
            after.handle, orig_handle,
            "non-sparse stitched MRB must keep its existing host handle across physical merges"
        );
        assert_eq!(
            renderer.get_buffer_data(orig_handle, 0, 4),
            vec![0x55, 0x66, 0x77, 0x88]
        );
        assert_eq!(
            renderer.get_buffer_data(orig_handle, 0x2000, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD]
        );

        // Future writes to the newly merged physical buffer must propagate into
        // the re-wired stitched MRB.
        phys.write_untracked(0x1_0000, &[0x9A, 0x9B, 0x9C, 0x9D]);
        cache.force_dirty(0x1_0000, 4);
        cache.synchronize_buffer_range(0x1_0000, 4);
        assert_eq!(
            renderer.get_buffer_data(orig_handle, 0, 4),
            vec![0x9A, 0x9B, 0x9C, 0x9D]
        );

        // Speculative growth of a streaming buffer must clamp before an adjacent
        // physical buffer that backs a `MultiRangeBuffer` (`has_virtual_dependencies()`).
        cache.create_buffer(0x10_0000, 0x10_0000, BufferStage::None);
        let mrb_neighbor_range = MultiRange::new(vec![
            MemoryRange::new(0x24_0000, 0x2000),
            MemoryRange::new(0x30_0000, 0x2000),
        ]);
        cache.create_buffer_from_range(&mrb_neighbor_range, BufferStage::VertexBuffer);
        let mrb_phys = cache
            .find_buffer_arc(0x24_0000, 0x2000)
            .expect("MRB-backing physical buffer");
        assert!(mrb_phys.has_virtual_dependencies());

        let grown = cache.create_and_get_buffer_arc(0x1F_F000, 0x2000, BufferStage::None);
        assert_eq!(grown.address(), 0x10_0000);
        assert_eq!(grown.end_address(), 0x24_0000);
        let mrb_phys_after = cache
            .find_buffer_arc(0x24_0000, 0x2000)
            .expect("MRB-backing neighbor must not be swallowed");
        assert!(Arc::ptr_eq(&mrb_phys, &mrb_phys_after));
    }

    #[test]
    fn bda_cpu_idle_skip_avoids_search_on_gpu_only_sequence_advance_and_runs_on_changes() {
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

        let (_, phys, _) = make_test_deps(0x40000);
        let renderer = Arc::new(MockRendererOps::new());
        let ctx = Arc::new(MockContextOps::new());
        ctx.guest_cpu_write_gen.store(1, Ordering::Release);
        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx.clone());

        // Granular (16 KiB) + non-granular (4 KiB) BDA-exposed buffers.
        cache.create_buffer(0x10000, 0x4000, BufferStage::None);
        cache.create_buffer(0x20000, 0x1000, BufferStage::None);
        let granular = cache.find_buffer_arc(0x10000, 0x4000).unwrap();
        let small = cache.find_buffer_arc(0x20000, 0x1000).unwrap();
        phys.write_untracked(0x10000, &[0x11; 4]);
        phys.write_untracked(0x20000, &[0x22; 4]);
        cache.expose_buffer_to_bda(&granular);
        cache.expose_buffer_to_bda(&small);

        // Initial search at seq=0 runs `sync_tracked`.
        cache.synchronize_bda_buffers(0);
        assert_eq!(cache.bda_tracked_search_count(), 1);
        assert_eq!(cache.bda_idle_skip_count(), 0);
        assert_eq!(
            renderer.get_buffer_data(granular.handle(), 0, 4),
            vec![0x11; 4]
        );
        assert_eq!(
            renderer.get_buffer_data(small.handle(), 0, 4),
            vec![0x22; 4]
        );

        // GPU-only sequence advances (zero CPU write gen bump, zero faults,
        // zero force-dirty on exposed buffers, zero new exposures) skip
        // `sync_tracked` in O(1) even when an unexposed buffer is forced dirty.
        cache.create_buffer(0x38000, 0x1000, BufferStage::None);
        cache.force_dirty(0x38000, 4);
        for seq in 1..=3 {
            cache.synchronize_bda_buffers(seq);
        }
        assert_eq!(cache.bda_tracked_search_count(), 1);
        assert_eq!(cache.bda_idle_skip_count(), 3);
        assert!(!cache.is_bda_search_due(3));

        // A tracked guest CPU write fault (`precise = false`) on a write-tracked
        // page MUST disable the skip and upload the written bytes even when
        // `guest_cpu_write_gen` did not bump.
        ctx.sequence_number.store(4, Ordering::Relaxed);
        phys.cpu_memory()
            .signal_memory_tracking(0x11000, 4, true, false, None);
        phys.write_untracked(0x11000, &[0xAA, 0xBB, 0xCC, 0xDD]);
        cache.synchronize_bda_buffers(4);
        assert_eq!(cache.bda_tracked_search_count(), 2);
        assert_eq!(
            renderer.get_buffer_data(granular.handle(), 0x1000, 4),
            vec![0xAA, 0xBB, 0xCC, 0xDD]
        );

        // Another GPU-only sequence advance skips again cleanly.
        cache.synchronize_bda_buffers(5);
        assert_eq!(cache.bda_tracked_search_count(), 2);
        assert_eq!(cache.bda_idle_skip_count(), 4);

        // When every exposed buffer is volatile-free and clean (no tracked
        // write faults), a submission-driven `guest_cpu_write_gen` bump
        // (`1 -> 2`) safely skips `sync_tracked`!
        ctx.guest_cpu_write_gen.store(2, Ordering::Release);
        assert!(!cache.is_bda_search_due(5));
        cache.synchronize_bda_buffers(6);
        assert_eq!(cache.bda_tracked_search_count(), 2);
        assert_eq!(cache.bda_idle_skip_count(), 5);

        // Exposing a new aligned BDA buffer at unchanged `guest_cpu_write_gen`
        // drains it via `bda_dirty_queue.drain()` on the idle-skip path without
        // triggering a full `sync_tracked` over all other tracked buffers.
        cache.create_buffer(0x30000, 0x2000, BufferStage::None);
        let newly_exposed = cache.find_buffer_arc(0x30000, 0x2000).unwrap();
        phys.write_untracked(0x30000, &[0x55; 4]);
        cache.expose_buffer_to_bda(&newly_exposed);
        cache.synchronize_bda_buffers(7);
        assert_eq!(cache.bda_tracked_search_count(), 2);
        assert_eq!(cache.bda_idle_skip_count(), 6);
        assert_eq!(
            renderer.get_buffer_data(newly_exposed.handle(), 0, 4),
            vec![0x55; 4]
        );

        // A `force_dirty` bump MUST disable the skip and upload the bytes.
        phys.write_untracked(0x20000, &[0x77; 4]);
        cache.force_dirty(0x20000, 4);
        cache.synchronize_bda_buffers(8);
        assert_eq!(cache.bda_tracked_search_count(), 3);
        assert_eq!(
            renderer.get_buffer_data(small.handle(), 0, 4),
            vec![0x77; 4]
        );

        // Promote `granular` page 0 to volatile via consecutive guest CPU
        // tracked write faults (`precise = false`): once a buffer has volatile
        // pages, a `guest_cpu_write_gen` bump MUST trigger a full search and
        // upload untracked volatile mutations.
        for step in 0..6u8 {
            let seq = 9 + i32::from(step);
            ctx.sequence_number.store(seq, Ordering::Relaxed);
            phys.cpu_memory()
                .signal_memory_tracking(0x10000, 4, true, false, None);
            phys.write_untracked(0x10000, &[0x80 + step; 4]);
            cache.synchronize_bda_buffers(seq);
        }
        assert!(granular.has_volatile_pages());
        let searches_before = cache.bda_tracked_search_count();
        phys.write_untracked(0x10000, &[0xF1, 0xF2, 0xF3, 0xF4]);
        ctx.guest_cpu_write_gen.store(3, Ordering::Release);
        assert!(cache.is_bda_search_due(14));
        ctx.sequence_number.store(15, Ordering::Relaxed);
        cache.synchronize_bda_buffers(15);
        assert_eq!(cache.bda_tracked_search_count(), searches_before + 1);
        assert_eq!(
            renderer.get_buffer_data(granular.handle(), 0, 4),
            vec![0xF1, 0xF2, 0xF3, 0xF4]
        );
    }

    #[test]
    fn physical_deltas_enlarged_4096_and_coalesces_adjacent_ranges_without_overflow() {
        assert_eq!(MAX_PHYSICAL_DELTAS, 4096);

        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer, phys, ctx);
        let mut deltas = Vec::new();

        // Pushing > MAX_PHYSICAL_DELTAS overlapping/adjacent ranges between
        // observations coalesces in-place without overflowing the delta ring.
        let cursor_coalesce = cache.physical_delta_cursor();
        for i in 0..(MAX_PHYSICAL_DELTAS + 1024) {
            let start = (i as u64) * 0x1000;
            cache.record_physical_delta(start, start + 0x1000);
        }
        assert!(cache.physical_deltas_since(cursor_coalesce, &mut deltas));
        assert_eq!(
            deltas,
            vec![(0, ((MAX_PHYSICAL_DELTAS + 1024) as u64) * 0x1000)]
        );

        // Pre-observation entries stay isolated so a cursor taken right before
        // adjacent post-cursor deltas reports ONLY the post-cursor range.
        let cursor_exact = cache.physical_delta_cursor();
        let next_start = ((MAX_PHYSICAL_DELTAS + 1024) as u64) * 0x1000;
        cache.record_physical_delta(next_start, next_start + 0x2000);
        assert!(cache.physical_deltas_since(cursor_exact, &mut deltas));
        assert_eq!(deltas, vec![(next_start, next_start + 0x2000)]);

        // 3000 disjoint non-adjacent deltas (> legacy 256 limit, < 4096) are
        // remembered without falling back to a full L2 overlay rebuild.
        let cursor_disjoint = cache.physical_delta_cursor();
        for i in 0..3000u64 {
            let base = 0x1000_0000 + i * 0x2000;
            cache.record_physical_delta(base, base + 0x1000);
        }
        assert!(cache.physical_deltas_since(cursor_disjoint, &mut deltas));
        assert_eq!(deltas.len(), 3000);
    }

    #[test]
    fn pass3_stale_exposed_buffer_withdrawal_trims_idle_300_frames_during_writes_raw() {
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

        const SIZE: u64 = 0x1_0000;
        const STALE_CLEAN: u64 = SIZE;
        const STALE_MODIFIED: u64 = SIZE * 2;
        const RECENT: u64 = SIZE * 3;
        const PENDING: u64 = SIZE * 4;

        let (_, phys, _) = make_test_deps(0x10_0000);
        let renderer = Arc::new(MockRendererOps::new());
        let ctx = Arc::new(MockContextOps::new());
        ctx.frame_number.store(1, Ordering::Relaxed);
        ctx.sync_number.store(5, Ordering::Relaxed);
        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx.clone());

        for addr in [STALE_CLEAN, STALE_MODIFIED, RECENT, PENDING] {
            phys.write_untracked(addr, &vec![0xA5; SIZE as usize]);
            cache.create_buffer(addr, SIZE, BufferStage::None);
            cache.synchronize_buffer_range(addr, SIZE);
            let buf = cache.find_buffer_arc(addr, SIZE).unwrap();
            cache.expose_buffer_to_bda(&buf);
        }
        cache.synchronize_bda_buffers(0);

        // Simulate continuous `writes_raw` frames: `last_bda_write_sync` (500)
        // stays ahead of `completed_sync` (498), while the buffers' exposure
        // sync (5) has long retired (`498 >= 5`).
        ctx.bda_write_epoch.store(1, Ordering::Relaxed);
        ctx.last_bda_write_sync.store(500, Ordering::Relaxed);
        renderer.current_sync.store(498, Ordering::Relaxed);

        let modified = cache.find_buffer_arc(STALE_MODIFIED, SIZE).unwrap();
        renderer.set_buffer_data(modified.handle(), 0, &[0x5A]);
        phys.write_tracked_resource(PENDING, &[0x5A]);
        let stale_ref = Arc::downgrade(&cache.find_buffer_arc(STALE_CLEAN, SIZE).unwrap());

        // Before 300 idle frames: nothing trimmed during in-flight `writes_raw`.
        ctx.frame_number.store(250, Ordering::Relaxed);
        cache
            .find_buffer_arc(RECENT, SIZE)
            .unwrap()
            .touch_used_frame(250);
        assert_eq!(cache.trim_stale_exposed_bda_buffers(), 0);
        assert_eq!(cache.buffer_count(), 4);

        // At frame 301 when `last_bda_write_sync` (500) cannot be created or
        // waited (`is_gpu_thread == false` and `sync_number == 5 <= 500`): MUST
        // refuse to evict so pending BDA writes cannot be dropped.
        ctx.is_gpu_thread.store(false, Ordering::Relaxed);
        ctx.frame_number.store(301, Ordering::Relaxed);
        assert_eq!(cache.trim_stale_exposed_bda_buffers(), 0);
        assert_eq!(cache.buffer_count(), 4);

        // Once on the GPU thread (so sync 500 can be created & waited), trimming
        // on the next eligible window waits for sync 500 before comparing &
        // withdrawing ONLY `STALE_CLEAN`.
        ctx.is_gpu_thread.store(true, Ordering::Relaxed);
        ctx.frame_number.store(331, Ordering::Relaxed);
        assert_eq!(cache.trim_stale_exposed_bda_buffers(), 1);
        assert!(
            renderer.waits.lock().unwrap().contains(&500),
            "must wait for outstanding BDA write sync 500 before evicting"
        );
        assert!(cache.find_buffer_arc(STALE_CLEAN, SIZE).is_none());
        assert_eq!(stale_ref.strong_count(), 0);
        assert_eq!(cache.buffer_count(), 3);
        assert_eq!(cache.eviction_generation(), 1);
        assert!(cache.find_buffer_arc(STALE_MODIFIED, SIZE).is_some());
        assert!(cache.find_buffer_arc(RECENT, SIZE).is_some());
        assert!(cache.find_buffer_arc(PENDING, SIZE).is_some());

        // Recreating and re-exposing the withdrawn range works automatically.
        cache.create_buffer(STALE_CLEAN, SIZE, BufferStage::None);
        let reexposed = cache.find_buffer_arc(STALE_CLEAN, SIZE).unwrap();
        cache.expose_buffer_to_bda(&reexposed);
        assert!(reexposed.is_bda_exposed());
    }

    #[test]
    fn trim_stale_exposed_bda_caps_unmapped_vram_sync_reads_per_trim() {
        const SIZE: u64 = 0x10_0000; // 1 MiB (eligible under low-pressure <= 1 MiB cap)
        const LARGE_SIZE: u64 = 0x20_0000; // 2 MiB (skipped while physical_total <= 512 MiB)
        const BASES: [u64; 5] = [0x10_0000, 0x30_0000, 0x50_0000, 0x70_0000, 0x90_0000];
        const LARGE_BASE: u64 = 0xB0_0000;

        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

        let (_, phys, _) = make_test_deps(0xE0_0000);
        let renderer = Arc::new(MockRendererOps::new());
        let ctx = Arc::new(MockContextOps::new());
        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx.clone());

        ctx.frame_number.store(1, Ordering::Relaxed);
        ctx.sync_number.store(10, Ordering::Relaxed);
        renderer.current_sync.store(10, Ordering::Relaxed);

        for &base in &BASES {
            cache.create_buffer(base, SIZE, BufferStage::None);
            let buf = cache.find_buffer_arc(base, SIZE).unwrap();
            buf.synchronize_memory(base, SIZE);
            assert!(buf.is_device_local());
            cache.expose_buffer_to_bda(&buf);
        }
        cache.create_buffer(LARGE_BASE, LARGE_SIZE, BufferStage::None);
        let large_buf = cache.find_buffer_arc(LARGE_BASE, LARGE_SIZE).unwrap();
        large_buf.synchronize_memory(LARGE_BASE, LARGE_SIZE);
        assert!(large_buf.is_device_local());
        cache.expose_buffer_to_bda(&large_buf);
        assert_eq!(cache.buffer_count(), 6);

        // Advance past MIN_STALE_EXPOSED_IDLE_FRAMES (300): at most
        // MAX_STALE_VRAM_SYNC_READS_PER_TRIM (2) unmapped-VRAM reads run per
        // trim call, and the >1 MiB candidate is skipped under low VRAM pressure.
        // Pass an unbounded wall-clock sync budget so busy CI runners test the
        // per-trim read-count cap deterministically without tripping the 1ms
        // production latency guard.
        ctx.frame_number.store(301, Ordering::Relaxed);
        assert_eq!(
            cache.trim_stale_exposed_bda_buffers_with_sync_budget(u64::MAX),
            MAX_STALE_VRAM_SYNC_READS_PER_TRIM
        );
        assert_eq!(cache.buffer_count(), 4);
        assert_eq!(cache.last_stale_bda_trim_frame, Some(301));
        assert!(cache.find_buffer_arc(LARGE_BASE, LARGE_SIZE).is_some());

        // Cooldown gate suppresses immediate repeat within 30 frames.
        ctx.frame_number.store(310, Ordering::Relaxed);
        assert_eq!(
            cache.trim_stale_exposed_bda_buffers_with_sync_budget(u64::MAX),
            0
        );

        // Next 30-frame interval trims 2 more (4 total evicted, 1 small + 1 large left).
        ctx.frame_number.store(331, Ordering::Relaxed);
        assert_eq!(
            cache.trim_stale_exposed_bda_buffers_with_sync_budget(u64::MAX),
            MAX_STALE_VRAM_SYNC_READS_PER_TRIM
        );
        assert_eq!(cache.buffer_count(), 2);
        assert!(cache.find_buffer_arc(LARGE_BASE, LARGE_SIZE).is_some());

        // Third interval trims the final 1 MiB candidate; the 2 MiB candidate
        // remains skipped while total physical bytes <= 512 MiB.
        ctx.frame_number.store(361, Ordering::Relaxed);
        assert_eq!(
            cache.trim_stale_exposed_bda_buffers_with_sync_budget(u64::MAX),
            1
        );
        assert_eq!(cache.buffer_count(), 1);
        assert!(cache.find_buffer_arc(LARGE_BASE, LARGE_SIZE).is_some());
    }

    #[test]
    fn bda_cpu_idle_skip_works_immediately_after_search1_with_volatile_pages_and_wakes_on_fault() {
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

        let (_, phys, _) = make_test_deps(0x40000);
        let renderer = Arc::new(MockRendererOps::new());
        let ctx = Arc::new(MockContextOps::new());
        ctx.guest_cpu_write_gen.store(1, Ordering::Release);
        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx.clone());

        cache.create_buffer(0x10000, 0x4000, BufferStage::None);
        let granular = cache.find_buffer_arc(0x10000, 0x4000).unwrap();
        cache.expose_buffer_to_bda(&granular);
        cache.synchronize_bda_buffers(0);

        // Promote page 0 to volatile so `any_volatile_or_dirty == true`.
        for step in 1..=6u8 {
            let seq = i32::from(step);
            ctx.sequence_number.store(seq, Ordering::Relaxed);
            phys.cpu_memory()
                .signal_memory_tracking(0x10000, 4, true, false, None);
            phys.write_untracked(0x10000, &[0x20 + step; 4]);
            cache.synchronize_bda_buffers(seq);
        }
        assert!(granular.has_volatile_pages());

        // Advance `guest_cpu_write_gen` (`1 -> 2`): Search #1 runs `sync_tracked`
        // and MUST keep `bda_idle_snapshot_valid = true` even when volatile pages
        // are present so the very next GPU-only sequence advance at `cur_cpu_gen == 2`
        // skips in O(1) without a second `sync_tracked`!
        let searches_before = cache.bda_tracked_search_count();
        let skips_before = cache.bda_idle_skip_count();
        ctx.guest_cpu_write_gen.store(2, Ordering::Release);
        phys.write_untracked(0x10000, &[0x99; 4]);
        cache.synchronize_bda_buffers(7);
        assert_eq!(cache.bda_tracked_search_count(), searches_before + 1);
        assert_eq!(
            renderer.get_buffer_data(granular.handle(), 0, 4),
            vec![0x99; 4]
        );

        // Immediately on Search #2 (same `cur_cpu_gen == 2`, zero new faults):
        // O(1) idle skip fires (`bda_idle_skip_count += 1`, zero extra search)!
        cache.synchronize_bda_buffers(8);
        assert_eq!(cache.bda_tracked_search_count(), searches_before + 1);
        assert_eq!(cache.bda_idle_skip_count(), skips_before + 1);

        // 1) A tracked CPU fault on clean page 1 of volatile-mixed `granular`
        //    (whose one-shot `dirty_watcher` is unarmed because page 0 is
        //    volatile) at the SAME `cur_cpu_gen == 2` MUST still wake Search
        //    via `global_write_fault_gen()` + `all_tracked_dirty_gens_unchanged()`.
        let granular_dirty_before = granular.granular_dirty_gen();
        ctx.sequence_number.store(9, Ordering::Relaxed);
        phys.cpu_memory()
            .signal_memory_tracking(0x11000, 4, true, false, None);
        phys.write_untracked(0x11000, &[0xDE, 0xAD, 0xBE, 0xEF]);
        assert!(granular.granular_dirty_gen() > granular_dirty_before);
        cache.synchronize_bda_buffers(9);
        assert_eq!(cache.bda_tracked_search_count(), searches_before + 2);
        assert_eq!(
            renderer.get_buffer_data(granular.handle(), 0x1000, 4),
            vec![0xDE, 0xAD, 0xBE, 0xEF]
        );

        // 2) A tracked CPU fault on a separate volatile-free exposed buffer
        //    fires its armed `dirty_watcher`, directly bumping `dirty_fault_gen`
        //    and waking the next search at the same `cur_cpu_gen == 2`.
        cache.create_buffer(0x20000, 0x2000, BufferStage::None);
        let clean_buf = cache.find_buffer_arc(0x20000, 0x2000).unwrap();
        cache.expose_buffer_to_bda(&clean_buf);
        ctx.sequence_number.store(10, Ordering::Relaxed);
        cache.synchronize_bda_buffers(10);
        let searches_after_expose = cache.bda_tracked_search_count();
        let fault_gen_before = cache.bda_dirty_queue.dirty_fault_gen();
        ctx.sequence_number.store(11, Ordering::Relaxed);
        phys.cpu_memory()
            .signal_memory_tracking(0x20000, 4, true, false, None);
        phys.write_untracked(0x20000, &[0xCA, 0xFE, 0xBA, 0xBE]);
        assert!(cache.bda_dirty_queue.dirty_fault_gen() > fault_gen_before);
        cache.synchronize_bda_buffers(11);
        assert_eq!(cache.bda_tracked_search_count(), searches_after_expose + 1);
        assert_eq!(
            renderer.get_buffer_data(clean_buf.handle(), 0, 4),
            vec![0xCA, 0xFE, 0xBA, 0xBE]
        );
    }

    #[test]
    fn gpu_mod_generation_tracks_gpu_writes_and_merges_without_bumping_on_ubo_inline() {
        let (renderer, phys, ctx) = make_test_deps(0x40000);
        let mut cache = BufferCache::new(renderer, phys, ctx);
        assert_eq!(cache.gpu_mod_generation(), 0);

        cache.create_buffer(0x10000, 0x2000, BufferStage::None);
        let buf = cache.find_buffer_arc(0x10000, 0x2000).unwrap();
        assert_eq!(cache.gpu_mod_generation(), 0);

        // Inline UBO CPU-dirty flushes MUST NOT bump `gpu_mod_generation()`.
        assert!(cache.force_dirty_ubo_inline(0x10000, 0x100));
        assert!(cache.force_dirty_ubo_inline_with_line_mask(0x10000, 0x100, 1u64 << 0));
        assert_eq!(cache.gpu_mod_generation(), 0);

        // GPU modification via `Buffer::signal_modified` MUST bump `gpu_mod_generation()`.
        buf.signal_modified(0x10000, 0x1000, BufferStage::Compute);
        let gen_after_mod = cache.gpu_mod_generation();
        assert!(gen_after_mod > 0);

        // Merging a buffer that carries GPU-modified ranges MUST bump `gpu_mod_generation()`.
        cache.create_buffer(0x10000, 0x4000, BufferStage::None);
        assert!(cache.gpu_mod_generation() > gen_after_mod);
    }

    #[test]
    fn force_dirty_ubo_inline_with_line_mask_records_exact_64b_mask() {
        use crate::memory::buffer::{
            UBO_DIRTY_RING_TEST_LOCK, global_buffer_fdg_for_kind, ubo_dirty_ring_overlaps_any_entry,
        };
        let _ring_guard = UBO_DIRTY_RING_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        // Uncached address returns `false`.
        assert!(!cache.force_dirty_ubo_inline_with_line_mask(0x8000, 0x100, 1u64 << 1));

        cache.create_buffer(0x8000, 0x2000, BufferStage::None);
        let buf = cache.find_buffer_arc(0x8000, 0x2000).unwrap();
        buf.mark_bound_kind(BOUND_KIND_UBO);
        let uid = buf.uid();

        let query_stable = |since: u64, entries: &[(u64, u64, u64, u64)]| -> bool {
            for _ in 0..32 {
                let cur = global_buffer_fdg_for_kind(BOUND_KIND_UBO);
                if let Some(res) = ubo_dirty_ring_overlaps_any_entry(since, cur, entries) {
                    return res;
                }
                std::thread::yield_now();
            }
            panic!("ubo_dirty_ring_overlaps_any_entry stayed None under contention");
        };

        let gen0 = global_buffer_fdg_for_kind(BOUND_KIND_UBO);
        // Mark only 64B cache line 1 (`+0x040..+0x080`) dirty inside `[0x8000, 0x8100)`.
        assert!(cache.force_dirty_ubo_inline_with_line_mask(0x8000, 0x100, 1u64 << 1));
        assert!(query_stable(gen0, &[(uid, 0x8040, 0x8080, 0)]));
        assert!(!query_stable(gen0, &[(uid, 0x8000, 0x8040, 0)]));
        assert!(!query_stable(gen0, &[(uid, 0x8080, 0x80C0, 0)]));

        // Default `force_dirty_ubo_inline` passes `u64::MAX` matching every line.
        let gen1 = global_buffer_fdg_for_kind(BOUND_KIND_UBO);
        assert!(cache.force_dirty_ubo_inline(0x8000, 0x100));
        assert!(query_stable(gen1, &[(uid, 0x8080, 0x80C0, 0)]));
    }

    #[test]
    fn gpu_mod_gen_for_4m_bucket_isolates_buckets_and_tracks_multi_bucket_writes_and_merges() {
        const FOUR_MIB: u64 = 4 * 1024 * 1024;
        let (renderer, phys, ctx) = make_test_deps((4 * FOUR_MIB) as usize);
        let mut cache = BufferCache::new(renderer, phys, ctx);

        let b0_pa = 0x1_0000;
        let b1_pa = FOUR_MIB + 0x1_0000;
        let b2_pa = 2 * FOUR_MIB + 0x1_0000;
        let b3_pa = 3 * FOUR_MIB + 0x1_0000;

        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b0_pa), 0);
        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b1_pa), 0);
        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b2_pa), 0);
        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b3_pa), 0);

        // Creating clean buffers and inline UBO flushes must NOT bump any 4 MiB gpu_mod bucket.
        cache.create_buffer(b0_pa, 0x2000, BufferStage::None);
        cache.create_buffer(b1_pa, 0x2000, BufferStage::None);
        assert!(cache.force_dirty_ubo_inline(b0_pa, 0x100));
        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b0_pa), 0);
        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b1_pa), 0);

        // Merging strictly unmodified buffers must NOT bump any 4 MiB gpu_mod bucket.
        cache.create_buffer(b0_pa, 0x4000, BufferStage::None);
        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b0_pa), 0);

        // `Buffer::signal_modified` inside bucket 1 bumps ONLY bucket 1.
        let buf1 = cache.find_buffer_arc(b1_pa, 0x2000).unwrap();
        buf1.signal_modified(b1_pa, 0x1000, BufferStage::Compute);
        let b1_after_mod = cache.gpu_mod_gen_for_4m_bucket(b1_pa);
        assert!(b1_after_mod > 0);
        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b0_pa), 0);
        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b2_pa), 0);

        // Multi-bucket `signal_modified` spanning buckets 1 and 2 bumps BOTH buckets 1 and 2,
        // leaving buckets 0 and 3 untouched.
        let span_start = 2 * FOUR_MIB - 0x2000;
        cache.create_buffer(span_start, 0x4000, BufferStage::None);
        let span_buf = cache.find_buffer_arc(span_start, 0x4000).unwrap();
        let b1_before_span = cache.gpu_mod_gen_for_4m_bucket(b1_pa);
        let b2_before_span = cache.gpu_mod_gen_for_4m_bucket(b2_pa);
        span_buf.signal_modified(span_start, 0x4000, BufferStage::Compute);
        assert!(cache.gpu_mod_gen_for_4m_bucket(b1_pa) > b1_before_span);
        assert!(cache.gpu_mod_gen_for_4m_bucket(b2_pa) > b2_before_span);
        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b0_pa), 0);
        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b3_pa), 0);

        // Merging a buffer carrying GPU-modified ranges across buckets 1..2 bumps
        // both affected buckets without touching buckets 0 or 3.
        let b1_before_merge = cache.gpu_mod_gen_for_4m_bucket(b1_pa);
        let b2_before_merge = cache.gpu_mod_gen_for_4m_bucket(b2_pa);
        cache.create_buffer(span_start, 0x8000, BufferStage::None);
        assert!(cache.gpu_mod_gen_for_4m_bucket(b1_pa) > b1_before_merge);
        assert!(cache.gpu_mod_gen_for_4m_bucket(b2_pa) > b2_before_merge);
        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b0_pa), 0);
        assert_eq!(cache.gpu_mod_gen_for_4m_bucket(b3_pa), 0);
    }

    #[test]
    fn bda_idle_skip_allows_pending_and_aligned_new_exposure_but_wakes_on_unaligned_or_fault() {
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

        let (_, phys, _) = make_test_deps(0x40000);
        let renderer = Arc::new(MockRendererOps::new());
        let ctx = Arc::new(MockContextOps::new());
        ctx.guest_cpu_write_gen.store(1, Ordering::Release);
        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx.clone());

        cache.create_buffer(0x10000, 0x2000, BufferStage::None);
        let base = cache.find_buffer_arc(0x10000, 0x2000).unwrap();
        cache.expose_buffer_to_bda(&base);
        cache.synchronize_bda_buffers(0);
        assert_eq!(cache.bda_tracked_search_count(), 1);
        assert_eq!(cache.bda_idle_skip_count(), 0);

        // Expose a new page-aligned dirty buffer at unchanged `cur_cpu_gen`:
        // sets both `bda_expose_gen != last_bda_expose_gen` and `has_pending() == true`,
        // yet `can_skip_bda_search_cpu_idle` drains it without a full tracked search.
        cache.create_buffer(0x20000, 0x2000, BufferStage::None);
        let aligned_new = cache.find_buffer_arc(0x20000, 0x2000).unwrap();
        phys.write_untracked(0x20000, &[0xAB, 0xCD, 0xEF, 0x01]);
        cache.expose_buffer_to_bda(&aligned_new);
        assert!(cache.bda_dirty_queue.has_pending());
        cache.synchronize_bda_buffers(1);
        assert_eq!(cache.bda_tracked_search_count(), 1);
        assert_eq!(cache.bda_idle_skip_count(), 1);
        assert_eq!(
            renderer.get_buffer_data(aligned_new.handle(), 0, 4),
            vec![0xAB, 0xCD, 0xEF, 0x01]
        );

        // A subsequent tracked write fault on the newly exposed buffer MUST fire
        // its armed dirty watcher and wake a full search.
        ctx.sequence_number.store(2, Ordering::Relaxed);
        phys.cpu_memory()
            .signal_memory_tracking(0x20000, 4, true, false, None);
        phys.write_untracked(0x20000, &[0x12, 0x34, 0x56, 0x78]);
        cache.synchronize_bda_buffers(2);
        assert_eq!(cache.bda_tracked_search_count(), 2);
        assert_eq!(
            renderer.get_buffer_data(aligned_new.handle(), 0, 4),
            vec![0x12, 0x34, 0x56, 0x78]
        );

        // Exposing an unaligned buffer (`address & 0xFFF != 0`) MUST NOT skip
        // and MUST trigger a full tracked search.
        phys.write_untracked(0x30100, &[0x99; 4]);
        let unaligned_buf = Buffer::new(
            renderer.clone(),
            phys,
            ctx,
            0x30100,
            0x400,
            BufferStage::None,
            false,
            &[],
        );
        cache.expose_buffer_to_bda(&unaligned_buf);
        cache.synchronize_bda_buffers(3);
        assert_eq!(cache.bda_tracked_search_count(), 3);
        assert_eq!(
            renderer.get_buffer_data(unaligned_buf.handle(), 0, 4),
            vec![0x99; 4]
        );
    }
}
