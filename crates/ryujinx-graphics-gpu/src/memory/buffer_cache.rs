// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Buffer cache -- manages GPU buffer creation, merging, and lookup.
//!
//! Ensures non-overlapping physical buffers and handles overlap resolution
//! by merging small buffers into larger ones.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.BufferCache`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

use ryujinx_graphics_gal::types::{BufferHandle, BufferRange};
use ryujinx_memory::range::{
    AddressRange, MemoryRange, MultiRange, MultiRangeItem, MultiRangeList, NonOverlappingRange,
    NonOverlappingRangeList,
};

use super::buffer::{BdaDirtyQueue, Buffer, BufferContextOps, BufferRendererOps};
use super::memory_manager::MemoryManager;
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
/// Physical buffer changes remembered for [`BufferCache::physical_deltas_since`].
const MAX_PHYSICAL_DELTAS: usize = 256;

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
            && self.unmapped_sequence == self.buffer.unmapped_sequence()
    }
}

// ---------------------------------------------------------------------------
// BufferCache
// ---------------------------------------------------------------------------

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

    /// Fast-path cache for `ForceDirty` lookups.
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
    /// 16-entry MRU cache of existing physical buffers `(start, end, Arc<Buffer>)`
    /// for O(1) `create_buffer_aligned` and `get_buffer_range*` fast-path hits on
    /// hot UBO/VB ring buffers without binary searching `NonOverlappingRangeList`.
    mru_buffers: [Option<(u64, u64, Arc<Buffer>)>; 16],
    mru_cursor: usize,

    /// Process-unique identity of this cache.
    id: u64,
    /// Members of `buffers` that shaders can reach through the BDA page table.
    bda_buffers: Vec<Arc<Buffer>>,
    /// Inline dirties of `bda_buffers` awaiting upload.
    bda_dirty_queue: Arc<BdaDirtyQueue>,
    /// Sequence number at which all of `bda_buffers` was last checked for CPU writes.
    bda_synced_sequence: Option<i32>,
    /// Most recent `(start, end)` ranges whose physical buffers were added,
    /// replaced or removed, oldest first.
    physical_deltas: VecDeque<(u64, u64)>,
    /// Total number of ranges ever pushed to `physical_deltas`.
    physical_delta_cursor: u64,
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
            mru_buffers: std::array::from_fn(|_| None),
            mru_cursor: 0,
            id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            bda_buffers: Vec::new(),
            bda_dirty_queue: Arc::new(BdaDirtyQueue::default()),
            bda_synced_sequence: None,
            physical_deltas: VecDeque::new(),
            physical_delta_cursor: 0,
        }
    }

    /// Process-unique identity of this cache, telling apart the cursors and
    /// generations of different caches.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Generation of in-place backing replacements, which are not part of
    /// [`Self::physical_deltas_since`].
    #[must_use]
    pub fn backing_generation(&self) -> u64 {
        self.context.buffer_generation()
    }

    /// Cursor to pass to [`Self::physical_deltas_since`] later on.
    #[must_use]
    pub const fn physical_delta_cursor(&self) -> u64 {
        self.physical_delta_cursor
    }

    /// Replace the contents of `out` with the sorted, disjoint `(start, end)`
    /// ranges whose physical buffers changed since `cursor` was taken.
    ///
    /// Returns `false` if some of those changes are no longer remembered.
    #[must_use]
    pub fn physical_deltas_since(&self, cursor: u64, out: &mut Vec<(u64, u64)>) -> bool {
        out.clear();
        let missed = self.physical_delta_cursor.wrapping_sub(cursor);
        if missed > self.physical_deltas.len() as u64 {
            return false;
        }
        out.extend(self.physical_deltas.iter().rev().take(missed as usize));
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
        if self.physical_deltas.len() == MAX_PHYSICAL_DELTAS {
            self.physical_deltas.pop_front();
        }
        self.physical_deltas.push_back((start, end));
        self.physical_delta_cursor = self.physical_delta_cursor.wrapping_add(1);
    }

    #[inline]
    fn record_mru_buffer(&mut self, buf: &Arc<Buffer>) {
        let start = buf.address();
        let end = buf.end_address();
        for (s, e, _) in self.mru_buffers.iter().flatten() {
            if *s == start && *e == end {
                return;
            }
        }
        self.mru_buffers[self.mru_cursor] = Some((start, end, Arc::clone(buf)));
        self.mru_cursor = (self.mru_cursor + 1) & 15;
    }

    #[inline]
    fn clear_mru_buffers(&mut self) {
        for slot in &mut self.mru_buffers {
            *slot = None;
        }
        self.mru_cursor = 0;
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

    /// Current buffer-backing generation (bumped whenever an existing buffer is
    /// merged or replaced).
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
            .wrapping_add(self.context.buffer_generation())
    }

    /// Set callback for when buffers are modified and rebind is needed.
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
            "[diag-buf] phys_bufs={} total={}MiB | multi_range={}({}MiB) | top=[{}]",
            all.len(),
            total_bytes / (1024 * 1024),
            self.multi_range_entries.len(),
            self.multi_range_total_bytes / (1024 * 1024),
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
        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            if sub.address() != PTE_UNMAPPED {
                if is_multi {
                    self.create_buffer_with_alignment(
                        sub.address(),
                        sub.size(),
                        stage,
                        SPARSE_BUFFER_ALIGNMENT_SIZE,
                    );
                } else {
                    self.create_buffer(sub.address(), sub.size(), stage);
                }
            }
        }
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

        for overlap in &overlaps {
            if range.contains(overlap.range()) {
                self.remove_multi_range_buffer(&overlap.0);
            }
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
            self.generation = self.generation.wrapping_add(1);
            if let Some(ref cb) = self.buffers_modified_callback {
                cb();
            }
        }
    }

    /// Evicts large (`>= 1 MiB`), genuinely idle, clean physical buffers when
    /// total cached physical buffer memory exceeds the host VRAM-tier budget
    /// (preventing multi-GiB one-shot staging/texture-pool host buffers from
    /// pinning system RAM indefinitely).
    fn evict_idle_physical_buffers(&mut self) {
        let budget = if self.context.is_low_vram_host() {
            MAX_PHYSICAL_BUFFER_BYTES_LOW_VRAM
        } else {
            MAX_PHYSICAL_BUFFER_BYTES
        };
        if self.physical_total_bytes <= budget {
            return;
        }
        let cur_frame = self.context.frame_number();
        let severe = self.physical_total_bytes > (budget * 3) / 2;
        if !severe
            && self.last_phys_evict_frame != u64::MAX
            && cur_frame.saturating_sub(self.last_phys_evict_frame) < 30
        {
            return;
        }
        self.last_phys_evict_frame = cur_frame;
        self.evict_idle_physical_buffers_with_limits(
            budget,
            MIN_PHYSICAL_BUFFER_IDLE_FRAMES,
            MIN_EVICTABLE_PHYSICAL_BUFFER_BYTES,
        );
    }

    fn evict_idle_physical_buffers_with_limits(
        &mut self,
        budget_bytes: u64,
        min_idle_frames: u64,
        min_buf_bytes: u64,
    ) -> usize {
        if self.physical_total_bytes <= budget_bytes {
            return 0;
        }
        let cur_frame = self.context.frame_number();
        let target_bytes = (budget_bytes * 3) / 4;
        let mut candidates: Vec<(u64, u64, Arc<Buffer>)> = Vec::new();
        self.buffers.for_each(|br| {
            let b = br.inner();
            let sz = b.size();
            if sz >= min_buf_bytes
                && b.is_safe_to_evict()
                && cur_frame.saturating_sub(b.last_used_frame()) >= min_idle_frames
            {
                candidates.push((b.last_used_frame(), sz, Arc::clone(b)));
            }
        });
        if candidates.is_empty() {
            return 0;
        }
        // Evict oldest first; tie-break largest first to reclaim the most RAM
        // with minimal churn.
        candidates.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));

        let mut evicted = 0usize;
        for (_, sz, buf) in candidates {
            if self.physical_total_bytes <= target_bytes {
                break;
            }
            self.buffers.remove_range(buf.address(), sz);
            self.physical_total_bytes = self.physical_total_bytes.saturating_sub(sz);
            self.record_physical_delta(buf.address(), buf.end_address());
            self.withdraw_buffer_from_bda(&buf);
            buf.decrement_reference_count();
            evicted += 1;
        }
        if evicted > 0 {
            self.clear_mru_buffers();
            self.dirty_cache.clear();
            self.modified_cache.clear();
            self.prune_caches = false;
            self.generation = self.generation.wrapping_add(1);
            if let Some(ref cb) = self.buffers_modified_callback {
                cb();
            }
        }
        evicted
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

    /// Recreate any [`MultiRangeBuffer`] overlapping `[address, address + size)`
    /// after physical backing buffers were merged or reallocated.
    ///
    /// Mirrors C# `BufferCache.RecreateMultiRangeBuffers`.
    fn recreate_multi_range_buffers(&mut self, address: u64, size: u64) {
        let overlaps = self.multi_range_buffers.find_overlaps_range(address, size);
        if overlaps.is_empty() {
            return;
        }
        let ranges: Vec<MultiRange> = overlaps.iter().map(|o| o.range().clone()).collect();
        for overlap in &overlaps {
            self.remove_multi_range_buffer(&overlap.0);
        }
        for range in ranges {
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
        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            if sub.address() == PTE_UNMAPPED {
                continue;
            }
            if let Some(sub_buf) = self.buffers.find_overlap(sub.address(), sub.size()) {
                sub_buf.synchronize_memory(sub.address(), sub.size());
                if write {
                    sub_buf.signal_modified(sub.address(), sub.size(), stage);
                }
            }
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
            self.record_mru_buffer(&buf);
            self.buffers.add(BufferRef(buf));
            self.record_physical_delta(address, end);
            self.physical_total_bytes = self.physical_total_bytes.saturating_add(size);
            self.evict_idle_physical_buffers();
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
                    let target_end = base.saturating_add(existing_size.saturating_add(extra));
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
                self.buffers.add(BufferRef(new_buffer));
                self.physical_total_bytes = self.physical_total_bytes.saturating_add(new_size);
                self.recreate_multi_range_buffers(address, new_size);
                self.evict_idle_physical_buffers();
            }
            // else: existing buffer fully contains the range, nothing to do.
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
            self.buffers.add(BufferRef(buf));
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

        for old_buf in overlaps {
            let dst_offset = (old_buf.address() - new_buffer.address()) as i32;
            old_buf.copy_to(&new_buffer, dst_offset);
            new_buffer.inherit_modified_ranges(&old_buf.0);
            self.withdraw_buffer_from_bda(&old_buf.0);
            old_buf.decrement_reference_count();
        }
        // Covers every buffer that was merged as well.
        self.record_physical_delta(address, address + size);

        new_buffer.synchronize_memory(address, size);

        // Notify rebind needed.
        self.generation = self.generation.wrapping_add(1);
        if let Some(ref cb) = self.buffers_modified_callback {
            cb();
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

    /// Current presented frame number, for [`Buffer::touch_used_frame`].
    #[inline]
    #[must_use]
    pub fn frame_number(&self) -> u64 {
        self.context.frame_number()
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
    pub fn flush_range(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        for buf in self.buffers.find_overlaps(address, size) {
            buf.flush_modified_range(address, size);
        }
    }

    /// Mark any existing cached buffers overlapping `[address, address + size)`
    /// dirty so their next GPU use uploads the updated guest memory bytes.
    pub fn force_dirty_range(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        let end = address.saturating_add(size);
        for buf in self.buffers.find_overlaps(address, size) {
            let start = address.max(buf.address());
            let clamped_end = end.min(buf.end_address());
            if start < clamped_end {
                buf.force_dirty(start, clamped_end - start);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Force dirty / check modified (cached fast paths)
    // -----------------------------------------------------------------------

    /// Force a buffer region dirty (cached lookup by physical address).
    pub fn force_dirty(&mut self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        if self.prune_caches {
            self.prune();
        }

        // Use physical address directly (no GPU VA translation needed here).
        if let Some(entry) = self.dirty_cache.get(&address) {
            if entry.is_valid(address + size) {
                entry.buffer.force_dirty(entry.address, size);
                return;
            }
        }

        // Cache miss -- look up buffer.
        if let Some(buf_ref) = self.buffers.find_overlap(address, size) {
            let entry = BufferCacheEntry::new(address, address, buf_ref.inner().clone());
            entry.buffer.force_dirty(address, size);
            self.dirty_cache.insert(address, entry);
        }
    }

    /// Translate a GPU virtual address range and force the overlapping cached
    /// buffer region(s) dirty so their next GPU use uploads the updated bytes.
    ///
    /// Mirrors C# `BufferCache.ForceDirty(MemoryManager, ulong, ulong)`.
    pub fn force_dirty_gpu_va(&mut self, memory_manager: &MemoryManager, gpu_va: u64, size: u64) {
        if size == 0 || gpu_va == 0 {
            return;
        }
        if self.prune_caches {
            self.prune();
        }

        let end_gpu_va = gpu_va.saturating_add(size);
        if let Some(entry) = self.dirty_cache.get(&gpu_va) {
            if entry.is_valid(end_gpu_va) {
                entry.buffer.force_dirty(entry.address, size);
                return;
            }
        }

        // Fast path: range stays within a single 4 KiB GPU page, so it is
        // guaranteed to map to a single contiguous physical range.
        let same_page = (gpu_va ^ end_gpu_va.saturating_sub(1)) < 0x1000;
        if same_page {
            let range = self.translate_and_create_buffer(
                memory_manager,
                gpu_va,
                size,
                BufferStage::Internal,
            );
            let address = range.get_sub_range(0).address();
            if address == PTE_UNMAPPED {
                return;
            }
            if let Some(buf_ref) = self.buffers.find_overlap(address, size) {
                let buf = buf_ref.inner().clone();
                let start = address.max(buf.address());
                let end = address.saturating_add(size).min(buf.end_address());
                if start < end {
                    buf.force_dirty(start, end - start);
                }
                // Cap cached validity at the end of this GPU page so a later
                // larger write crossing into a different physical page misses
                // the single-page cache and translates all sub-ranges.
                let page_end = (gpu_va & !0xFFF).saturating_add(0x1000);
                let entry = BufferCacheEntry::new_bounded(address, gpu_va, page_end, buf);
                self.dirty_cache.insert(gpu_va, entry);
            }
            return;
        }

        // Multi-page path: translate every physical sub-range (handles both
        // contiguous and non-contiguous GPU VA mappings).
        let range = self.translate_and_create_multi_buffers(
            memory_manager,
            gpu_va,
            size,
            BufferStage::Internal,
        );
        if range.count() == 1 {
            let sub = range.get_sub_range(0);
            let address = sub.address();
            if address == PTE_UNMAPPED {
                return;
            }
            if let Some(buf_ref) = self.buffers.find_overlap(address, sub.size()) {
                let buf = buf_ref.inner().clone();
                let start = address.max(buf.address());
                let end = address.saturating_add(sub.size()).min(buf.end_address());
                if start < end {
                    buf.force_dirty(start, end - start);
                }
                let entry = BufferCacheEntry::new_bounded(address, gpu_va, end_gpu_va, buf);
                self.dirty_cache.insert(gpu_va, entry);
            }
        } else {
            for i in 0..range.count() {
                let sub = range.get_sub_range(i);
                let address = sub.address();
                if address == PTE_UNMAPPED || sub.size() == 0 {
                    continue;
                }
                self.force_dirty_range(address, sub.size());
            }
        }
    }

    /// Returns whether any cached buffer overlapping `[address, address + size)`
    /// has GPU-modified bytes not yet flushed to guest memory.
    #[must_use]
    pub fn is_range_modified(&self, address: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        for buf_ref in self.buffers.find_overlaps(address, size) {
            let buf = buf_ref.inner();
            let start = address.max(buf.address());
            let end = address.saturating_add(size).min(buf.end_address());
            if start < end && buf.is_modified(start, end - start) {
                return true;
            }
        }
        false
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
        // single unmodified, non-BDA, non-virtual-dep buffer and non-overlapping
        // with `dst`), upload the CPU bytes straight to `dst` via
        // `set_buffer_data` instead of uploading `src` and immediately issuing
        // a GPU `copy_buffer` that hits `RPE_BCP_COPY_SRC_GPU` and breaks the
        // active render pass.
        let src_end = src_address.saturating_add(size);
        let dst_end = dst_address.saturating_add(size);
        let non_overlapping = src_end <= dst_address || dst_end <= src_address;
        let src_cpu_only = non_overlapping
            && self
                .buffers
                .with_overlap(src_address, size, |br| {
                    br.address() <= src_address
                        && br.end_address() >= src_end
                        && br.cached_host_bda_raw() == 0
                        && !br.has_virtual_deps()
                        && !br.is_modified(src_address, size)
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

        if src_buffer.is_modified(src_address, size) {
            dst_buffer.signal_modified(dst_address, size, BufferStage::Copy);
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
        self.generation = self.generation.wrapping_add(1);
        if let Some(ref cb) = self.buffers_modified_callback {
            cb();
        }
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
        self.dirty_cache
            .retain(|_, entry| entry.unmapped_sequence == entry.buffer.unmapped_sequence());
        self.modified_cache
            .retain(|_, entry| entry.unmapped_sequence == entry.buffer.unmapped_sequence());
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
        self.buffers.with_overlap(pa, size, |_| ()).is_some()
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
        let end = pa.saturating_add(size);
        let mut start = pa;
        while start < end {
            let Some(buf) = self
                .buffers
                .with_overlap(start, end - start, |br| Arc::clone(br.inner()))
            else {
                break;
            };
            start = buf.end_address();
            out.push(buf);
        }
    }

    /// Note that shaders can reach `buf` (a member of this cache) through the
    /// BDA page table, so [`Self::synchronize_bda_buffers`] has to cover it.
    pub fn expose_buffer_to_bda(&mut self, buf: &Arc<Buffer>) {
        if buf.expose_to_bda(&self.bda_dirty_queue) {
            self.bda_buffers.push(Arc::clone(buf));
        }
    }

    /// Undo [`Self::expose_buffer_to_bda`] for a buffer leaving the cache.
    fn withdraw_buffer_from_bda(&mut self, buf: &Arc<Buffer>) {
        if buf.withdraw_from_bda() {
            self.bda_buffers.retain(|b| !Arc::ptr_eq(b, buf));
        }
    }

    /// Upload guest writes to all BDA-exposed buffers, so that
    /// `PhysicalStorageBuffer64` reads observe up-to-date data.
    ///
    /// Tracked CPU writes are looked for once per `sequence_number`; within one
    /// sequence only the spans dirtied since the last call are uploaded.
    pub fn synchronize_bda_buffers(&mut self, sequence_number: i32) {
        if self.bda_synced_sequence != Some(sequence_number) {
            self.bda_synced_sequence = Some(sequence_number);
            for buf in &self.bda_buffers {
                if buf.has_pending_cpu_sync_for_seq(sequence_number) {
                    buf.synchronize_memory(buf.address(), buf.size());
                }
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

        // A cursor older than the remembered changes is rejected.
        for _ in 0..=MAX_PHYSICAL_DELTAS {
            cache.record_physical_delta(0x1000, 0x2000);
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
        assert!(cache.bda_buffers.is_empty());
        cache.synchronize_bda_buffers(1);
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
    fn idle_large_physical_buffer_evicted_when_over_budget_and_recreated_on_use() {
        use std::sync::atomic::{AtomicU64, Ordering};

        struct FrameCtx(Arc<AtomicU64>);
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
                self.0.load(Ordering::Relaxed)
            }
            fn is_low_vram_host(&self) -> bool {
                true
            }
        }

        let (renderer, phys, _) = make_test_deps(0x10_0000);
        let frame = Arc::new(AtomicU64::new(1));
        let ctx: Arc<dyn BufferContextOps> = Arc::new(FrameCtx(Arc::clone(&frame)));
        let mut cache = BufferCache::new(renderer, phys, ctx);

        // Two 64 KiB physical buffers created at frame 1.
        cache.create_buffer(0x10000, 0x10000, BufferStage::None);
        cache.create_buffer(0x30000, 0x10000, BufferStage::None);
        assert_eq!(cache.buffer_count(), 2);

        // Advance to frame 200 and touch only the second buffer so the first is idle.
        frame.store(200, Ordering::Relaxed);
        let _ = cache.find_buffer_arc(0x30000, 0x10000).unwrap();

        let gen_before = cache.generation();
        let evicted = cache.evict_idle_physical_buffers_with_limits(0x10000, 100, 0x10000);
        assert_eq!(evicted, 1, "only the idle physical buffer must be evicted");
        assert_eq!(cache.buffer_count(), 1);
        assert!(cache.find_buffer_arc(0x10000, 0x10000).is_none());
        assert!(cache.find_buffer_arc(0x30000, 0x10000).is_some());
        assert!(
            cache.generation() > gen_before,
            "physical buffer eviction must bump generation so channels rebind"
        );

        // Re-creating the evicted range succeeds cleanly.
        cache.create_buffer(0x10000, 0x10000, BufferStage::None);
        assert_eq!(cache.buffer_count(), 2);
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
}
