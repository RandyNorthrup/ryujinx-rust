// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Buffer manager -- orchestrates buffer binding for compute and graphics.
//!
//! Tracks index, vertex, transform feedback, uniform, and storage buffer
//! bindings. Commits them to the host pipeline on demand.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.BufferManager`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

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
/// buffer) in an already resolved buffer.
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
};
use crate::memory::buffer_cache::BufferCache;
use crate::memory::{
    BufferBounds, BufferStage, BufferTextureArrayBinding, BufferTextureBinding, IndexBuffer,
    MemoryManager, PTE_UNMAPPED, VertexBuffer,
};
use crate::shader::CachedShaderBindings;

use ryujinx_common::utilities::bit_utils;

// ---------------------------------------------------------------------------
// Per-slot resolved buffer cache
// ---------------------------------------------------------------------------

/// Size of the channel-wide direct-mapped physical buffer cache.
const PHYS_BUF_CACHE_LEN: usize = 1024;

#[inline]
const fn phys_buf_hash(addr: u64) -> usize {
    (((addr >> 14) ^ (addr >> 24)) as usize) & (PHYS_BUF_CACHE_LEN - 1)
}

/// Cached host [`BufferRange`] + owning [`Buffer`] for one single-subrange
/// read-only binding slot (UBO, read-only SSBO, VB, or IB), avoiding repeated
/// `RangeList` binary searches and `MultiRegionHandle` lock traffic across draws
/// within the same sequence number when `Buffer::force_dirty_gen` is unchanged.
#[derive(Default, Clone)]
struct CachedSlot {
    /// 4-way inline LRU of recent physical buffers bound to this slot (`bufs[0]`
    /// is MRU), avoiding `BufferCache` lookups and `Arc` refcount churn when a
    /// slot rotates across 3-4 scene/material/object UBO buffers per frame.
    bufs: [Option<Arc<Buffer>>; 4],
    range: BufferRange,
    last_addr: u64,
    last_size: u64,
    last_sync_size: u64,
    cache_gen: Option<u64>,
    sync_seq: i32,
    force_dirty_gen: u64,
    granular_fdg: u64,
}

impl CachedSlot {
    #[inline]
    fn invalidate(&mut self) {
        self.cache_gen = None;
        for slot in &mut self.bufs {
            *slot = None;
        }
        self.last_addr = u64::MAX;
        self.last_size = 0;
        self.last_sync_size = 0;
    }

    /// Clear cached sub-range while keeping the underlying [`Arc<Buffer>`] warm
    /// so subsequent bindings at different offsets inside the same ring buffer
    /// resolve in O(1) without touching `BufferCache`.
    #[inline]
    const fn invalidate_range(&mut self) {
        self.last_addr = u64::MAX;
        self.last_size = 0;
        self.last_sync_size = 0;
    }

    /// Keep the resolved buffer from being evicted as idle during `frame`.
    #[inline]
    fn touch_used_frame(&self, frame: u64) {
        if let Some(ref buf) = self.bufs[0] {
            buf.touch_used_frame(frame);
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
        phys_buf_cache: &mut [Option<Arc<Buffer>>; PHYS_BUF_CACHE_LEN],
        stage: BufferStage,
        aligned: bool,
        bound_kind: u8,
        cache_gen: u64,
    ) -> Option<BufferRange> {
        let stale_gen = self.cache_gen != Some(cache_gen);
        if stale_gen {
            self.invalidate();
        }
        if !self.promote_matching(addr, sz) {
            let cached = &mut phys_buf_cache[phys_buf_hash(addr)];
            if stale_gen || !cached.as_ref().is_some_and(|b| b.fully_contains(addr, sz)) {
                let found = buffer_cache.find_buffer_arc(addr, sz)?;
                if !found.fully_contains(addr, sz) {
                    return None;
                }
                *cached = Some(found);
            }
            self.bufs[3].clone_from(cached);
            self.bufs.rotate_right(1);
        }
        self.cache_gen = Some(cache_gen);
        // Reads of this slot have to look at the buffer state again.
        self.invalidate_range();

        let buf = self.bufs[0].as_ref()?;
        buf.mark_bound_kind(bound_kind);
        buf.copy_from_dependant_virtual_buffers();
        buf.synchronize_memory(addr, sz);
        buf.signal_modified(addr, sz, stage);
        Some(if aligned {
            buf.get_range_aligned(addr, sz, true)
        } else {
            buf.get_range(addr, sz, true)
        })
    }

    /// Promote any matching cached buffer in `bufs[1..4]` into `bufs[0]`,
    /// returning `true` if `bufs[0]` now covers `[addr, addr + sz)`.
    #[inline]
    fn promote_matching(&mut self, addr: u64, sz: u64) -> bool {
        if self.bufs[0]
            .as_ref()
            .is_some_and(|b| b.fully_contains(addr, sz))
        {
            return true;
        }
        for i in 1..self.bufs.len() {
            if self.bufs[i]
                .as_ref()
                .is_some_and(|b| b.fully_contains(addr, sz))
            {
                self.bufs[..=i].rotate_right(1);
                self.last_addr = u64::MAX;
                self.last_size = 0;
                self.last_sync_size = 0;
                return true;
            }
        }
        false
    }

    /// Returns `true` when this slot holds a live cached buffer for `cache_gen`
    /// whose pointer does NOT match `target_ptr` (allowing O(1) skip when only
    /// `target_ptr` received a `force_dirty` inside the same sequence number).
    #[inline]
    fn is_clean_for_other_ptr(&self, cache_gen: u64, target_ptr: usize) -> bool {
        if target_ptr == 0 || self.cache_gen != Some(cache_gen) || self.last_addr == u64::MAX {
            return false;
        }
        self.bufs[0]
            .as_ref()
            .is_some_and(|b| (Arc::as_ptr(b) as usize) != target_ptr && !b.has_virtual_deps())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &mut self,
        range: &MultiRange,
        buffer_cache: &BufferCache,
        phys_buf_cache: &mut [Option<Arc<Buffer>>; PHYS_BUF_CACHE_LEN],
        stage: BufferStage,
        is_write: bool,
        aligned: bool,
        bound_kind: u8,
        cache_gen: u64,
        cur_seq: i32,
        sync_limit: u64,
    ) -> BufferRange {
        if range.count() == 1 && !is_write {
            let sub = range.get_sub_range(0);
            let addr = sub.address();
            if addr == PTE_UNMAPPED {
                return BufferRange::EMPTY;
            }
            let sz = sub.size();
            let sync_sz = sz.min(sync_limit);
            if self.cache_gen == Some(cache_gen) && self.promote_matching(addr, sz) {
                if let Some(ref buf) = self.bufs[0] {
                    // Generations are sampled before checking the dirty state
                    // they guard (see `Buffer::publish_force_dirty`).
                    let fdg = buf.force_dirty_gen();
                    let gfdg = buf.granular_fdg();
                    let same_range = self.last_addr == addr
                        && self.last_size == sz
                        && self.sync_seq == cur_seq
                        && !buf.has_virtual_deps();
                    let sync_covered = same_range && self.last_sync_size >= sync_sz;
                    if sync_covered && self.force_dirty_gen == fdg {
                        if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                            CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                        }
                        return self.range;
                    }
                    // A slot that moved to another range of its buffer, or that
                    // a new sequence number or an unrelated inline update made
                    // look stale, usually still has nothing to upload.
                    let synced = buf.is_synced_for_seq(addr, sync_sz, cur_seq);
                    if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                        if synced {
                            CBUF_PROF_UBO_FAST_HIT.fetch_add(1, Ordering::Relaxed);
                        } else {
                            CBUF_PROF_UBO_SYNC_HIT.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    if !synced {
                        if sync_covered && self.granular_fdg == gfdg {
                            if sync_sz != 0 {
                                buf.sync_inline_dirty_only(addr, sync_sz);
                            }
                            self.force_dirty_gen = fdg;
                            return self.range;
                        }
                        buf.copy_from_dependant_virtual_buffers();
                        if sync_sz != 0 {
                            buf.synchronize_memory(addr, sync_sz);
                        }
                    }
                    if self.last_addr != addr || self.last_size != sz {
                        self.range = if aligned {
                            buf.get_range_aligned(addr, sz, false)
                        } else {
                            buf.get_range(addr, sz, false)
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
                    return self.range;
                }
            }
            let h = phys_buf_hash(addr);
            if let Some(ref buf) = phys_buf_cache[h] {
                if buf.fully_contains(addr, sz) {
                    buf.mark_bound_kind(bound_kind);
                    let fdg = buf.force_dirty_gen();
                    let gfdg = buf.granular_fdg();
                    let synced = buf.is_synced_for_seq(addr, sync_sz, cur_seq);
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
                        }
                    }
                    let resolved = if aligned {
                        buf.get_range_aligned(addr, sz, false)
                    } else {
                        buf.get_range(addr, sz, false)
                    };
                    self.force_dirty_gen = fdg;
                    self.granular_fdg = gfdg;
                    if self.cache_gen == Some(cache_gen) {
                        self.bufs[3] = Some(Arc::clone(buf));
                        self.bufs.rotate_right(1);
                    } else {
                        for slot in &mut self.bufs[1..] {
                            *slot = None;
                        }
                        self.bufs[0] = Some(Arc::clone(buf));
                    }
                    self.range = resolved;
                    self.last_addr = addr;
                    self.last_size = sz;
                    self.last_sync_size = sync_sz;
                    self.cache_gen = Some(cache_gen);
                    self.sync_seq = cur_seq;
                    return resolved;
                }
            }
            if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
                CBUF_PROF_UBO_CACHE_MISS.fetch_add(1, Ordering::Relaxed);
            }
            let (resolved, buf) = buffer_cache
                .get_buffer_range_with_arc_sync(addr, sz, sync_sz, stage, false, aligned);
            buf.mark_bound_kind(bound_kind);
            phys_buf_cache[h] = Some(Arc::clone(&buf));
            self.force_dirty_gen = buf.force_dirty_gen();
            self.granular_fdg = buf.granular_fdg();
            if self.cache_gen == Some(cache_gen) {
                self.bufs[3] = Some(buf);
                self.bufs.rotate_right(1);
            } else {
                for slot in &mut self.bufs[1..] {
                    *slot = None;
                }
                self.bufs[0] = Some(buf);
            }
            self.range = resolved;
            self.last_addr = addr;
            self.last_size = sz;
            self.last_sync_size = sync_sz;
            self.cache_gen = Some(cache_gen);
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
                ) {
                    return resolved;
                }
            }
        }
        if !aligned && ryujinx_common::performance_counter::perf_prof::enabled() {
            CBUF_PROF_UBO_MULTI.fetch_add(1, Ordering::Relaxed);
        }
        self.invalidate();
        if aligned {
            buffer_cache.get_buffer_range_aligned_from_multi(range, stage, is_write)
        } else {
            buffer_cache.get_buffer_range_from_multi(range, stage, is_write)
        }
    }

    #[inline]
    fn sync_only(
        &mut self,
        range: &MultiRange,
        buffer_cache: &BufferCache,
        cache_gen: u64,
        cur_seq: i32,
        sync_limit: u64,
    ) {
        if range.count() == 1 && self.cache_gen == Some(cache_gen) {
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
                    let same_range = self.last_addr == addr
                        && self.last_size == sz
                        && self.sync_seq == cur_seq
                        && !buf.has_virtual_deps();
                    let sync_covered = same_range && self.last_sync_size >= sync_sz;
                    if sync_covered && self.force_dirty_gen == fdg {
                        return;
                    }
                    if !buf.is_synced_for_seq(addr, sync_sz, cur_seq) {
                        if sync_covered && self.granular_fdg == gfdg {
                            if sync_sz != 0 {
                                buf.sync_inline_dirty_only(addr, sync_sz);
                            }
                            self.force_dirty_gen = fdg;
                            return;
                        }
                        if sync_sz != 0 {
                            buf.copy_from_dependant_virtual_buffers();
                            buf.synchronize_memory(addr, sync_sz);
                        }
                    }
                    self.last_sync_size = if same_range {
                        self.last_sync_size.max(sync_sz)
                    } else {
                        sync_sz
                    };
                    self.sync_seq = cur_seq;
                    self.force_dirty_gen = fdg;
                    self.granular_fdg = gfdg;
                    return;
                }
            }
        }
        buffer_cache.synchronize_buffer_range_from_multi(range);
    }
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
        let mut set = Self::default();
        for assignment in assignments {
            let binding = usize::try_from(assignment.binding).unwrap_or(usize::MAX);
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
}

// ---------------------------------------------------------------------------
// BuffersPerStage
// ---------------------------------------------------------------------------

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
            unaligned: vec![false; count],
            count: 0,
        }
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
        self.volatile_slots != 0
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

    fn invalidate_cache(&mut self) {
        for slot in &mut self.cached {
            slot.invalidate();
        }
        self.last_bound_host.fill((-1, BufferRange::EMPTY));
        self.dirty_slots = u32::MAX;
    }

    fn clear_last_bound_host(&mut self) {
        self.last_bound_host.fill((-1, BufferRange::EMPTY));
        self.dirty_slots = u32::MAX;
    }

    fn set_bindings(&mut self, descriptors: &[BufferDescriptor]) -> bool {
        self.set_bindings_with_sizes(descriptors, None)
    }

    fn set_bindings_with_sizes(
        &mut self,
        descriptors: &[BufferDescriptor],
        ubo_used_sizes: Option<&[u32]>,
    ) -> bool {
        let new_count = descriptors.len();
        let old_count = self.count;
        let mut any_dirty = false;
        let common = old_count.min(new_count);
        for i in 0..new_count {
            let desc = descriptors[i];
            let new_limit = ubo_used_sizes
                .and_then(|sizes| {
                    usize::try_from(desc.binding)
                        .ok()
                        .and_then(|b| sizes.get(b).copied())
                })
                .filter(|&sz| sz > 0 && sz < 65536)
                .map_or(u64::MAX, u64::from);
            let desc_changed = i >= common
                || self.bindings[i].binding != desc.binding
                || self.bindings[i].slot != desc.slot;
            let limit_grew = i >= common || new_limit > self.sync_limits[i];
            self.bindings[i] = desc;
            self.sync_limits[i] = new_limit;
            if desc_changed {
                self.last_bound_host[i] = (-1, BufferRange::EMPTY);
            }
            if desc_changed || limit_grew {
                self.mark_slot_dirty(desc.slot as usize);
                any_dirty = true;
            }
        }
        if new_count < old_count {
            for i in new_count..old_count {
                self.last_bound_host[i] = (-1, BufferRange::EMPTY);
                self.sync_limits[i] = u64::MAX;
            }
        }
        self.count = new_count;
        any_dirty
    }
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

/// Type-erased callback invoked at commit time to attach a resolved
/// [`BufferRange`] to its target buffer texture (or texture/image array slot).
pub type BufferStorageSetter = Box<dyn FnOnce(BufferRange) + Send + Sync>;

/// Orchestrates buffer creation, binding, and synchronization for one GPU
/// channel's compute and graphics pipelines.
pub struct BufferManager {
    // -- Unaligned storage tracking --
    unaligned_storage_buffers: i32,

    /// Whether transform feedback outputs are active.
    pub has_transform_feedback_outputs: bool,

    // -- Bound state --
    index_buffer: IndexBuffer,
    index_buffer_cached: CachedSlot,
    last_ib_va: (u64, u64, u64, u64),
    last_bound_ib: Option<(BufferRange, IndexType)>,
    vertex_buffers: Vec<VertexBuffer>,
    vertex_buffers_cached: Vec<CachedSlot>,
    last_vb_va: [(u64, u64, u64, u64); constants::TOTAL_VERTEX_BUFFERS],
    last_bound_vbs: [VertexBufferDescriptor; constants::TOTAL_VERTEX_BUFFERS],
    last_bound_vbs_valid: bool,
    transform_feedback_buffers: Vec<BufferBounds>,

    buffer_textures: Vec<BufferTextureBinding<BufferStorageSetter>>,
    buffer_texture_arrays: Vec<BufferTextureArrayBinding<(), BufferStorageSetter>>,
    buffer_image_arrays: Vec<BufferTextureArrayBinding<(), BufferStorageSetter>>,

    ranges: Vec<BufferAssignment>,

    // -- Per-stage bindings --
    cp_storage_buffers: BuffersPerStage,
    cp_uniform_buffers: BuffersPerStage,
    gp_storage_buffers: Vec<BuffersPerStage>,
    gp_uniform_buffers: Vec<BuffersPerStage>,

    // -- Dirty flags --
    gp_storage_buffers_dirty: bool,
    gp_uniform_buffers_dirty: bool,
    gp_storage_dirty_stages: u8,
    gp_uniform_dirty_stages: u8,
    index_buffer_dirty: bool,
    vertex_buffers_dirty: bool,
    vertex_buffers_enable_mask: u32,
    transform_feedback_buffers_dirty: bool,
    rebind: bool,
    /// Like `rebind`, for the host bindings remembered by the compute stage.
    rebind_compute: bool,
    /// Whether a compute dispatch ran since the last graphics commit, so that
    /// all bound buffers have to be checked for data to synchronize again.
    dispatched: bool,
    /// Whether transform feedback writes have to be reported again, because a
    /// compute dispatch ran since they last were.
    transform_feedback_written: bool,
    /// Last observed [`BufferCache::generation`] so buffer merges/replacements
    /// automatically force a full rebind across all stages.
    last_cache_generation: u64,
    /// Channel-wide 256-entry direct-mapped cache of live physical `Arc<Buffer>`s
    /// for the current `last_cache_generation`, avoiding `BufferCache` locks and
    /// `NonOverlappingRangeList` binary searches when a slot cycles >4 buffers.
    phys_buf_cache: Box<[Option<Arc<Buffer>>; PHYS_BUF_CACHE_LEN]>,
    /// Last sequence numbers and per-kind force-dirty generations synchronized,
    /// enabling O(1) skip of unaffected buffer kinds on inline UBO updates.
    last_synced_seq: i32,
    last_synced_seq_ib: i32,
    last_synced_fdg_ib: u64,
    last_synced_fdg_vb: u64,
    last_synced_fdg_ssbo: u64,
    last_synced_fdg_ubo: u64,
    last_synced_fdg_tf: u64,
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
            index_buffer_cached: CachedSlot::default(),
            last_ib_va: (u64::MAX, 0, u64::MAX, u64::MAX),
            last_bound_ib: None,
            vertex_buffers: (0..constants::TOTAL_VERTEX_BUFFERS)
                .map(|_| VertexBuffer {
                    range: MultiRange::single(PTE_UNMAPPED, 0),
                    stride: 0,
                    divisor: 0,
                })
                .collect(),
            vertex_buffers_cached: vec![CachedSlot::default(); constants::TOTAL_VERTEX_BUFFERS],
            last_vb_va: [(u64::MAX, 0, u64::MAX, u64::MAX); constants::TOTAL_VERTEX_BUFFERS],
            last_bound_vbs: [VertexBufferDescriptor {
                buffer: BufferRange::EMPTY,
                stride: 0,
                divisor: 0,
            }; constants::TOTAL_VERTEX_BUFFERS],
            last_bound_vbs_valid: false,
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
            ranges: vec![
                BufferAssignment::new(0, BufferRange::EMPTY);
                constants::TOTAL_GP_UNIFORM_BUFFERS * constants::SHADER_STAGES
            ],
            cp_storage_buffers: BuffersPerStage::new(constants::TOTAL_CP_STORAGE_BUFFERS),
            cp_uniform_buffers: BuffersPerStage::new(constants::TOTAL_CP_UNIFORM_BUFFERS),
            gp_storage_buffers: gp_storage,
            gp_uniform_buffers: gp_uniform,
            gp_storage_buffers_dirty: false,
            gp_uniform_buffers_dirty: false,
            gp_storage_dirty_stages: 0,
            gp_uniform_dirty_stages: 0,
            index_buffer_dirty: false,
            vertex_buffers_dirty: false,
            vertex_buffers_enable_mask: 0,
            transform_feedback_buffers_dirty: false,
            rebind: false,
            rebind_compute: false,
            dispatched: false,
            transform_feedback_written: false,
            last_cache_generation: 0,
            phys_buf_cache: Box::new([const { None }; PHYS_BUF_CACHE_LEN]),
            last_synced_seq: i32::MIN,
            last_synced_seq_ib: i32::MIN,
            last_synced_fdg_ib: 0,
            last_synced_fdg_vb: 0,
            last_synced_fdg_ssbo: 0,
            last_synced_fdg_ubo: 0,
            last_synced_fdg_tf: 0,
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

    /// Translates `[gpu_va, gpu_va + size)` using the O(1) contiguous path
    /// (with `phys_buf_cache` lookup) when all pages are physically contiguous,
    /// and falls back to [`BufferCache::translate_and_create_multi_buffers`]
    /// when a guest virtual buffer spans non-contiguous physical pages or has a
    /// trailing unmapped tail.
    #[inline]
    fn translate_buffer_range(
        &self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
    ) -> MultiRange {
        if gpu_va == 0 {
            return MultiRange::single(PTE_UNMAPPED, size);
        }
        if size == 0 {
            return buffer_cache.translate_and_create_buffer(memory_manager, gpu_va, 0, stage);
        }
        let cache_gen = buffer_cache.generation();
        if usize::try_from(size).is_ok_and(|sz| memory_manager.is_contiguous(gpu_va, sz)) {
            let pa = memory_manager.translate(gpu_va);
            if pa == PTE_UNMAPPED {
                MultiRange::single(PTE_UNMAPPED, size)
            } else if self.last_cache_generation == cache_gen
                && self.phys_buf_cache[phys_buf_hash(pa)]
                    .as_ref()
                    .is_some_and(|b| b.fully_contains(pa, size))
            {
                MultiRange::single(pa, size)
            } else {
                buffer_cache.create_buffer(pa, size, stage);
                MultiRange::single(pa, size)
            }
        } else {
            buffer_cache.translate_and_create_multi_buffers(memory_manager, gpu_va, size, stage)
        }
    }

    // -----------------------------------------------------------------------
    // Index buffer
    // -----------------------------------------------------------------------

    /// Set the index buffer from a GPU virtual address.
    pub fn set_index_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        index_type: IndexType,
    ) {
        let remap_gen = memory_manager.remap_generation();
        let cache_gen = buffer_cache.generation();
        let key = (gpu_va, size, remap_gen, cache_gen);
        if self.last_ib_va == key {
            if self.index_buffer.index_type != index_type {
                self.index_buffer.index_type = index_type;
                self.index_buffer_dirty = true;
            }
            return;
        }
        let range = self.translate_buffer_range(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            BufferStage::IndexBuffer,
        );
        self.last_ib_va = (gpu_va, size, remap_gen, buffer_cache.generation());

        if self.index_buffer.range != range {
            self.index_buffer.range = range;
            self.index_buffer_cached.invalidate_range();
            self.index_buffer_dirty = true;
        }
        if self.index_buffer.index_type != index_type {
            self.index_buffer.index_type = index_type;
            self.index_buffer_dirty = true;
        }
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
        self.index_buffer_dirty = true;
    }

    // -----------------------------------------------------------------------
    // Vertex buffers
    // -----------------------------------------------------------------------

    /// Set a vertex buffer from a GPU virtual address.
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
    ) {
        let remap_gen = memory_manager.remap_generation();
        let cache_gen = buffer_cache.generation();
        let key = (gpu_va, size, remap_gen, cache_gen);
        if self.last_vb_va[index] == key {
            let vb = &mut self.vertex_buffers[index];
            if vb.stride != stride || vb.divisor != divisor {
                vb.stride = stride;
                vb.divisor = divisor;
                self.vertex_buffers_dirty = true;
            }
            return;
        }
        let range = self.translate_buffer_range(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            BufferStage::VertexBuffer,
        );
        self.last_vb_va[index] = (gpu_va, size, remap_gen, buffer_cache.generation());

        let unmapped = range.is_unmapped();
        let vb = &mut self.vertex_buffers[index];
        let mut changed = false;
        if vb.range != range {
            vb.range = range;
            self.vertex_buffers_cached[index].invalidate_range();
            changed = true;
        }
        if vb.stride != stride || vb.divisor != divisor {
            vb.stride = stride;
            vb.divisor = divisor;
            changed = true;
        }
        if changed {
            self.vertex_buffers_dirty = true;
        }

        if unmapped {
            self.vertex_buffers_enable_mask &= !(1u32 << index);
        } else {
            self.vertex_buffers_enable_mask |= 1u32 << index;
        }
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

    /// Set a compute storage buffer.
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
    ) {
        let raw_gpu_va = gpu_va;
        let raw_size = size;
        let remap_gen = memory_manager.remap_generation();
        let key = (raw_gpu_va, raw_size, remap_gen, buffer_cache.generation());
        if self.cp_storage_buffers.last_ubo_va[index] == key {
            self.cp_storage_buffers.set_flags(index, flags);
            return;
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

        let range = buffer_cache.translate_and_create_multi_buffers(
            memory_manager,
            gpu_va,
            size,
            BufferStage::Compute,
        );
        self.cp_storage_buffers.last_ubo_va[index] =
            (raw_gpu_va, raw_size, remap_gen, buffer_cache.generation());

        self.cp_storage_buffers.set_bounds(index, range, flags);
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
        let key = (gpu_va, size, remap_gen, buffer_cache.generation());
        if self.cp_uniform_buffers.last_ubo_va[index] == key {
            return;
        }
        let range = self.translate_buffer_range(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            BufferStage::Compute,
        );
        self.cp_uniform_buffers.last_ubo_va[index] =
            (gpu_va, size, remap_gen, buffer_cache.generation());

        self.cp_uniform_buffers
            .set_bounds(index, range, BufferUsageFlags::empty());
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
        let cache_gen = buffer_cache.generation();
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

        let range = buffer_cache.translate_and_create_multi_buffers(
            memory_manager,
            gpu_va,
            size,
            BufferStage::from_graphics_stage_index(stage),
        );
        self.gp_storage_buffers[stage].last_ubo_va[index] =
            (raw_gpu_va, raw_size, remap_gen, buffer_cache.generation());

        if self.gp_storage_buffers[stage].set_bounds(index, range, flags) {
            self.gp_storage_dirty_stages |= 1u8 << stage;
            self.gp_storage_buffers_dirty = true;
        }
    }

    /// Set a graphics uniform buffer.
    pub fn set_graphics_uniform_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        stage: usize,
        index: usize,
        gpu_va: u64,
        size: u64,
    ) {
        let remap_gen = memory_manager.remap_generation();
        let cache_gen = buffer_cache.generation();
        let key = (gpu_va, size, remap_gen, cache_gen);
        if self.gp_uniform_buffers[stage].last_ubo_va[index] == key {
            return;
        }
        let range = self.translate_buffer_range(
            buffer_cache,
            memory_manager,
            gpu_va,
            size,
            BufferStage::from_graphics_stage_index(stage),
        );
        self.gp_uniform_buffers[stage].last_ubo_va[index] =
            (gpu_va, size, remap_gen, buffer_cache.generation());

        if self.gp_uniform_buffers[stage].set_bounds(index, range, BufferUsageFlags::empty()) {
            self.gp_uniform_dirty_stages |= 1u8 << stage;
            self.gp_uniform_buffers_dirty = true;
        }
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
        self.cp_storage_buffers
            .set_bindings(&bindings.storage_buffer_bindings[0]);
        self.cp_uniform_buffers
            .set_bindings(&bindings.constant_buffer_bindings[0]);
    }

    /// Set graphics buffer binding descriptors.
    pub fn set_graphics_buffer_bindings(&mut self, bindings: &CachedShaderBindings) {
        self.set_graphics_buffer_bindings_with_sizes(bindings, None);
    }

    /// Set graphics buffer binding descriptors with optional per-binding static
    /// uniform-buffer synchronization byte limits from SPIR-V analysis.
    pub fn set_graphics_buffer_bindings_with_sizes(
        &mut self,
        bindings: &CachedShaderBindings,
        ubo_used_sizes: Option<&[u32]>,
    ) {
        let mut s_mask = 0u8;
        let mut u_mask = 0u8;
        for i in 0..constants::SHADER_STAGES {
            if self.gp_storage_buffers[i].set_bindings(&bindings.storage_buffer_bindings[i]) {
                s_mask |= 1u8 << i;
            }
            if self.gp_uniform_buffers[i]
                .set_bindings_with_sizes(&bindings.constant_buffer_bindings[i], ubo_used_sizes)
            {
                u_mask |= 1u8 << i;
            }
        }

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

    /// Drop everything that was resolved against an older buffer cache
    /// generation and bind it again.
    fn check_cache_generation(&mut self, cache_gen: u64) {
        if self.last_cache_generation == cache_gen {
            return;
        }
        self.last_cache_generation = cache_gen;
        self.phys_buf_cache.fill(None);
        self.index_buffer_cached.invalidate();
        for slot in &mut self.vertex_buffers_cached {
            slot.invalidate();
        }
        for stage in &mut self.gp_storage_buffers {
            stage.invalidate_cache();
        }
        for stage in &mut self.gp_uniform_buffers {
            stage.invalidate_cache();
        }
        self.cp_storage_buffers.invalidate_cache();
        self.cp_uniform_buffers.invalidate_cache();
        self.rebind();
    }

    /// Bind the graphics buffers again whose host bindings a compute commit just
    /// replaced by `storage` and `uniform`, and those that depend on what the
    /// dispatch does.
    fn restore_graphics_after_compute(
        &mut self,
        storage: &HostBindingSet,
        uniform: &HostBindingSet,
    ) {
        self.dispatched = true;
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
        if self.index_buffer.range.count() > 1 {
            self.index_buffer_dirty = true;
        }
        let vb_mask = self.vertex_buffers_enable_mask;
        if self
            .vertex_buffers
            .iter()
            .enumerate()
            .any(|(i, vb)| (vb_mask >> i) & 1 != 0 && vb.range.count() > 1)
        {
            self.vertex_buffers_dirty = true;
        }
    }

    /// Bind all compute buffers again on the next dispatch.
    ///
    /// Has to be called after assigning uniform or storage buffers directly on
    /// the host pipeline, unless [`Self::rebind`] is called anyway.
    pub const fn rebind_compute(&mut self) {
        self.rebind_compute = true;
    }

    // -----------------------------------------------------------------------
    // Commit compute bindings
    // -----------------------------------------------------------------------

    /// Commit compute bindings to the host pipeline (and flush `SupportBuffer` UBO).
    pub fn commit_compute_bindings<R: Renderer>(
        &mut self,
        renderer: &R,
        buffer_cache: &BufferCache,
        support_buffer_updater: &mut super::support_buffer_updater::SupportBufferUpdater,
    ) {
        let cache_gen = buffer_cache.generation();
        self.check_cache_generation(cache_gen);
        if std::mem::take(&mut self.rebind_compute) {
            self.cp_storage_buffers.clear_last_bound_host();
            self.cp_uniform_buffers.clear_last_bound_host();
        }
        let cur_seq = buffer_cache.sequence_number();
        let pipeline = renderer.pipeline();
        let storage_count = Self::bind_buffers_single(
            &mut self.ranges,
            pipeline,
            buffer_cache,
            &mut self.phys_buf_cache,
            &mut self.cp_storage_buffers,
            true,
            cache_gen,
            cur_seq,
        );
        let storage = HostBindingSet::from_assignments(&self.ranges[..storage_count]);
        let uniform_count = Self::bind_buffers_single(
            &mut self.ranges,
            pipeline,
            buffer_cache,
            &mut self.phys_buf_cache,
            &mut self.cp_uniform_buffers,
            false,
            cache_gen,
            cur_seq,
        );
        let uniform = HostBindingSet::from_assignments(&self.ranges[..uniform_count]);

        self.commit_buffer_texture_bindings(buffer_cache);
        support_buffer_updater.commit(renderer);

        self.restore_graphics_after_compute(&storage, &uniform);
    }

    // -----------------------------------------------------------------------
    // Commit graphics bindings
    // -----------------------------------------------------------------------

    /// Commit graphics bindings to the host pipeline (and flush `SupportBuffer` UBO).
    pub fn commit_graphics_bindings<R: Renderer>(
        &mut self,
        renderer: &R,
        buffer_cache: &BufferCache,
        capabilities: &Capabilities,
        indexed: bool,
        support_buffer_updater: &mut super::support_buffer_updater::SupportBufferUpdater,
    ) {
        let cache_gen = buffer_cache.generation();
        self.check_cache_generation(cache_gen);
        let rebind = self.rebind;
        if rebind {
            self.last_bound_ib = None;
            self.last_bound_vbs_valid = false;
            for stage in &mut self.gp_storage_buffers {
                stage.clear_last_bound_host();
            }
            for stage in &mut self.gp_uniform_buffers {
                stage.clear_last_bound_host();
            }
        }
        let cur_seq = buffer_cache.sequence_number();
        let (fdg_ib, fdg_vb, fdg_ssbo, fdg_ubo, fdg_tf) =
            super::buffer::global_buffer_fdg_by_kind();
        let dispatched = std::mem::take(&mut self.dispatched);
        if dispatched {
            // Also covers an indexed draw that only follows after others.
            self.last_synced_seq_ib = cur_seq.wrapping_sub(1);
        }
        let seq_changed = rebind || dispatched || self.last_synced_seq != cur_seq;
        let need_sync_ib =
            rebind || self.last_synced_seq_ib != cur_seq || self.last_synced_fdg_ib != fdg_ib;
        let need_sync_vb = seq_changed || self.last_synced_fdg_vb != fdg_vb;
        let need_sync_ssbo = seq_changed || self.last_synced_fdg_ssbo != fdg_ssbo;
        let need_sync_ubo = seq_changed || self.last_synced_fdg_ubo != fdg_ubo;
        let need_sync_tf = seq_changed || self.last_synced_fdg_tf != fdg_tf;
        // When only a single UBO buffer received `force_dirty` inside the same
        // sequence number, skip syncing bound UBO slots belonging to other buffers.
        let single_dirty_ubo_ptr =
            if !seq_changed && fdg_ubo.wrapping_sub(self.last_synced_fdg_ubo) == 1 {
                super::buffer::last_ubo_force_dirty_ptr()
            } else {
                0
            };
        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        if prof {
            CBUF_PROF_COMMITS.fetch_add(1, Ordering::Relaxed);
            if seq_changed {
                CBUF_PROF_SYNC_ALL.fetch_add(1, Ordering::Relaxed);
            }
        }
        let pipeline = renderer.pipeline();
        // -- Index buffer --
        if indexed {
            if self.index_buffer_dirty || rebind {
                self.index_buffer_dirty = false;

                if !self.index_buffer.range.is_unmapped() {
                    let buffer = self.index_buffer_cached.resolve(
                        &self.index_buffer.range,
                        buffer_cache,
                        &mut self.phys_buf_cache,
                        BufferStage::IndexBuffer,
                        false,
                        false,
                        BOUND_KIND_IB,
                        cache_gen,
                        cur_seq,
                        u64::MAX,
                    );
                    let key = Some((buffer, self.index_buffer.index_type));
                    if self.last_bound_ib != key {
                        self.last_bound_ib = key;
                        pipeline.set_index_buffer(buffer, self.index_buffer.index_type);
                    }
                }
            } else if need_sync_ib && !self.index_buffer.range.is_unmapped() {
                self.index_buffer_cached.sync_only(
                    &self.index_buffer.range,
                    buffer_cache,
                    cache_gen,
                    cur_seq,
                    u64::MAX,
                );
            }
            self.last_synced_seq_ib = cur_seq;
            self.last_synced_fdg_ib = fdg_ib;
        } else if rebind {
            self.index_buffer_dirty = true;
        }

        // -- Vertex buffers --
        let vb_mask = self.vertex_buffers_enable_mask;

        if self.vertex_buffers_dirty || rebind {
            self.vertex_buffers_dirty = false;

            let mut vb_descs = [VertexBufferDescriptor {
                buffer: BufferRange::EMPTY,
                stride: 0,
                divisor: 0,
            }; constants::TOTAL_VERTEX_BUFFERS];

            for index in 0..constants::TOTAL_VERTEX_BUFFERS {
                if (vb_mask >> index) == 0 {
                    break;
                }

                let vb = &self.vertex_buffers[index];
                if vb.range.is_unmapped() {
                    continue;
                }

                let buffer = self.vertex_buffers_cached[index].resolve(
                    &vb.range,
                    buffer_cache,
                    &mut self.phys_buf_cache,
                    BufferStage::VertexBuffer,
                    false,
                    false,
                    BOUND_KIND_VB,
                    cache_gen,
                    cur_seq,
                    u64::MAX,
                );

                vb_descs[index] = VertexBufferDescriptor {
                    buffer,
                    stride: vb.stride,
                    divisor: vb.divisor,
                };
            }

            if !self.last_bound_vbs_valid || self.last_bound_vbs != vb_descs {
                self.last_bound_vbs = vb_descs;
                self.last_bound_vbs_valid = true;
                pipeline.set_vertex_buffers(&vb_descs);
            }
        } else if need_sync_vb {
            for index in 0..constants::TOTAL_VERTEX_BUFFERS {
                if (vb_mask >> index) == 0 {
                    break;
                }
                let vb = &self.vertex_buffers[index];
                if vb.range.is_unmapped() {
                    continue;
                }
                self.vertex_buffers_cached[index].sync_only(
                    &vb.range,
                    buffer_cache,
                    cache_gen,
                    cur_seq,
                    u64::MAX,
                );
            }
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
                self.cp_storage_buffers
                    .forget_host_bindings(&HostBindingSet::from_assignments(&buffers));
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
        if self.gp_storage_buffers_dirty || rebind {
            let stage_mask = if rebind || need_sync_ssbo {
                (1u8 << constants::SHADER_STAGES) - 1
            } else {
                self.gp_storage_dirty_stages
            };
            self.gp_storage_buffers_dirty = false;
            self.gp_storage_dirty_stages = 0;
            let bound = Self::bind_buffers_multi(
                &mut self.ranges,
                pipeline,
                buffer_cache,
                &mut self.phys_buf_cache,
                &mut self.gp_storage_buffers,
                true,
                cache_gen,
                cur_seq,
                stage_mask,
                need_sync_ssbo,
                0,
            );
            if bound != 0 && self.cp_storage_buffers.count != 0 {
                self.cp_storage_buffers
                    .forget_host_bindings(&HostBindingSet::from_assignments(&self.ranges[..bound]));
            }
        } else if need_sync_ssbo {
            Self::update_buffers(
                buffer_cache,
                &mut self.gp_storage_buffers,
                cache_gen,
                cur_seq,
                0,
            );
        }

        let t_ubo = prof.then(std::time::Instant::now);
        // -- Uniform buffers --
        if self.gp_uniform_buffers_dirty || rebind {
            let stage_mask = if rebind || need_sync_ubo {
                (1u8 << constants::SHADER_STAGES) - 1
            } else {
                self.gp_uniform_dirty_stages
            };
            self.gp_uniform_buffers_dirty = false;
            self.gp_uniform_dirty_stages = 0;
            let bound = Self::bind_buffers_multi(
                &mut self.ranges,
                pipeline,
                buffer_cache,
                &mut self.phys_buf_cache,
                &mut self.gp_uniform_buffers,
                false,
                cache_gen,
                cur_seq,
                stage_mask,
                need_sync_ubo,
                single_dirty_ubo_ptr,
            );
            if bound != 0 && self.cp_uniform_buffers.count != 0 {
                self.cp_uniform_buffers
                    .forget_host_bindings(&HostBindingSet::from_assignments(&self.ranges[..bound]));
            }
        } else if need_sync_ubo {
            Self::update_buffers(
                buffer_cache,
                &mut self.gp_uniform_buffers,
                cache_gen,
                cur_seq,
                single_dirty_ubo_ptr,
            );
        }

        if let Some(t) = t_ubo {
            CBUF_PROF_UBO_NS.fetch_add(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(0),
                Ordering::Relaxed,
            );
        }
        if !self.buffer_textures.is_empty()
            || !self.buffer_texture_arrays.is_empty()
            || !self.buffer_image_arrays.is_empty()
        {
            self.commit_buffer_texture_bindings(buffer_cache);
        }
        support_buffer_updater.commit(renderer);

        self.last_synced_seq = cur_seq;
        self.last_synced_fdg_vb = fdg_vb;
        self.last_synced_fdg_ssbo = fdg_ssbo;
        self.last_synced_fdg_ubo = fdg_ubo;
        self.last_synced_fdg_tf = fdg_tf;
        self.rebind = false;
    }

    // -----------------------------------------------------------------------
    // Internal: bind buffers (multi-stage)
    // -----------------------------------------------------------------------

    /// Returns the number of assignments made, which are left in `ranges_buf`.
    #[allow(clippy::too_many_arguments)]
    fn bind_buffers_multi<P: Pipeline>(
        ranges_buf: &mut [BufferAssignment],
        pipeline: &P,
        buffer_cache: &BufferCache,
        phys_buf_cache: &mut [Option<Arc<Buffer>>; PHYS_BUF_CACHE_LEN],
        bindings: &mut [BuffersPerStage],
        is_storage: bool,
        cache_gen: u64,
        cur_seq: i32,
        stage_mask: u8,
        need_sync_all: bool,
        only_dirty_ptr: usize,
    ) -> usize {
        let bound_kind = if is_storage {
            BOUND_KIND_SSBO
        } else {
            BOUND_KIND_UBO
        };
        let mut ranges_count = 0usize;
        let mut mask = stage_mask;
        while mask != 0 {
            let stage_idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if stage_idx >= bindings.len() {
                break;
            }
            let buffers = &mut bindings[stage_idx];
            let raw_dirty = buffers.dirty_slots;
            let dirty_slots = if need_sync_all { u32::MAX } else { raw_dirty };
            buffers.dirty_slots = 0;
            if buffers.count == 0 || dirty_slots == 0 {
                continue;
            }
            let stage = BufferStage::from_graphics_stage_index(stage_idx);

            for i in 0..buffers.count {
                let binding_info = &buffers.bindings[i];
                let slot_idx = binding_info.slot as usize;
                if slot_idx >= buffers.buffers.len() {
                    continue;
                }
                let is_slot_dirty = slot_idx >= 32 || (raw_dirty & (1u32 << slot_idx)) != 0;
                if !need_sync_all && !is_slot_dirty {
                    continue;
                }
                let bounds = &buffers.buffers[slot_idx];

                if !bounds.is_unmapped() {
                    if !is_slot_dirty
                        && only_dirty_ptr != 0
                        && buffers.cached[slot_idx]
                            .is_clean_for_other_ptr(cache_gen, only_dirty_ptr)
                    {
                        continue;
                    }
                    let is_write = bounds.flags.contains(BufferUsageFlags::WRITE);
                    let sync_limit = buffers.sync_limits[i];
                    let range = buffers.cached[slot_idx].resolve(
                        &bounds.range,
                        buffer_cache,
                        phys_buf_cache,
                        stage,
                        is_write,
                        is_storage,
                        bound_kind,
                        cache_gen,
                        cur_seq,
                        sync_limit,
                    );

                    let key = (binding_info.binding, range);
                    if buffers.last_bound_host[i] != key {
                        buffers.last_bound_host[i] = key;
                        ranges_buf[ranges_count] =
                            BufferAssignment::new(binding_info.binding, range);
                        ranges_count += 1;
                    }
                }
            }
        }

        if ranges_count != 0 {
            if is_storage {
                pipeline.set_storage_buffers(&ranges_buf[..ranges_count]);
            } else {
                pipeline.set_uniform_buffers(&ranges_buf[..ranges_count]);
            }
        }
        ranges_count
    }

    // -----------------------------------------------------------------------
    // Internal: bind buffers (single stage)
    // -----------------------------------------------------------------------

    /// Binds the compute buffers. Every mapped one is synchronized and reported
    /// as written each time, but only changed assignments reach the pipeline.
    ///
    /// Returns the number of assignments made, which are left in `ranges_buf`.
    #[allow(clippy::too_many_arguments)]
    fn bind_buffers_single<P: Pipeline>(
        ranges_buf: &mut [BufferAssignment],
        pipeline: &P,
        buffer_cache: &BufferCache,
        phys_buf_cache: &mut [Option<Arc<Buffer>>; PHYS_BUF_CACHE_LEN],
        buffers: &mut BuffersPerStage,
        is_storage: bool,
        cache_gen: u64,
        cur_seq: i32,
    ) -> usize {
        let frame = buffer_cache.frame_number();
        let mut ranges_count = 0usize;

        for i in 0..buffers.count {
            let binding_info = &buffers.bindings[i];
            let slot_idx = binding_info.slot as usize;
            if slot_idx >= buffers.buffers.len() {
                continue;
            }
            let bounds = &buffers.buffers[slot_idx];

            if !bounds.is_unmapped() {
                let is_write = is_storage && bounds.flags.contains(BufferUsageFlags::WRITE);
                let slot = &mut buffers.cached[slot_idx];
                // No bound kind: compute checks its buffers on every dispatch,
                // without relying on the per-kind dirty generations.
                let range = slot.resolve(
                    &bounds.range,
                    buffer_cache,
                    phys_buf_cache,
                    BufferStage::Compute,
                    is_write,
                    is_storage,
                    0,
                    cache_gen,
                    cur_seq,
                    u64::MAX,
                );
                slot.touch_used_frame(frame);

                let key = (binding_info.binding, range);
                if buffers.last_bound_host[i] != key {
                    buffers.last_bound_host[i] = key;
                    ranges_buf[ranges_count] = BufferAssignment::new(binding_info.binding, range);
                    ranges_count += 1;
                }
            }
        }

        if ranges_count != 0 {
            if is_storage {
                pipeline.set_storage_buffers(&ranges_buf[..ranges_count]);
            } else {
                pipeline.set_uniform_buffers(&ranges_buf[..ranges_count]);
            }
        }
        ranges_count
    }

    // -----------------------------------------------------------------------
    // Internal: update (sync only, no rebind)
    // -----------------------------------------------------------------------

    fn update_buffers(
        buffer_cache: &BufferCache,
        bindings: &mut [BuffersPerStage],
        cache_gen: u64,
        cur_seq: i32,
        only_dirty_ptr: usize,
    ) {
        for buffers in bindings {
            for i in 0..buffers.count {
                let slot_idx = buffers.bindings[i].slot as usize;
                if slot_idx >= buffers.buffers.len() {
                    continue;
                }
                let bounds = &buffers.buffers[slot_idx];
                if bounds.is_unmapped() {
                    continue;
                }
                if only_dirty_ptr != 0
                    && buffers.cached[slot_idx].is_clean_for_other_ptr(cache_gen, only_dirty_ptr)
                {
                    continue;
                }
                buffers.cached[slot_idx].sync_only(
                    &bounds.range,
                    buffer_cache,
                    cache_gen,
                    cur_seq,
                    buffers.sync_limits[i],
                );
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

            let range = buffer_cache.get_buffer_range_from_multi(
                &binding.range,
                BufferStage::from_u8(binding.stage as u8),
                is_store,
            );

            (binding.texture)(range);
        }

        for binding in self.buffer_texture_arrays.drain(..) {
            let range =
                buffer_cache.get_buffer_range_from_multi(&binding.range, BufferStage::None, false);
            (binding.texture)(range);
        }

        for binding in self.buffer_image_arrays.drain(..) {
            let is_store = binding
                .binding_info
                .flags
                .contains(TextureUsageFlags::IMAGE_STORE);
            let range = buffer_cache.get_buffer_range_from_multi(
                &binding.range,
                BufferStage::None,
                is_store,
            );
            (binding.texture)(range);
        }
    }

    // -----------------------------------------------------------------------
    // Rebind
    // -----------------------------------------------------------------------

    /// Force all bindings to be rebound on the next commit.
    pub const fn rebind(&mut self) {
        self.rebind = true;
        self.rebind_compute = true;
    }

    /// Returns the physical memory range currently bound for vertex buffer `index`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn vertex_buffer_range(&self, index: usize) -> &MultiRange {
        &self.vertex_buffers[index].range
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
        bm.restore_graphics_after_compute(&HostBindingSet::default(), &overwritten);
        assert!(bm.dispatched);
        assert!(!bm.rebind);
        assert!(bm.last_bound_vbs_valid);
        assert!(!bm.vertex_buffers_dirty);
        assert!(!bm.gp_storage_buffers_dirty);
        assert_eq!(bm.gp_uniform_dirty_stages, 0b10);
        assert_eq!(bm.gp_uniform_buffers[0].last_bound_host[0].0, 20);
        assert_eq!(bm.gp_uniform_buffers[1].last_bound_host[0].0, -1);
    }

    #[test]
    fn write_slot_reports_every_bind_and_follows_buffer_replacement() {
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, ctx) = make_test_deps(0x20000);
        let mut cache = BufferCache::new(renderer, phys, ctx);
        cache.create_buffer(0x4000, 0x2000, BufferStage::Compute);
        let mut slot = CachedSlot::default();
        let mut phys_cache: Box<[Option<Arc<Buffer>>; PHYS_BUF_CACHE_LEN]> =
            Box::new([const { None }; PHYS_BUF_CACHE_LEN]);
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
                cache.generation(),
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
            bm.vertex_buffer_range(0),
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
}
