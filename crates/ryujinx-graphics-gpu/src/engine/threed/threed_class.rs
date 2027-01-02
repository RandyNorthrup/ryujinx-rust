// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The 3D engine class (`ThreeDClass`).
//!
//! Mirrors C# `Ryujinx.Graphics.Gpu.Engine.Threed.ThreedClass`: the engine
//! register file (with MME shadow RAM), the full `RwCallback` dispatch table
//! from the C# constructor, and the engine-level operations the draw manager
//! and the GPFIFO processor call back into (`UpdateState`, `ForceStateDirty`,
//! `PerformDeferredDraws`, `Draw`, `DrawIndirect`, `Clear`, ...).
//!
//! Design note: where the C# class captures `GpuContext`, `GpuChannel` and
//! `GPFifoClass` references at construction, the Rust port owns the engine
//! objects (`DrawState`, `SpecializationStateUpdater`, `AdvancedBlendManager`,
//! `DrawManager`, `ConstantBufferUpdater`, `StateUpdater`) and receives the
//! channel resources per call through [`StateUpdaterDeps`], plus the channel's
//! [`GPFifoClass`] by mutable reference where it is reachable (see
//! [`EngineContext::fifo_class`]). Register writes flow guest registers ->
//! shadow-checked store -> dirty tracking -> callback dispatch -> draw
//! manager -> state updater -> GAL pipeline.

use std::sync::Arc;

use ryujinx_graphics_gal::{
    BufferRange, Capabilities, CounterType, Pipeline, PrimitiveTopology, Renderer,
};
use ryujinx_memory::range::MultiRange;

use core::mem::offset_of;

use crate::engine::device_state_with_shadow::{DeviceStateWithShadow, SHADOW_TRACKED_START};
use crate::engine::gpfifo::gpfifo_class::{GPFifoClass, InlineFifoKind};
use crate::engine::gpfifo::gpfifo_device::{
    BURST_PB_CLEAN_PAGES, FifoEntryFeed, Sub0AdvanceStep, blocked_acquire_ready,
};
use crate::engine::gpfifo::gpfifo_processor::{MultiEntryBurst, PacketBurst, sub0_diag};
use crate::engine::gpfifo::{CompressedMethod, SecOp};
use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::engine::inline_to_memory::inline_to_memory_class::InlineToMemoryClass;
use crate::engine::inline_to_memory::inline_to_memory_class_state::InlineToMemoryClassState;
use crate::engine::mme::{FifoWord, MacroHleFunctionName, MacroStartResult, RegisterWindow};
use crate::engine::threed::blender::advanced_blend_manager::AdvancedBlendManager;
use crate::engine::threed::constant_buffer_updater::{
    ActiveHotUboPage, ConstantBufferUpdater, PENDING_DIRTY_SLOTS, page_64b_line_mask,
    page_bloom_bit,
};
use crate::engine::threed::draw_manager::{DrawManager, EngineContext};
use crate::engine::threed::draw_state::DrawState;
use crate::engine::threed::indirect_draw_type::IndirectDrawType;
use crate::engine::threed::render_target_update_flags::RenderTargetUpdateFlags;
use crate::engine::threed::semaphore_updater;
use crate::engine::threed::specialization_state_updater::SpecializationStateUpdater;
use crate::engine::threed::state_enums::Condition;
use crate::engine::threed::state_structs::{ShaderState, UniformBufferState};
use crate::engine::threed::state_updater::{StateUpdater, StateUpdaterDeps};
use crate::engine::threed::threed_class_state::ThreedClassState;
use crate::engine::types::GpuVa;
use crate::engine::{IShadowState, SetMmeShadowRamControlMode};
use crate::gpu_channel::GpuChannel;
use crate::gpu_context::{GpuContext, GuestBarrier};
use crate::image::texture_cache::TextureCache;
use crate::memory::buffer_cache::BufferCache;
use crate::memory::buffer_manager::BufferManager;
use crate::memory::support_buffer_updater::SupportBufferUpdater;
use crate::memory::{Buffer, MemoryManager};
use crate::synchronization::try_decode_syncpt_shim;

/// Lazily-borrowed channel resources for [`ThreeDClass::write_packets_with_deps`]
/// and [`ThreeDClass::try_write_fast_with_deps`].
///
/// Implementations acquire locks or `RefCell` borrows on the first call to
/// [`get`](Self::get) and reuse them for the remainder of a burst, so bursts
/// containing only plain or self-contained side-effect writes never touch
/// buffer or shared caches.
pub trait PacketFastDeps {
    /// Returns the channel's memory manager, buffer manager, buffer cache, and
    /// support-buffer updater, lazily acquiring borrows on first use.
    fn get(
        &mut self,
    ) -> (
        &MemoryManager,
        &mut BufferManager,
        &mut BufferCache,
        &mut SupportBufferUpdater,
    );
}

/// [`PacketFastDeps`] that may also lend everything that draws need, so that whole
/// sequences of draws can be made in one burst.
pub trait PacketDeps<R: Renderer + 'static>: PacketFastDeps {
    /// Returns all resources of the channel, or `None` if packets that need them have
    /// to be left to the caller.
    fn full(&mut self) -> Option<StateUpdaterDeps<'_, R>>;

    /// Returns `(memory_manager, buffer_cache, texture_cache_generation)` without
    /// constructing a full 12-field [`StateUpdaterDeps`].
    #[inline]
    fn fast_cache_gens(&mut self) -> Option<(&MemoryManager, &mut BufferCache, u64)> {
        let deps = self.full()?;
        let tex_gen = deps.texture_cache.generation();
        Some((deps.memory_manager, deps.buffer_cache, tex_gen))
    }

    /// Returns `(memory_manager, buffer_cache, texture_bucket_generation)` for
    /// the 64 MiB physical bucket containing `pa_page`, without constructing a
    /// full 12-field [`StateUpdaterDeps`].
    #[inline]
    fn fast_pb_bucket_gens(
        &mut self,
        _pa_page: u64,
    ) -> Option<(&MemoryManager, &mut BufferCache, u64)> {
        None
    }

    /// Returns `(memory_manager, guest_writes, render_target_scale)` for
    /// `CLASS_REPORT` semaphore/counter writes without locking shared caches
    /// or constructing a full [`StateUpdaterDeps`].
    #[inline]
    fn report_deps(&mut self) -> Option<(&MemoryManager, &GuestWriteJournal, f32)> {
        let deps = self.full()?;
        Some((
            deps.memory_manager,
            deps.guest_writes,
            deps.texture_manager.render_target_scale(),
        ))
    }

    /// Executes a prepared non-HLE subchannel-0 macro directly inside a
    /// subchannel-0 burst, keeping already-borrowed engine and cache guards
    /// alive. Returns `true` if handled, or `false` to break out to the caller.
    #[allow(clippy::too_many_arguments)]
    fn execute_non_hle_macro(
        &mut self,
        _threed: &mut ThreeDClass<R>,
        _fifo_class: &mut GPFifoClass,
        _macro_index: usize,
        _arg0_va: u64,
        _arg0: i32,
        _rest_va: u64,
        _rest_args: &[i32],
    ) -> bool {
        false
    }

    /// Checks whether `[va, va + byte_len)` maps to a contiguous physical range
    /// free of GPU-modified buffers and overlapping cached textures using
    /// already-held shared caches (without acquiring new locks).
    fn is_clean_gpu_va_range(&mut self, _va: u64, _byte_len: usize) -> bool {
        false
    }
}

impl<R: Renderer + 'static> PacketFastDeps for StateUpdaterDeps<'_, R> {
    #[inline]
    fn get(
        &mut self,
    ) -> (
        &MemoryManager,
        &mut BufferManager,
        &mut BufferCache,
        &mut SupportBufferUpdater,
    ) {
        (
            self.memory_manager,
            self.buffer_manager,
            self.buffer_cache,
            self.support_buffer_updater,
        )
    }
}

/// Number of 2-way sets (2048 entries total) cached as clean (zero overlapping
/// textures and either zero physical buffers or a single live unmodified
/// enclosing buffer) for lazy GPFIFO pushbuffer advances.
const PB_CLEAN_PAGE_CACHE_SETS: usize = 1024;

/// Number of distinct enclosing unmodified buffers referenced by `PbCleanEntry`
/// slots on [`ThreeDClass`] (power of two; entries survive unrelated
/// `BufferCache::removal_generation()` bumps via live `!buf.is_disposed()`).
const PB_UNMOD_BUF_SLOTS: usize = 64;

/// Sentinel `PbCleanEntry::buf_slot` / `IndirectPageEntry::buf_slot` marking a
/// strictly clean 4 KiB page (zero overlapping physical buffers and zero
/// overlapping cached textures).
const PB_STRICT_CLEAN_SLOT: u8 = u8::MAX;

/// Sentinel `PbCleanEntry::buf_slot` / `IndirectPageEntry::buf_slot` marking a
/// 4 KiB page that overlaps one or more physical buffers with zero GPU-modified
/// bytes (`!BufferCache::is_range_modified(pa_page, 0x1000)`), validated in O(1)
/// via `BufferCache::gpu_mod_gen_for_4m_bucket(pa_page)`.
const PB_PARTIAL_UNMOD_SLOT: u8 = 0xFE;

/// Sentinel `IndirectPageEntry::buf_slot`: page is known to contain a
/// GPU-modified (or mixed) indirect buffer; skip clean-page probes and go
/// straight to `BufferCache::resolve_modified_indirect_buffer`.
const PB_INDIRECT_MODIFIED: u8 = u8::MAX - 2;

/// Sentinel `IndirectPageEntry::buf_slot`: page translation is cached, but
/// whole-page buffer cleanliness has not been determined yet.
const PB_INDIRECT_UNKNOWN: u8 = u8::MAX - 3;

const _: () = assert!(
    PB_UNMOD_BUF_SLOTS < PB_INDIRECT_UNKNOWN as usize
        && PB_INDIRECT_UNKNOWN < PB_INDIRECT_MODIFIED
        && PB_INDIRECT_MODIFIED < PB_PARTIAL_UNMOD_SLOT
        && PB_PARTIAL_UNMOD_SLOT < PB_STRICT_CLEAN_SLOT
);

/// Number of MRU clean-pushbuffer entries kept behind `pb_clean_last` and
/// `pb_clean_prev` for `find_pb_clean_candidate` (8 total L0 MRU entries).
const PB_CLEAN_EXTRA_LEN: usize = 6;

/// Result of probing `ThreeDClass::indirect_page_cache` (and fallback
/// `pb_clean_pages`) for an in-page indirect-draw parameter struct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IndirectPageProbe {
    /// Whole 4 KiB page is proven free of GPU-modified buffer bytes.
    Clean,
    /// Page is cached as containing a GPU-modified (or mixed) indirect buffer
    /// with pre-translated physical byte address `pa`.
    KnownModified { pa: u64 },
    /// Page translation is cached with unknown buffer cleanliness; check
    /// `resolve_modified_indirect_buffer(pa, size)` and populate on result.
    Unknown { pa: u64 },
    /// Page was not cached (or crosses a 4 KiB boundary).
    Miss,
}

/// Direct-mapped 4 KiB indirect-draw page entry caching translation AND whole-
/// page buffer cleanliness (`PB_STRICT_CLEAN_SLOT`, `PB_PARTIAL_UNMOD_SLOT`,
/// `0..PB_UNMOD_BUF_SLOTS`, `PB_INDIRECT_UNKNOWN`, or `PB_INDIRECT_MODIFIED`).
#[derive(Clone, Copy)]
struct IndirectPageEntry {
    va_page: u64,
    pa_page: u64,
    remap_gen: u64,
    /// `BufferCache::struct_gen_for_4m_bucket(pa_page)` when
    /// `buf_slot == PB_STRICT_CLEAN_SLOT`,
    /// `BufferCache::gpu_mod_gen_for_4m_bucket(pa_page)` when
    /// `buf_slot == PB_PARTIAL_UNMOD_SLOT`, or
    /// `BufferCache::removal_generation()` when `buf_slot < PB_UNMOD_BUF_SLOTS`.
    buf_gen: u64,
    buf_slot: u8,
}

impl IndirectPageEntry {
    const EMPTY: Self = Self {
        va_page: u64::MAX,
        pa_page: crate::memory::PTE_UNMAPPED,
        remap_gen: u64::MAX,
        buf_gen: u64::MAX,
        buf_slot: PB_INDIRECT_UNKNOWN,
    };
}

/// 4-slot stack MRU cache of active hot UBO contiguous spans (256 B on stack),
/// avoiding `ConstantBufferUpdater::hot_tags` lookups and `buf.is_modified()`
/// checks across alternating CBU / VS / FS inline UBO updates.
#[derive(Clone, Copy)]
struct ActiveHotUboMru {
    slots: [ActiveHotUboPage; 4],
}

impl ActiveHotUboMru {
    const EMPTY: Self = Self {
        slots: [ActiveHotUboPage::EMPTY; 4],
    };

    #[inline]
    fn clear(&mut self) {
        self.slots = [ActiveHotUboPage::EMPTY; 4];
    }

    #[inline]
    fn is_all_empty(&self) -> bool {
        self.slots[0].is_empty()
            && self.slots[1].is_empty()
            && self.slots[2].is_empty()
            && self.slots[3].is_empty()
    }

    #[inline]
    fn invalidate_all_pending_slots(&mut self) {
        for s in &mut self.slots {
            s.invalidate_pending_slot();
        }
    }

    /// Finds a cached slot covering `[gpu_va, gpu_va + byte_size)` and swaps
    /// it into slot 0, returning `true` on hit.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn select_covering(&mut self, gpu_va: u64, byte_size: u64) -> bool {
        if self.slots[0].covers_range(gpu_va, byte_size) {
            return true;
        }
        if self.slots[1].covers_range(gpu_va, byte_size) {
            self.slots.swap(0, 1);
            return true;
        }
        if self.slots[2].covers_range(gpu_va, byte_size) {
            self.slots.swap(0, 2);
            return true;
        }
        if self.slots[3].covers_range(gpu_va, byte_size) {
            self.slots.swap(0, 3);
            return true;
        }
        false
    }

    /// Inserts a newly resolved span at slot 0, shifting prior entries down.
    #[inline]
    fn insert(&mut self, page: ActiveHotUboPage) {
        self.slots[3] = self.slots[2];
        self.slots[2] = self.slots[1];
        self.slots[1] = self.slots[0];
        self.slots[0] = page;
    }

    /// Validates all non-empty slots against `(remap_gen, tex_gen, buf_removal_gen, flush_gen)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn revalidate<R: Renderer + 'static, D: PacketDeps<R>>(
        &mut self,
        cb_updater: &ConstantBufferUpdater,
        fast_deps: &mut D,
        active_gens: (u64, u64, u64, u64),
        remap_gen: u64,
        tex_gen: u64,
        buf_removal_gen: u64,
        flush_gen: u64,
    ) {
        if active_gens == (remap_gen, tex_gen, buf_removal_gen, flush_gen) {
            return;
        }
        if active_gens.0 != remap_gen {
            self.clear();
            return;
        }
        let flush_changed = active_gens.3 != flush_gen;
        let buf_changed = active_gens.2 != buf_removal_gen;
        let tex_changed = active_gens.1 != tex_gen;
        for slot in &mut self.slots {
            if slot.is_empty() {
                continue;
            }
            if flush_changed {
                slot.invalidate_pending_slot();
            }
            if buf_changed && !cb_updater.is_active_hot_page_unmodified(slot) {
                *slot = ActiveHotUboPage::EMPTY;
                continue;
            }
            if tex_changed {
                let bkt_ok = fast_deps
                    .fast_pb_bucket_gens(slot.pa_start())
                    .is_some_and(|(_, _, tg)| tg == slot.no_tex_bucket_gen());
                if !bkt_ok {
                    *slot = ActiveHotUboPage::EMPTY;
                }
            }
        }
    }

    /// Verifies every non-empty slot is still unmodified after a draw or
    /// cache-touching inline HLE; clears all 4 slots if any check fails.
    #[inline]
    fn check_unmodified_after_op(&mut self, cb_updater: &ConstantBufferUpdater) -> bool {
        for slot in &self.slots {
            if !slot.is_empty() && !cb_updater.is_active_hot_page_unmodified(slot) {
                self.clear();
                return false;
            }
        }
        true
    }
}

/// Per-channel lightweight rate limiter for eager host sync creation after 3D
/// draws that wrote a `had_guest_readback` buffer (`pending_readback_sync`).
struct ThreedReadbackSyncPacer {
    last_instant: Option<std::time::Instant>,
    last_frame: u64,
    last_sync_number: u64,
    suppressed: u32,
}

impl ThreedReadbackSyncPacer {
    const NORMAL_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_micros(400);
    const NORMAL_MAX_SUPPRESSED: u32 = 16;
    const URGENT_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_micros(150);
    const URGENT_MAX_SUPPRESSED: u32 = 4;

    const fn new() -> Self {
        Self {
            last_instant: None,
            last_frame: u64::MAX,
            last_sync_number: u64::MAX,
            suppressed: 0,
        }
    }

    #[inline(never)]
    fn maybe_sync<R: Renderer + 'static>(&mut self, context: &GpuContext<R>) {
        let cur_frame = context.frame_number();
        let cur_sync = context.sync_number();
        if cur_sync != self.last_sync_number && self.last_instant.is_some() {
            self.last_sync_number = cur_sync;
            self.suppressed = 0;
        }
        let urgent = crate::memory::buffer::had_recent_guest_readback_stall(cur_frame, 4);
        let (min_interval, max_suppressed) = if urgent {
            (Self::URGENT_MIN_INTERVAL, Self::URGENT_MAX_SUPPRESSED)
        } else {
            (Self::NORMAL_MIN_INTERVAL, Self::NORMAL_MAX_SUPPRESSED)
        };
        let should_sync = cur_frame != self.last_frame
            || self.suppressed >= max_suppressed
            || self
                .last_instant
                .is_none_or(|t| t.elapsed() >= min_interval);
        if should_sync {
            context.create_host_sync_if_needed(crate::synchronization::HostSyncFlags::NONE);
            self.last_instant = Some(std::time::Instant::now());
            self.last_frame = cur_frame;
            self.last_sync_number = context.sync_number();
            self.suppressed = 0;
        } else {
            self.suppressed = self.suppressed.saturating_add(1);
        }
    }
}

/// Summary counts returned by [`ThreeDClass::consume_ubo_update_run`].
struct UboRunStats {
    next_index: usize,
    ubo_pkts: u64,
    hle_upd: u64,
    hle_cbu: u64,
    hle_bind: u64,
    ubo_bind_pkts: u64,
}

/// Run-local deferred register/shadow writeback buffer for
/// `UNIFORM_BUFFER_UPDATE_DATA` (`0x8e4..0x8f4`, 16 registers) inside
/// [`ThreeDClass::consume_ubo_update_run`].
///
/// Tracks the most recent `IncMethod` slice `(ptr, slot, len)` into the
/// immutable command stream `words` so consecutive overwriting `IncMethod`
/// packets skip `copy_nonoverlapping` into `vals`, materializing into `vals`
/// only on narrower/partial overlaps or `OneInc`/`NonIncMethod`/`ImmdDataMethod`
/// writes, and skipping shadow-RAM stores completely in `MethodPassthrough`.
struct DeferredUboData {
    mask: u16,
    last_inc_slot: u8,
    last_inc_len: u8,
    last_inc_ptr: *const i32,
    vals: [i32; 16],
}

impl DeferredUboData {
    #[inline]
    const fn new() -> Self {
        Self {
            mask: 0,
            last_inc_slot: 0,
            last_inc_len: 0,
            last_inc_ptr: core::ptr::null(),
            vals: [0i32; 16],
        }
    }

    #[inline]
    unsafe fn materialize_last_inc(&mut self) {
        if self.last_inc_len != 0 {
            let s = usize::from(self.last_inc_slot);
            let l = usize::from(self.last_inc_len);
            debug_assert!(s + l <= 16);
            // SAFETY: caller ensures `last_inc_ptr` remains valid for `l` `i32`s
            // and is disjoint from `self.vals`; `s + l <= 16`.
            unsafe {
                core::ptr::copy_nonoverlapping(self.last_inc_ptr, self.vals.as_mut_ptr().add(s), l);
            }
            self.mask |= (((1u32 << l) - 1) << s) as u16;
            self.last_inc_len = 0;
        }
    }

    #[inline]
    unsafe fn write_slot(&mut self, slot: usize, val: i32) {
        debug_assert!(slot < 16);
        // SAFETY: precondition forwarded to caller.
        unsafe { self.materialize_last_inc() };
        self.vals[slot] = val;
        self.mask |= 1u16 << slot;
    }

    #[inline]
    unsafe fn write_one_inc(&mut self, slot: usize, tail: &[i32]) {
        debug_assert!(!tail.is_empty() && slot + tail.len().min(2) <= 16);
        // SAFETY: precondition forwarded to caller.
        unsafe {
            self.materialize_last_inc();
            self.vals[slot] = *tail.get_unchecked(0);
            self.mask |= 1u16 << slot;
            if tail.len() > 1 {
                self.vals[slot + 1] = *tail.get_unchecked(tail.len() - 1);
                self.mask |= 1u16 << (slot + 1);
            }
        }
    }

    #[inline]
    unsafe fn write_inc(&mut self, slot: usize, tail: &[i32]) {
        if tail.is_empty() {
            return;
        }
        let new_slot = slot as u8;
        let new_len = tail.len() as u8;
        debug_assert!(usize::from(new_slot) + usize::from(new_len) <= 16);
        if self.last_inc_len != 0
            && (new_slot > self.last_inc_slot
                || new_slot + new_len < self.last_inc_slot + self.last_inc_len)
        {
            // SAFETY: precondition forwarded to caller.
            unsafe { self.materialize_last_inc() };
        }
        self.last_inc_ptr = tail.as_ptr();
        self.last_inc_slot = new_slot;
        self.last_inc_len = new_len;
    }

    #[inline]
    unsafe fn flush_to_regs(&self, regs_ptr: *mut i32, shadow_ptr: *mut i32, track_shadow: bool) {
        let inc_mask = if self.last_inc_len == 0 {
            0
        } else {
            (((1u32 << self.last_inc_len) - 1) << self.last_inc_slot) as u16
        };
        let mut dm = self.mask & !inc_mask;
        // SAFETY: caller guarantees `regs_ptr` (and `shadow_ptr` when
        // `track_shadow`) are valid for `UNIFORM_BUFFER_UPDATE_DATA_METHOD..+16`
        // and disjoint from `last_inc_ptr`.
        unsafe {
            if track_shadow {
                while dm != 0 {
                    let slot = dm.trailing_zeros() as usize;
                    dm &= dm - 1;
                    let m = UNIFORM_BUFFER_UPDATE_DATA_METHOD + slot;
                    let v = self.vals[slot];
                    *regs_ptr.add(m) = v;
                    *shadow_ptr.add(m) = v;
                }
                if self.last_inc_len != 0 {
                    let s = usize::from(self.last_inc_slot);
                    let l = usize::from(self.last_inc_len);
                    let dst_m = UNIFORM_BUFFER_UPDATE_DATA_METHOD + s;
                    core::ptr::copy_nonoverlapping(self.last_inc_ptr, regs_ptr.add(dst_m), l);
                    core::ptr::copy_nonoverlapping(self.last_inc_ptr, shadow_ptr.add(dst_m), l);
                }
            } else {
                while dm != 0 {
                    let slot = dm.trailing_zeros() as usize;
                    dm &= dm - 1;
                    let m = UNIFORM_BUFFER_UPDATE_DATA_METHOD + slot;
                    *regs_ptr.add(m) = self.vals[slot];
                }
                if self.last_inc_len != 0 {
                    let s = usize::from(self.last_inc_slot);
                    let l = usize::from(self.last_inc_len);
                    core::ptr::copy_nonoverlapping(
                        self.last_inc_ptr,
                        regs_ptr.add(UNIFORM_BUFFER_UPDATE_DATA_METHOD + s),
                        l,
                    );
                }
            }
        }
    }
}

/// Maximum number of 4 KiB pages supported by the multi-page clean pushbuffer
/// cache path (`3..=16` pages = up to 64 KiB per GPFIFO entry).
const MAX_PB_CLEAN_MULTI_PAGES: usize = 16;

/// Zero-overhead `RYUJINX_DIAG_STATS=1` miss breakdown for `pb_clean_pages`.
mod pb_clean_diag {
    use std::sync::atomic::{AtomicU64, Ordering};

    static HIT_STRICT: AtomicU64 = AtomicU64::new(0);
    static HIT_UNMOD: AtomicU64 = AtomicU64::new(0);
    static MISS_BUF_OV_UNMOD: AtomicU64 = AtomicU64::new(0);
    static MISS_BUF_OV_MOD: AtomicU64 = AtomicU64::new(0);
    static MISS_TEX_OV: AtomicU64 = AtomicU64::new(0);
    static MISS_GEN_CHG: AtomicU64 = AtomicU64::new(0);
    static MISS_COLD: AtomicU64 = AtomicU64::new(0);

    #[inline]
    pub(super) fn record_hit(is_strict: bool) {
        if is_strict {
            HIT_STRICT.fetch_add(1, Ordering::Relaxed);
        } else {
            HIT_UNMOD.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn record_miss_cause(was_present: bool) {
        if was_present {
            MISS_GEN_CHG.fetch_add(1, Ordering::Relaxed);
        } else {
            MISS_COLD.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn record_miss_buf_ov_unmod() {
        MISS_BUF_OV_UNMOD.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn record_miss_buf_ov_mod() {
        MISS_BUF_OV_MOD.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn record_miss_tex_ov() {
        MISS_TEX_OV.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn dump() {
        let hs = HIT_STRICT.swap(0, Ordering::Relaxed);
        let hu = HIT_UNMOD.swap(0, Ordering::Relaxed);
        let gen_chg = MISS_GEN_CHG.swap(0, Ordering::Relaxed);
        let cold = MISS_COLD.swap(0, Ordering::Relaxed);
        let buf_unmod = MISS_BUF_OV_UNMOD.swap(0, Ordering::Relaxed);
        let buf_mod = MISS_BUF_OV_MOD.swap(0, Ordering::Relaxed);
        let tex_ov = MISS_TEX_OV.swap(0, Ordering::Relaxed);
        if hs == 0 && hu == 0 && gen_chg == 0 && cold == 0 {
            return;
        }
        eprintln!(
            "[diag-pb-clean] hit_strict={hs} hit_unmod={hu} miss_gen={gen_chg} miss_cold={cold} (buf_unmod={buf_unmod} buf_mod={buf_mod} tex_ov={tex_ov})"
        );
    }
}

/// Tracks 1-in-64 sampled subchannel-0 HLE/register durations exceeding 20 ms
/// that [`scale_sub0_sampled_ns`] clamps from `64x` to `1x`, so `reg_loop other`
/// spikes caused by shader-compile/stall clamping are cleanly attributed.
mod sub0_outlier_diag {
    use std::sync::atomic::{AtomicU64, Ordering};

    const OUTLIER_THRESHOLD_NS: u64 = 20_000_000;

    static HLE_CLAMPED_CNT: AtomicU64 = AtomicU64::new(0);
    static HLE_CLAMPED_RAW_NS: AtomicU64 = AtomicU64::new(0);
    static REG_CLAMPED_CNT: AtomicU64 = AtomicU64::new(0);
    static REG_CLAMPED_RAW_NS: AtomicU64 = AtomicU64::new(0);

    #[inline]
    pub(super) fn scale_and_track_hle(ns: u64) -> u64 {
        if ns > OUTLIER_THRESHOLD_NS {
            HLE_CLAMPED_CNT.fetch_add(1, Ordering::Relaxed);
            HLE_CLAMPED_RAW_NS.fetch_add(ns, Ordering::Relaxed);
        }
        super::scale_sub0_sampled_ns(ns)
    }

    #[inline]
    pub(super) fn scale_and_track_reg(ns: u64) -> u64 {
        if ns > OUTLIER_THRESHOLD_NS {
            REG_CLAMPED_CNT.fetch_add(1, Ordering::Relaxed);
            REG_CLAMPED_RAW_NS.fetch_add(ns, Ordering::Relaxed);
        }
        super::scale_sub0_sampled_ns(ns)
    }

    pub(super) fn dump() {
        let hc = HLE_CLAMPED_CNT.swap(0, Ordering::Relaxed);
        let hr = HLE_CLAMPED_RAW_NS.swap(0, Ordering::Relaxed);
        let rc = REG_CLAMPED_CNT.swap(0, Ordering::Relaxed);
        let rr = REG_CLAMPED_RAW_NS.swap(0, Ordering::Relaxed);
        if hc == 0 && rc == 0 {
            return;
        }
        eprintln!(
            "[diag-sub0-outliers] hle_gt20ms={hc}(raw={:.1}ms, unscaled_63x={:.1}ms) reg_gt20ms={rc}(raw={:.1}ms, unscaled_63x={:.1}ms)",
            hr as f64 / 1e6,
            hr.saturating_mul(63) as f64 / 1e6,
            rr as f64 / 1e6,
            rr.saturating_mul(63) as f64 / 1e6,
        );
    }
}

/// Cached whole-page clean-pushbuffer entry storing the translated `pa_page`
/// and pre-resolved unprotected linear-DRAM `host_page_ptr` so single-page and
/// two-page advances bypass both page-table walks and `LazyPageCache` probes.
#[derive(Clone, Copy)]
struct PbCleanEntry {
    va_page: u64,
    pa_page: u64,
    remap_gen: u64,
    /// `BufferCache::struct_gen_for_4m_bucket(pa_page)` when
    /// `buf_slot == PB_STRICT_CLEAN_SLOT`,
    /// `BufferCache::gpu_mod_gen_for_4m_bucket(pa_page)` when
    /// `buf_slot == PB_PARTIAL_UNMOD_SLOT`, or
    /// `BufferCache::removal_generation()` when `buf_slot < PB_UNMOD_BUF_SLOTS`.
    buf_gen: u64,
    /// `TextureCache::generation_for_64m_bucket(pa_page)` at verification time.
    tex_gen: u64,
    /// Pre-resolved unprotected linear-DRAM host page address (`0` if unavailable).
    host_page_ptr: usize,
    /// [`PB_STRICT_CLEAN_SLOT`] when the page has zero overlapping buffers and
    /// zero overlapping textures, [`PB_PARTIAL_UNMOD_SLOT`] when overlapping
    /// buffers have zero GPU-modified bytes (validated by 4 MiB bucket
    /// `gpu_mod_gen`), or an index into `ThreeDClass::pb_unmod_bufs` holding
    /// the sole enclosing [`Buffer`].
    buf_slot: u8,
}

impl PbCleanEntry {
    const EMPTY: Self = Self {
        va_page: u64::MAX,
        pa_page: crate::memory::PTE_UNMAPPED,
        remap_gen: u64::MAX,
        buf_gen: u64::MAX,
        tex_gen: u64::MAX,
        host_page_ptr: 0,
        buf_slot: PB_STRICT_CLEAN_SLOT,
    };
}

/// Burst-local 16-page (8×2-way direct-mapped by `(va_page >> 12) & 7`)
/// clean-pushbuffer cache for `REG_ADVANCE` (`Main CB <-> Secondary/Indirect CB`
/// alternation) with hoisted global generation validation (including
/// `(gpu_mod_gen, buf_removal_gen)` for O(1) validation even when
/// `non_strict_mask != 0`) AND per-entry 4 MiB buffer / 64 MiB texture bucket
/// revalidation so unrelated allocations never wipe hot clean pages.
#[derive(Clone, Copy)]
struct BurstPbCleanCache {
    entries: [PbCleanEntry; BURST_PB_CLEAN_PAGES],
    pages: [(u64, usize); BURST_PB_CLEAN_PAGES],
    /// 64-bit page bloom covering every live `pages[i]` entry's VA and PA
    /// 4 KiB pages, letting `(pages_bloom & pending_dirty_page_bloom) == 0`
    /// bypass the disjointness loop in 1 bitwise AND.
    pages_bloom: u64,
    remap_gen: u64,
    buf_struct_gen: u64,
    tex_gen: u64,
    gpu_mod_gen: u64,
    buf_removal_gen: u64,
    non_strict_mask: u16,
    validated: bool,
}

impl BurstPbCleanCache {
    #[inline]
    const fn new(entries: [PbCleanEntry; BURST_PB_CLEAN_PAGES]) -> Self {
        Self {
            entries,
            pages: [(u64::MAX, 0); BURST_PB_CLEAN_PAGES],
            pages_bloom: 0,
            remap_gen: u64::MAX,
            buf_struct_gen: u64::MAX,
            tex_gen: u64::MAX,
            gpu_mod_gen: u64::MAX,
            buf_removal_gen: u64::MAX,
            non_strict_mask: 0,
            validated: false,
        }
    }

    #[inline]
    const fn set_base(va_page: u64) -> usize {
        const { assert!(BURST_PB_CLEAN_PAGES == 16) };
        (((va_page >> 12) as usize) & 7) << 1
    }

    #[inline]
    fn recompute_pages_bloom(&mut self) {
        let mut bloom = 0u64;
        for i in 0..BURST_PB_CLEAN_PAGES {
            if self.pages[i].1 != 0 {
                let e = self.entries[i];
                bloom |= page_bloom_bit(e.va_page) | page_bloom_bit(e.pa_page);
            }
        }
        self.pages_bloom = bloom;
    }

    /// Records a freshly verified `PbCleanEntry` at way 0 of its 8×2-way set
    /// `(((va_page >> 12) & 7) << 1)`. When `gens_clean && self.validated &&
    /// self.remap_gen == entry.remap_gen` (and not transitioning from
    /// `non_strict_mask == 0` to non-strict with potentially stale
    /// `gpu_mod_gen`), updates `pages` and `non_strict_mask` in lockstep so
    /// the caller avoids setting `pb_gens_dirty = true`.
    #[inline]
    fn record_in_place(&mut self, entry: PbCleanEntry, gens_clean: bool) -> bool {
        if entry.host_page_ptr == 0 {
            return false;
        }
        let is_non_strict = entry.buf_slot != PB_STRICT_CLEAN_SLOT;
        let keep_valid = gens_clean
            && self.validated
            && self.remap_gen == entry.remap_gen
            && (!is_non_strict || self.non_strict_mask != 0);
        let base = Self::set_base(entry.va_page);
        let b0 = 1u16 << base;
        let b1 = 1u16 << (base + 1);
        if self.entries[base].va_page == entry.va_page {
            self.entries[base] = entry;
            if keep_valid {
                self.pages[base] = (entry.va_page, entry.host_page_ptr);
                if is_non_strict {
                    self.non_strict_mask |= b0;
                } else {
                    self.non_strict_mask &= !b0;
                }
            }
        } else {
            self.entries[base + 1] = self.entries[base];
            self.entries[base] = entry;
            if keep_valid {
                self.pages[base + 1] = self.pages[base];
                self.pages[base] = (entry.va_page, entry.host_page_ptr);
                let prev0_ns = (self.non_strict_mask & b0) != 0;
                if prev0_ns {
                    self.non_strict_mask |= b1;
                } else {
                    self.non_strict_mask &= !b1;
                }
                if is_non_strict {
                    self.non_strict_mask |= b0;
                } else {
                    self.non_strict_mask &= !b0;
                }
            }
        }
        if keep_valid {
            self.recompute_pages_bloom();
        } else {
            self.validated = false;
            self.pages_bloom = 0;
        }
        keep_valid
    }

    /// Returns `true` when `pb_gens_dirty` must be set after an operation that
    /// may have created/modified buffers or textures: stays `false` for BOTH
    /// strict and `non_strict_mask != 0` pages whenever `(buf_struct_gen,
    /// tex_gen)` (and `(gpu_mod_gen, buf_removal_gen)` when non-strict) did
    /// not advance!
    #[inline]
    const fn needs_dirty_after_op(
        &self,
        cur_buf_struct_gen: u64,
        cur_tex_gen: u64,
        cur_gpu_mod_gen: u64,
        cur_buf_removal_gen: u64,
    ) -> bool {
        !self.validated
            || cur_buf_struct_gen != self.buf_struct_gen
            || cur_tex_gen != self.tex_gen
            || (self.non_strict_mask != 0
                && (cur_gpu_mod_gen != self.gpu_mod_gen
                    || cur_buf_removal_gen != self.buf_removal_gen))
    }

    #[inline]
    fn promote_hit(&mut self, page_idx: u8) -> bool {
        let idx = usize::from(page_idx);
        if (idx & 1) == 1 && idx < BURST_PB_CLEAN_PAGES {
            let base = idx - 1;
            self.entries.swap(base, idx);
            self.pages.swap(base, idx);
            let b0 = 1u16 << base;
            let b1 = 1u16 << idx;
            let m0 = (self.non_strict_mask & b0) != 0;
            let m1 = (self.non_strict_mask & b1) != 0;
            if m0 != m1 {
                self.non_strict_mask ^= b0 | b1;
            }
            return self.entries[base].buf_slot == PB_STRICT_CLEAN_SLOT;
        }
        idx < BURST_PB_CLEAN_PAGES && self.entries[idx].buf_slot == PB_STRICT_CLEAN_SLOT
    }
}

/// Resolved clean-pushbuffer validation result handed back to `FifoEntryFeed`
/// so 1-page, 2-page, 3..=16-page, and >16-page contiguous lazy advances reuse
/// pre-validated physical pages and linear-DRAM host pointers without double
/// translation.
#[derive(Clone, Copy)]
enum PbCleanHit {
    Single {
        pa: u64,
        host: usize,
        /// Verified whole-page clean entry (`Some` only when the entire 4 KiB
        /// page is clean, never on partial-page fallback hits).
        whole_page: Option<PbCleanEntry>,
    },
    TwoPage {
        pa0: u64,
        host0: usize,
        pa1: u64,
        host1: usize,
        /// Verified whole-page clean entry for page 1 (`last_page`), warming
        /// same-page fast-advance for the immediately following entry.
        page1_whole: Option<PbCleanEntry>,
    },
    MultiPage {
        /// Number of 4 KiB pages written into the caller's `[usize; 16]` host
        /// pointer array (`3..=16`).
        page_count: u8,
        /// `true` when all `page_count` backing pointers are non-zero and
        /// contiguous (`host[i] == host[0] + i * 0x1000`).
        contiguous: bool,
        /// Verified whole-page clean entry for the final page (`last_page`),
        /// warming same-page fast-advance for the immediately following entry.
        last_page_whole: Option<PbCleanEntry>,
    },
    /// Large (`> 16` pages) contiguous VA/PA/linear-DRAM span copied linearly
    /// in one pass without double-translation or invalidating `last_pb_clean`.
    ContiguousSpan {
        host_base: usize,
        flushed_staged: bool,
    },
    Uncached,
}

/// The 3D engine class. Mirrors C# `ThreedClass` (see the module docs for the
/// dependency mapping).
pub struct ThreeDClass<R: Renderer + 'static> {
    /// The mutable per-draw state (C# `drawState`).
    draw_state: DrawState,
    /// The 3D engine register file (with MME shadow RAM) as the guest writes
    /// it (C# `_state`).
    state: DeviceStateWithShadow<ThreedClassState>,
    /// Batches inline uniform-buffer (constant-buffer) data writes
    /// (C# `_cbUpdater`).
    cb_updater: ConstantBufferUpdater,
    /// Advanced blend microcode manager (C# `_blendManager`).
    blend_manager: AdvancedBlendManager,
    /// Shader specialization state updater (C# `spec`).
    spec: SpecializationStateUpdater<R>,
    /// Register-to-host state translation (C# `_stateUpdater`).
    state_updater: StateUpdater<R>,
    /// Draw orchestration (C# `_drawManager`).
    draw_manager: DrawManager<R>,
    /// Shared GPU context (C# `_context`).
    context: Arc<GpuContext<R>>,
    /// The embedded Inline-to-Memory engine, sharing the 3D engine's register
    /// file: the `LaunchDma`/`LoadInlineData` registers reinterpret the 3D
    /// state as [`InlineToMemoryClassState`] (mirrors C# `_i2mClass` +
    /// `Unsafe.As`).
    i2m: InlineToMemoryClass<R>,
    /// Records the guest memory writes of this engine.
    guest_writes: Arc<GuestWriteJournal>,
    /// 64-entry direct-mapped 4 KiB indirect-draw page cache keyed by
    /// `(va_page >> 12) & 63`, storing translation AND whole-page buffer
    /// cleanliness (`PB_STRICT_CLEAN_SLOT` / `PB_PARTIAL_UNMOD_SLOT` /
    /// `pb_unmod_bufs` / `PB_INDIRECT_UNKNOWN` / `PB_INDIRECT_MODIFIED`).
    indirect_page_cache: Box<[IndirectPageEntry; 64]>,
    /// L0 MRU pair of clean pushbuffer pages checked before hashing into
    /// `pb_clean_pages` so consecutive advances within one 4 KiB page or
    /// alternating between main and indirect/secondary pushbuffers skip table
    /// probing.
    pb_clean_last: PbCleanEntry,
    /// Second MRU clean pushbuffer page paired with `pb_clean_last`.
    pb_clean_prev: PbCleanEntry,
    /// Remaining MRU clean pushbuffer pages behind `pb_clean_last`/`pb_clean_prev`.
    pb_clean_extra: [PbCleanEntry; PB_CLEAN_EXTRA_LEN],
    /// Persisted 16-entry (8×2-way set-associative) burst clean pushbuffer
    /// cache mutated in place across subchannel-0 bursts (avoiding per-burst
    /// 896 B copy-in/copy-out and stack zero-init).
    pb_burst_cache: Box<BurstPbCleanCache>,
    /// 1024-set × 2-way (2048-entry) clean pushbuffer page cache validated
    /// against `(remap_gen, buf_struct_gen, tex_index_gen)`, 4 MiB bucket
    /// `gpu_mod_gen`, and live `!buf.is_disposed() && !buf.is_modified(...)`
    /// checks via `pb_unmod_bufs`.
    pb_clean_pages: Box<[[PbCleanEntry; 2]]>,
    /// Up to [`PB_UNMOD_BUF_SLOTS`] enclosing physical buffers (`(start, end, buf)`)
    /// referenced by `PbCleanEntry::buf_slot`. Entries survive unrelated
    /// `BufferCache::removal_generation()` bumps; only disposed buffers are pruned.
    pb_unmod_bufs: Box<[Option<(u64, u64, Arc<Buffer>)>; PB_UNMOD_BUF_SLOTS]>,
    /// Last `BufferCache::removal_generation()` at which disposed slots in
    /// `pb_unmod_bufs` were pruned.
    pb_unmod_bufs_gen: u64,
    /// Number of currently populated slots in `pb_unmod_bufs`.
    pb_unmod_bufs_live: usize,
    /// Shared L1-friendly packed table indexed by method (`0..ENGINE_METHOD_END`):
    /// low byte = [`PLAIN_RUN_LEN`], high byte = `StateUpdater` dirty group index + 1.
    plain_group_table: &'static [u16; ENGINE_METHOD_END],
    /// Direct-mapped 256-entry 4 KiB report/semaphore page translation cache
    /// owned by this channel (zero TLS / `RefCell` overhead).
    report_page_cache: semaphore_updater::ReportPageCache,
    /// Lightweight per-channel readback host-sync pacer checked after 3D draws
    /// whenever `GpuContext::has_pending_readback_sync()` is set.
    readback_sync: ThreedReadbackSyncPacer,
    /// Number of draws executed since the last `RESET_COUNTER` for
    /// `[SamplesPassed, PrimitivesGenerated, TransformFeedbackPrimitivesWritten]`.
    counter_draws_since_reset: [u64; 3],
    /// Whether a deferred `ResetCounter` command is pending for each counter
    /// kind (`[SamplesPassed, PrimitivesGenerated, TransformFeedbackPrimitivesWritten]`).
    counter_reset_pending: [bool; 3],
    /// Whether at least one applicable draw has ever executed on this 3D engine
    /// for each counter kind (transform-feedback index 2 requires `tf_enable != 0`).
    has_ever_drawn_for_kind: [bool; 3],
    /// Number of applicable draws executed since the last `REPORT_COUNTER` for
    /// each counter kind (reset to 0 by [`Self::note_counter_reported_kind`]).
    counter_draws_since_report: [u64; 3],
}

// ---------------------------------------------------------------------------
// Register byte offsets with a write callback (the C# RwCallback table)
// ---------------------------------------------------------------------------

const BLEND_ENABLE_COMMON: usize = offset_of!(ThreedClassState, blend_enable_common);
const BLEND_ENABLE_BASE: usize = offset_of!(ThreedClassState, blend_enable);
const LAUNCH_DMA: usize = offset_of!(ThreedClassState, launch_dma);
const LOAD_INLINE_DATA: usize = offset_of!(ThreedClassState, load_inline_data);
/// Ampere 3D report semaphore payload/address/execute registers (`clc797.h`).
const AMPERE_REPORT_SEMAPHORE_PAYLOAD_LOWER: usize = 0x0158;
const AMPERE_REPORT_SEMAPHORE_PAYLOAD_UPPER: usize = 0x015c;
const AMPERE_REPORT_SEMAPHORE_ADDRESS_LOWER: usize = 0x0160;
const AMPERE_REPORT_SEMAPHORE_ADDRESS_UPPER: usize = 0x0164;
const AMPERE_REPORT_SEMAPHORE_EXECUTE: usize = 0x0168;
/// Ampere 3D hardware root table (`c[24..31]`) selector & inline data registers (`clc797.h`).
const AMPERE_SET_ROOT_TABLE_SELECTOR: usize = 0x0504;
const AMPERE_LOAD_ROOT_TABLE: usize = 0x0508;
const SYNCPOINT_ACTION: usize = offset_of!(ThreedClassState, syncpoint_action);
const WAIT_FOR_IDLE: usize = offset_of!(ThreedClassState, wait_for_idle);
const INVALIDATE_SHADER_CACHES: usize = offset_of!(ThreedClassState, invalidate_shader_caches);
/// `InvalidateShaderCachesNoWfi` is at `0x0da4` in the 3D classes and at `0x1698`
/// in the compute classes (`clb197.h`, `clb1c0.h`); both offsets are handled.
const THREED_INVALIDATE_SHADER_CACHES_NO_WFI: usize =
    offset_of!(ThreedClassState, threed_invalidate_shader_caches_no_wfi);
const INVALIDATE_SHADER_CACHES_NO_WFI: usize =
    offset_of!(ThreedClassState, invalidate_shader_caches_no_wfi);
/// Data (bit 4) and constant (bit 12) cache bits of the `InvalidateShaderCaches`
/// and `InvalidateShaderCachesNoWfi` registers.
const INVALIDATE_DATA_OR_CONSTANT: i32 = (1 << 4) | (1 << 12);
/// `GLOBAL_DATA` of `InvalidateShaderCachesNoWfi`: what shaders read through raw
/// addresses. The other bits are about constant buffers and instructions.
const INVALIDATE_GLOBAL_DATA: u32 = 1 << 4;
const INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI: usize = 0x1288;
const INVALIDATE_TEXTURE_DATA_CACHE: usize = 0x1338;
const INVALIDATE_SAMPLER_CACHE: usize =
    offset_of!(ThreedClassState, invalidate_sampler_cache_no_wfi);
const INVALIDATE_TEXTURE_HEADER_CACHE: usize =
    offset_of!(ThreedClassState, invalidate_texture_header_cache_no_wfi);
const TEXTURE_BARRIER: usize = offset_of!(ThreedClassState, texture_barrier);
const LOAD_BLEND_UCODE_START: usize = offset_of!(ThreedClassState, load_blend_ucode_start);
const LOAD_BLEND_UCODE_INSTRUCTION: usize =
    offset_of!(ThreedClassState, load_blend_ucode_instruction);
const TEXTURE_BARRIER_TILED: usize = offset_of!(ThreedClassState, texture_barrier_tiled);
const DRAW_TEXTURE_SRC_Y: usize = offset_of!(ThreedClassState, draw_texture_src_y);
const DRAW_VERTEX_ARRAY_FIRST: usize =
    offset_of!(ThreedClassState, draw_vertex_array_begin_end_instance_first);
const DRAW_VERTEX_ARRAY_SUBSEQUENT: usize = offset_of!(
    ThreedClassState,
    draw_vertex_array_begin_end_instance_subsequent
);
const VB_ELEMENT_U8: usize = offset_of!(ThreedClassState, vb_element_u8);
const VB_ELEMENT_U16: usize = offset_of!(ThreedClassState, vb_element_u16);
const VB_ELEMENT_U32: usize = offset_of!(ThreedClassState, vb_element_u32);
const RESET_COUNTER: usize = offset_of!(ThreedClassState, reset_counter);
const RENDER_ENABLE_CONDITION: usize = offset_of!(ThreedClassState, render_enable_condition);
const DRAW_END: usize = offset_of!(ThreedClassState, draw_end);
const DRAW_BEGIN: usize = offset_of!(ThreedClassState, draw_begin);
const DRAW_INDEX_BUFFER_32_FIRST: usize = offset_of!(
    ThreedClassState,
    draw_index_buffer_32_begin_end_instance_first
);
const DRAW_INDEX_BUFFER_16_FIRST: usize = offset_of!(
    ThreedClassState,
    draw_index_buffer_16_begin_end_instance_first
);
const DRAW_INDEX_BUFFER_8_FIRST: usize = offset_of!(
    ThreedClassState,
    draw_index_buffer_8_begin_end_instance_first
);
const DRAW_INDEX_BUFFER_32_SUBSEQUENT: usize = offset_of!(
    ThreedClassState,
    draw_index_buffer_32_begin_end_instance_subsequent
);
const DRAW_INDEX_BUFFER_16_SUBSEQUENT: usize = offset_of!(
    ThreedClassState,
    draw_index_buffer_16_begin_end_instance_subsequent
);
const DRAW_INDEX_BUFFER_8_SUBSEQUENT: usize = offset_of!(
    ThreedClassState,
    draw_index_buffer_8_begin_end_instance_subsequent
);
const INDEX_BUFFER_COUNT: usize = offset_of!(ThreedClassState, index_buffer_count);
const CLEAR: usize = offset_of!(ThreedClassState, clear);
const SEMAPHORE_CONTROL: usize = offset_of!(ThreedClassState, semaphore_control);
const SET_FALCON_04: usize = offset_of!(ThreedClassState, set_falcon_04);
/// First register of the 16-word `UniformBufferUpdateData` block; C#
/// registers the callback for every word of the field.
const UNIFORM_BUFFER_UPDATE_DATA: usize = offset_of!(ThreedClassState, uniform_buffer_update_data);
const UNIFORM_BUFFER_UPDATE_DATA_END: usize = UNIFORM_BUFFER_UPDATE_DATA + 16 * 4;
const UNIFORM_BUFFER_BIND_VERTEX: usize = offset_of!(ThreedClassState, uniform_buffer_bind_vertex);
const UNIFORM_BUFFER_BIND_TESS_CONTROL: usize =
    offset_of!(ThreedClassState, uniform_buffer_bind_tess_control);
const UNIFORM_BUFFER_BIND_TESS_EVALUATION: usize =
    offset_of!(ThreedClassState, uniform_buffer_bind_tess_evaluation);
const UNIFORM_BUFFER_BIND_GEOMETRY: usize =
    offset_of!(ThreedClassState, uniform_buffer_bind_geometry);
const UNIFORM_BUFFER_BIND_FRAGMENT: usize =
    offset_of!(ThreedClassState, uniform_buffer_bind_fragment);

// ---------------------------------------------------------------------------
// Register write classification
// ---------------------------------------------------------------------------

/// Number of 32-bit registers in the 3D register file.
const REGISTER_COUNT: usize = core::mem::size_of::<ThreedClassState>() / 4;

/// First method of the engine register range (lower methods belong to the
/// GPFIFO class).
const ENGINE_METHOD_START: usize = 0x60;
/// End of the engine register range (higher methods launch macros).
const ENGINE_METHOD_END: usize = 0xe00;
/// Number of MME macro slots (matches `GPFifoProcessor::MACROS_COUNT`).
const MACROS_COUNT: usize = 0x80;
/// Mask extracting the macro slot index from `(method >> 1)`.
const MACRO_INDEX_MASK: usize = MACROS_COUNT - 1;
/// The Ampere report semaphore registers, which are in front of the engine register
/// range, but belong to the engine nevertheless.
const AMPERE_REPORT_SEMAPHORE_START: usize = AMPERE_REPORT_SEMAPHORE_PAYLOAD_LOWER / 4;
const AMPERE_REPORT_SEMAPHORE_END: usize = AMPERE_REPORT_SEMAPHORE_EXECUTE / 4 + 1;
const _: () = assert!(AMPERE_REPORT_SEMAPHORE_END <= ENGINE_METHOD_START);
const _: () = assert!(
    AMPERE_REPORT_SEMAPHORE_PAYLOAD_UPPER == AMPERE_REPORT_SEMAPHORE_PAYLOAD_LOWER + 4
        && AMPERE_REPORT_SEMAPHORE_ADDRESS_LOWER == AMPERE_REPORT_SEMAPHORE_PAYLOAD_LOWER + 8
        && AMPERE_REPORT_SEMAPHORE_ADDRESS_UPPER == AMPERE_REPORT_SEMAPHORE_PAYLOAD_LOWER + 12
        && AMPERE_REPORT_SEMAPHORE_EXECUTE == AMPERE_REPORT_SEMAPHORE_PAYLOAD_LOWER + 16
        && AMPERE_REPORT_SEMAPHORE_END == AMPERE_REPORT_SEMAPHORE_START + 5
        && AMPERE_REPORT_SEMAPHORE_END <= SHADOW_TRACKED_START_METHOD
);
const _: () = assert!(ENGINE_METHOD_END <= REGISTER_COUNT);
const _: () = assert!(ENGINE_METHOD_END == super::state_update_tracker::BLOCK_SIZE);
const _: () = assert!(SHADOW_TRACKED_START >= 0 && (SHADOW_TRACKED_START as usize) % 4 == 0);
const _: () = assert!(
    ThreedClassState::SHADOW_RAM_CONTROL_OFFSET < ENGINE_METHOD_START * 4
        && ThreedClassState::SHADOW_RAM_CONTROL_OFFSET < SHADOW_TRACKED_START as usize
        && ThreedClassState::SHADOW_RAM_CONTROL_OFFSET % 4 == 0
);

/// First method index covered by MME shadow RAM (`0x200 / 4 == 0x80`).
const SHADOW_TRACKED_START_METHOD: usize = SHADOW_TRACKED_START as usize / 4;

/// Method offsets of `DRAW_END` and `DRAW_BEGIN`.
const DRAW_END_METHOD: usize = DRAW_END / 4;
const DRAW_BEGIN_METHOD: usize = DRAW_BEGIN / 4;
const _: () = assert!(
    DRAW_END % 4 == 0
        && DRAW_BEGIN % 4 == 0
        && DRAW_END_METHOD >= SHADOW_TRACKED_START_METHOD
        && DRAW_END_METHOD < ENGINE_METHOD_END
        && DRAW_BEGIN_METHOD >= SHADOW_TRACKED_START_METHOD
        && DRAW_BEGIN_METHOD < ENGINE_METHOD_END
);

/// Method offsets of the Maxwell 3D semaphore block (`address`, `payload`, `control`).
const SEMAPHORE_ADDRESS_METHOD: usize = offset_of!(ThreedClassState, semaphore_address) / 4;
const SEMAPHORE_PAYLOAD_METHOD: usize = offset_of!(ThreedClassState, semaphore_payload) / 4;
const SEMAPHORE_CONTROL_METHOD: usize = SEMAPHORE_CONTROL / 4;
const _: () = assert!(
    offset_of!(ThreedClassState, semaphore_address) % 4 == 0
        && offset_of!(ThreedClassState, semaphore_payload) % 4 == 0
        && SEMAPHORE_CONTROL % 4 == 0
        && SEMAPHORE_ADDRESS_METHOD >= SHADOW_TRACKED_START_METHOD
        && SEMAPHORE_PAYLOAD_METHOD == SEMAPHORE_ADDRESS_METHOD + 2
        && SEMAPHORE_CONTROL_METHOD == SEMAPHORE_ADDRESS_METHOD + 3
        && SEMAPHORE_CONTROL_METHOD < ENGINE_METHOD_END
);

/// First method offset of `UniformBufferState` (`size, addr_hi, addr_lo, offset`).
const UNIFORM_BUFFER_STATE_METHOD: usize = offset_of!(ThreedClassState, uniform_buffer_state) / 4;
/// First method offset of `UNIFORM_BUFFER_UPDATE_DATA`.
const UNIFORM_BUFFER_UPDATE_DATA_METHOD: usize = UNIFORM_BUFFER_UPDATE_DATA / 4;
/// Exclusive end method offset of `UNIFORM_BUFFER_UPDATE_DATA`.
const UNIFORM_BUFFER_UPDATE_DATA_END_METHOD: usize = UNIFORM_BUFFER_UPDATE_DATA_END / 4;
/// Method offset of `UNIFORM_BUFFER_BIND_VERTEX` (subsequent stages stride by 8 methods).
const UNIFORM_BUFFER_BIND_VERTEX_METHOD: usize = UNIFORM_BUFFER_BIND_VERTEX / 4;
/// Method offsets of Ampere hardware root-table selector and streaming load port.
const AMPERE_SET_ROOT_TABLE_SELECTOR_METHOD: usize = AMPERE_SET_ROOT_TABLE_SELECTOR / 4;
const AMPERE_LOAD_ROOT_TABLE_METHOD: usize = AMPERE_LOAD_ROOT_TABLE / 4;
/// Method offsets of `index_buffer_state` and `index_buffer_count`.
const INDEX_BUFFER_STATE_METHOD: usize = offset_of!(ThreedClassState, index_buffer_state) / 4;
const INDEX_BUFFER_COUNT_METHOD: usize = INDEX_BUFFER_COUNT / 4;
const _: () = assert!(
    offset_of!(ThreedClassState, index_buffer_state) % 4 == 0
        && INDEX_BUFFER_COUNT % 4 == 0
        && INDEX_BUFFER_STATE_METHOD < INDEX_BUFFER_COUNT_METHOD
);
const _: () = assert!(
    offset_of!(ThreedClassState, uniform_buffer_state) % 4 == 0
        && UNIFORM_BUFFER_STATE_METHOD >= SHADOW_TRACKED_START_METHOD
        && UNIFORM_BUFFER_STATE_METHOD + 4 == UNIFORM_BUFFER_UPDATE_DATA_METHOD
        && UNIFORM_BUFFER_STATE_METHOD + 4 <= ENGINE_METHOD_END
        && UNIFORM_BUFFER_BIND_VERTEX_METHOD >= SHADOW_TRACKED_START_METHOD
        && UNIFORM_BUFFER_BIND_VERTEX_METHOD + 4 * 8 < ENGINE_METHOD_END
);
const _: () =
    assert!(UNIFORM_BUFFER_UPDATE_DATA % 4 == 0 && UNIFORM_BUFFER_UPDATE_DATA_END % 4 == 0);
const _: () = assert!(UNIFORM_BUFFER_BIND_TESS_CONTROL == UNIFORM_BUFFER_BIND_VERTEX + 0x20);
const _: () = assert!(UNIFORM_BUFFER_BIND_TESS_EVALUATION == UNIFORM_BUFFER_BIND_VERTEX + 0x40);
const _: () = assert!(UNIFORM_BUFFER_BIND_GEOMETRY == UNIFORM_BUFFER_BIND_VERTEX + 0x60);
const _: () = assert!(UNIFORM_BUFFER_BIND_FRAGMENT == UNIFORM_BUFFER_BIND_VERTEX + 0x80);
const _: () = assert!(
    AMPERE_SET_ROOT_TABLE_SELECTOR_METHOD >= SHADOW_TRACKED_START_METHOD
        && AMPERE_LOAD_ROOT_TABLE_METHOD < ENGINE_METHOD_END
        && AMPERE_LOAD_ROOT_TABLE_METHOD == AMPERE_SET_ROOT_TABLE_SELECTOR_METHOD + 1
);

/// The write only stores the value and marks its state group dirty.
const CLASS_PLAIN: u8 = 0;
/// The write also has a side effect the engine can run on its own.
const CLASS_SIDE_EFFECT: u8 = 1 << 0;
/// The write binds a uniform buffer (`UNIFORM_BUFFER_BIND_*`), needing only
/// `MemoryManager`, `BufferManager`, and `BufferCache`.
const CLASS_UBO_BIND: u8 = 1 << 1;
/// The write streams inline uniform-buffer data (`UNIFORM_BUFFER_UPDATE_DATA`),
/// needing only `MemoryManager` and `BufferCache`.
const CLASS_UBO_UPDATE: u8 = 1 << 2;
/// The write updates the Ampere hardware root table (`0x0504` / `0x0508`),
/// needing only `SupportBufferUpdater`.
const CLASS_ROOT_TABLE: u8 = 1 << 3;
/// The write's side effect needs full [`StateUpdaterDeps`], and is not run in bursts:
/// inline data has a path of its own, and syncpoints wake up other threads.
const CLASS_NEEDS_DEPS: u8 = 1 << 4;
/// The write draws or clears, or begins a draw, needing full [`StateUpdaterDeps`] and
/// `GPFifoClass`.
const CLASS_DRAW: u8 = 1 << 5;
/// The write reports a counter or releases a semaphore, needing full
/// [`StateUpdaterDeps`]. A channel that waits for the semaphore may have to run next.
const CLASS_REPORT: u8 = 1 << 6;
/// Any register class that requires full [`StateUpdaterDeps`].
const CLASS_FULL_DEPS: u8 = CLASS_NEEDS_DEPS | CLASS_DRAW | CLASS_REPORT;
/// Any register class that requires resources beyond `ThreeDClass` itself.
const CLASS_ANY_EXTERNAL: u8 =
    CLASS_UBO_BIND | CLASS_UBO_UPDATE | CLASS_ROOT_TABLE | CLASS_FULL_DEPS;

/// Classifies a write to byte offset `offset`. The classes are bit flags, so a
/// burst can be classified by OR-ing its registers together.
const fn classify_register(offset: usize) -> u8 {
    match offset {
        AMPERE_REPORT_SEMAPHORE_EXECUTE | SEMAPHORE_CONTROL => CLASS_REPORT,
        LOAD_INLINE_DATA | SYNCPOINT_ACTION => CLASS_NEEDS_DEPS,
        DRAW_TEXTURE_SRC_Y
        | DRAW_VERTEX_ARRAY_FIRST
        | DRAW_VERTEX_ARRAY_SUBSEQUENT
        | DRAW_END
        | DRAW_BEGIN
        | DRAW_INDEX_BUFFER_32_FIRST
        | DRAW_INDEX_BUFFER_16_FIRST
        | DRAW_INDEX_BUFFER_8_FIRST
        | DRAW_INDEX_BUFFER_32_SUBSEQUENT
        | DRAW_INDEX_BUFFER_16_SUBSEQUENT
        | DRAW_INDEX_BUFFER_8_SUBSEQUENT
        | CLEAR => CLASS_DRAW,
        AMPERE_SET_ROOT_TABLE_SELECTOR | AMPERE_LOAD_ROOT_TABLE => CLASS_ROOT_TABLE,
        UNIFORM_BUFFER_UPDATE_DATA..UNIFORM_BUFFER_UPDATE_DATA_END => CLASS_UBO_UPDATE,
        UNIFORM_BUFFER_BIND_VERTEX
        | UNIFORM_BUFFER_BIND_TESS_CONTROL
        | UNIFORM_BUFFER_BIND_TESS_EVALUATION
        | UNIFORM_BUFFER_BIND_GEOMETRY
        | UNIFORM_BUFFER_BIND_FRAGMENT => CLASS_UBO_BIND,
        LAUNCH_DMA
        | BLEND_ENABLE_COMMON
        | WAIT_FOR_IDLE
        | INVALIDATE_SHADER_CACHES
        | THREED_INVALIDATE_SHADER_CACHES_NO_WFI
        | INVALIDATE_SHADER_CACHES_NO_WFI
        | INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI
        | INVALIDATE_TEXTURE_DATA_CACHE
        | INVALIDATE_SAMPLER_CACHE
        | INVALIDATE_TEXTURE_HEADER_CACHE
        | TEXTURE_BARRIER
        | LOAD_BLEND_UCODE_START
        | LOAD_BLEND_UCODE_INSTRUCTION
        | TEXTURE_BARRIER_TILED
        | VB_ELEMENT_U8
        | VB_ELEMENT_U16
        | VB_ELEMENT_U32
        | RESET_COUNTER
        | INDEX_BUFFER_COUNT
        | SET_FALCON_04 => CLASS_SIDE_EFFECT,
        _ => CLASS_PLAIN,
    }
}

/// [`classify_register`] for every register, indexed by method.
static REGISTER_CLASS: [u8; REGISTER_COUNT] = {
    let mut table = [CLASS_PLAIN; REGISTER_COUNT];
    let mut method = 0;
    while method < REGISTER_COUNT {
        table[method] = classify_register(method * 4);
        method += 1;
    }
    table
};

/// Number of consecutive `CLASS_PLAIN` methods starting at `method` (and
/// staying within `0..ENGINE_METHOD_END`), saturated at `255`.
///
/// Allows `IncMethod` and `OneInc` plain-run checks to verify an entire
/// consecutive plain span with a single byte load instead of looping over
/// [`REGISTER_CLASS`].
const PLAIN_RUN_LEN: [u8; ENGINE_METHOD_END] = {
    let mut table = [0u8; ENGINE_METHOD_END];
    let mut method = ENGINE_METHOD_END;
    let mut run = 0usize;
    while method > 0 {
        method -= 1;
        if classify_register(method * 4) == CLASS_PLAIN {
            run = if run < 255 { run + 1 } else { 255 };
        } else {
            run = 0;
        }
        table[method] = run as u8;
    }
    table
};

/// Process-wide packed lookup table combining [`PLAIN_RUN_LEN`] (low byte) and
/// `StateUpdater`'s immutable register-to-dirty-group index + 1 (high byte)
/// into one 7 KiB `[u16; ENGINE_METHOD_END]` array so `consume_plain_run_const`
/// loads both fields from a single cache line.
static PLAIN_GROUP_TABLE: std::sync::OnceLock<Box<[u16; ENGINE_METHOD_END]>> =
    std::sync::OnceLock::new();

const _: () = {
    let mut m = INDEX_BUFFER_STATE_METHOD;
    while m < INDEX_BUFFER_COUNT_METHOD {
        assert!(classify_register(m * 4) == CLASS_PLAIN);
        m += 1;
    }
    assert!(classify_register(INDEX_BUFFER_COUNT) == CLASS_SIDE_EFFECT);
};

/// Inline-write mask for [`RegisterWindow`] in
/// [`SetMmeShadowRamControlMode::MethodPassthrough`] (`1` = inline write,
/// `0` = slow path through the engine).
///
/// Polarity is inverted relative to [`REGISTER_CLASS`], and
/// `SetMmeShadowRamControl` is forced to `0` so mode switches route through
/// the slow path and renew the window.
static WINDOW_PLAIN_PASSTHROUGH: [u8; ENGINE_METHOD_END] = {
    let mut table = [0u8; ENGINE_METHOD_END];
    let mut method = 0;
    while method < ENGINE_METHOD_END {
        if classify_register(method * 4) == CLASS_PLAIN {
            table[method] = 1;
        }
        method += 1;
    }
    table[ThreedClassState::SHADOW_RAM_CONTROL_OFFSET / 4] = 0;
    table
};

/// Inline-write mask for [`RegisterWindow`] in
/// [`SetMmeShadowRamControlMode::MethodTrack`] /
/// [`SetMmeShadowRamControlMode::MethodTrackWithFilter`] (`1` = inline write,
/// `0` = slow path through the engine).
///
/// Methods below [`SHADOW_TRACKED_START`] (`0x200`, method `0x80`) stay `0` so
/// they route through the slow path without touching shadow RAM (matching
/// [`DeviceStateWithShadow::write_with_redundancy_check`]); this also covers
/// `SetMmeShadowRamControl`.
static WINDOW_PLAIN_TRACK: [u8; ENGINE_METHOD_END] = {
    let mut table = [0u8; ENGINE_METHOD_END];
    let mut method = SHADOW_TRACKED_START as usize / 4;
    while method < ENGINE_METHOD_END {
        if classify_register(method * 4) == CLASS_PLAIN {
            table[method] = 1;
        }
        method += 1;
    }
    table
};

/// Table-driven [`classify_register`].
#[inline]
const fn register_class(offset: usize) -> u8 {
    if offset & 3 == 0 && offset / 4 < REGISTER_COUNT {
        REGISTER_CLASS[offset / 4]
    } else {
        classify_register(offset)
    }
}

/// Returns the end of the registers that a packet starting at `method` can write as part
/// of a burst, or `None` if it cannot write any.
#[inline]
const fn burst_method_end(method: usize) -> Option<usize> {
    if method >= ENGINE_METHOD_START && method < ENGINE_METHOD_END {
        Some(ENGINE_METHOD_END)
    } else if method >= AMPERE_REPORT_SEMAPHORE_START && method < AMPERE_REPORT_SEMAPHORE_END {
        Some(AMPERE_REPORT_SEMAPHORE_END)
    } else {
        None
    }
}

/// Decodes a complete, self-contained macro launch packet starting at
/// `words[index]` (`header` already decoded for an even macro method
/// `>= ENGINE_METHOD_END`), returning `(arg0_va, arg0, rest_va, rest_args, advance_words)`.
///
/// Mirrors the self-contained macro packet check in
/// `GPFifoProcessor::process_inner` (`Immd`, `OneInc`, `NonInc(1)`,
/// `Inc(1..=2)`).
#[inline]
fn decode_inline_macro_packet_va(
    header: CompressedMethod,
    base_gpu_va: u64,
    words: &[i32],
    index: usize,
) -> Option<(u64, i32, u64, &[i32], usize)> {
    let header_va = base_gpu_va.wrapping_add((index as u64) * 4);
    match header.sec_op() {
        SecOp::ImmdDataMethod => Some((header_va, header.immd_data(), u64::MAX, &[], 1)),
        SecOp::OneInc => {
            let count = header.method_count() as usize;
            if count >= 1 && index + 1 + count <= words.len() {
                Some((
                    header_va.wrapping_add(4),
                    words[index + 1],
                    header_va.wrapping_add(8),
                    &words[index + 2..index + 1 + count],
                    1 + count,
                ))
            } else {
                None
            }
        }
        SecOp::NonIncMethod => {
            if header.method_count() == 1 && index + 2 <= words.len() {
                Some((
                    header_va.wrapping_add(4),
                    words[index + 1],
                    u64::MAX,
                    &[],
                    2,
                ))
            } else {
                None
            }
        }
        SecOp::IncMethod => {
            let count = header.method_count() as usize;
            if (count == 1 || count == 2) && index + 1 + count <= words.len() {
                Some((
                    header_va.wrapping_add(4),
                    words[index + 1],
                    header_va.wrapping_add(8),
                    &words[index + 2..index + 1 + count],
                    1 + count,
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Fast-path decoder for a complete, self-contained inline macro launch packet
/// starting at `words[index]` without computing unused GPU virtual addresses
/// (`arg0_va` / `rest_va`).
///
/// Prioritizes `SecOp::OneInc` and `SecOp::ImmdDataMethod` (the dominant
/// Ampere/Maxwell inline HLE encodings) and returns `(arg0, rest_args, advance)`.
#[inline]
fn decode_inline_macro_packet_fast(
    header: CompressedMethod,
    words: &[i32],
    index: usize,
) -> Option<(i32, &[i32], usize)> {
    let sec_op = header.sec_op();
    if sec_op == SecOp::OneInc {
        let count = header.method_count() as usize;
        let end = index + 1 + count;
        if count >= 1 && end <= words.len() {
            // SAFETY: `count >= 1` and `index + 1 + count <= words.len()`.
            unsafe {
                return Some((
                    *words.get_unchecked(index + 1),
                    words.get_unchecked(index + 2..end),
                    1 + count,
                ));
            }
        }
        return None;
    }
    if sec_op == SecOp::ImmdDataMethod {
        return Some((header.immd_data(), &[], 1));
    }
    match sec_op {
        SecOp::NonIncMethod => {
            if header.method_count() == 1 && index + 2 <= words.len() {
                // SAFETY: `index + 2 <= words.len()`.
                unsafe { Some((*words.get_unchecked(index + 1), &[], 2)) }
            } else {
                None
            }
        }
        SecOp::IncMethod => {
            let count = header.method_count() as usize;
            let end = index + 1 + count;
            if (count == 1 || count == 2) && end <= words.len() {
                // SAFETY: `count >= 1` and `end <= words.len()`.
                unsafe {
                    Some((
                        *words.get_unchecked(index + 1),
                        words.get_unchecked(index + 2..end),
                        1 + count,
                    ))
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Computes `(arg0_va, rest_va)` lazily for an inline macro packet decoded by
/// [`decode_inline_macro_packet_fast`], matching [`decode_inline_macro_packet_va`]
/// verbatim for the fallback HLEs that inspect parameter GPU VAs.
#[inline]
const fn inline_macro_packet_vas(sec_op: SecOp, base_gpu_va: u64, index: usize) -> (u64, u64) {
    let header_va = base_gpu_va.wrapping_add((index as u64) * 4);
    match sec_op {
        SecOp::ImmdDataMethod => (header_va, u64::MAX),
        SecOp::NonIncMethod => (header_va.wrapping_add(4), u64::MAX),
        _ => (header_va.wrapping_add(4), header_va.wrapping_add(8)),
    }
}

/// Scales a 1-in-64 sampled duration `ns` by `64x` normally, clamping
/// single-sample outliers exceeding 20 ms to `1x` (matching
/// `draw_diag::scale_sampled_ns`) so cold-init spikes never inject phantom
/// multi-second bottlenecks into `sub0_diag` totals.
#[inline]
const fn scale_sub0_sampled_ns(ns: u64) -> u64 {
    const OUTLIER_THRESHOLD_NS: u64 = 20_000_000;
    if ns > OUTLIER_THRESHOLD_NS {
        ns
    } else {
        ns.saturating_mul(64)
    }
}

/// Cold diagnostic recorder for 1-in-64 sampled inline HLE macro timing so
/// `Instant::elapsed` and diagnostic updates stay out of the hot loop I-cache.
#[cold]
#[inline(never)]
fn record_inline_hle_sample(
    hle_fn: MacroHleFunctionName,
    hle_t0: Option<std::time::Instant>,
    fc: &mut GPFifoClass,
    macro_index: usize,
    rest_args_len: usize,
) {
    let sampled_ns = hle_t0.map_or(0, |t| {
        sub0_outlier_diag::scale_and_track_hle(
            u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
        )
    });
    sub0_diag::record_inline_hle_fn_weighted(hle_fn, 64, sampled_ns);
    fc.record_inline_hle_diag_weighted(macro_index, 64, rest_args_len);
}

/// Cold diagnostic recorder for 1-in-64 sampled `consume_ubo_update_run`
/// durations, attributing `total_ns` to `REG_UBO_UPD` or `REG_UBO_BIND` even
/// when `ubo_pkts == 0` or the run exited early (never dropping into
/// `reg_loop other`).
#[cold]
#[inline(never)]
fn record_ubo_run_reg_sample(stats: &UboRunStats, start_index: usize, t: std::time::Instant) {
    let total_ns = sub0_outlier_diag::scale_and_track_reg(
        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
    );
    if stats.ubo_pkts == 0 {
        if stats.ubo_bind_pkts == 0 {
            sub0_diag::record_reg_bucket_weighted(
                sub0_diag::REG_UBO_UPD,
                if stats.next_index > start_index {
                    64
                } else {
                    0
                },
                total_ns,
            );
        } else {
            sub0_diag::record_reg_bucket_weighted(
                sub0_diag::REG_UBO_BIND,
                stats.ubo_bind_pkts.saturating_mul(64),
                total_ns,
            );
        }
    } else {
        sub0_diag::record_reg_bucket_weighted(
            sub0_diag::REG_UBO_UPD,
            stats.ubo_pkts.saturating_mul(64),
            total_ns,
        );
        if stats.ubo_bind_pkts != 0 {
            sub0_diag::record_reg_bucket_weighted(
                sub0_diag::REG_UBO_BIND,
                stats.ubo_bind_pkts.saturating_mul(64),
                0,
            );
        }
    }
    if stats.hle_upd != 0 {
        sub0_diag::record_inline_hle_fn_weighted(
            MacroHleFunctionName::AmpereUpdateUniformBufferState,
            stats.hle_upd.saturating_mul(64),
            0,
        );
    }
    if stats.hle_cbu != 0 {
        sub0_diag::record_inline_hle_fn_weighted(
            MacroHleFunctionName::AmpereUpdateUniformBufferStateCbu,
            stats.hle_cbu.saturating_mul(64),
            0,
        );
    }
    if stats.hle_bind != 0 {
        sub0_diag::record_inline_hle_fn_weighted(
            MacroHleFunctionName::AmpereBindUniformBuffer,
            stats.hle_bind.saturating_mul(64),
            0,
        );
    }
}

/// Returns `true` for pure register/DRAM/state-only inline HLE macros that
/// never create, dispose, or GPU-modify buffers or textures (so they must not
/// set `pb_gens_dirty = true` or invalidate `ActiveHotUboMru`).
#[inline]
const fn is_readonly_state_hle(hle_fn: MacroHleFunctionName) -> bool {
    matches!(
        hle_fn,
        MacroHleFunctionName::NoOp
            | MacroHleFunctionName::AmpereWriteDram1
            | MacroHleFunctionName::AmpereWriteDram2
            | MacroHleFunctionName::AmpereWriteDramBulk
            | MacroHleFunctionName::UpdateUniformBufferState
            | MacroHleFunctionName::UpdateUniformBufferStateCbu
            | MacroHleFunctionName::UpdateUniformBufferStateCbuV2
            | MacroHleFunctionName::AmpereUpdateUniformBufferState
            | MacroHleFunctionName::AmpereUpdateUniformBufferStateCbu
            | MacroHleFunctionName::AmpereSetVertexAttribs
            | MacroHleFunctionName::AmpereSetVertexBuffers
            | MacroHleFunctionName::AmpereSetBlendSwizzle
            | MacroHleFunctionName::AmpereSetClearBlitState
            | MacroHleFunctionName::AmpereSetRtControl
            | MacroHleFunctionName::AmpereSetRasterStateFlag
            | MacroHleFunctionName::AmpereSetRenderEnableFlag
            | MacroHleFunctionName::AmpereSetScissorEnableAndBounds
            | MacroHleFunctionName::AmpereUpdateMaskedStateFlag
            | MacroHleFunctionName::AmpereSetClipDistances
            | MacroHleFunctionName::AmpereUpdateTscCache
            | MacroHleFunctionName::AmpereSetRenderEnableCondition
            | MacroHleFunctionName::AmpereUnbindShaderProgram
            | MacroHleFunctionName::ConditionalRenderCompare
            | MacroHleFunctionName::UpdateColorMasks
            | MacroHleFunctionName::UpdateBlendState
    )
}

/// The unsigned words that method data stands for.
#[inline]
const fn as_unsigned(data: &[i32]) -> &[u32] {
    // SAFETY: Both types have the same layout, and all bit patterns are valid for them.
    unsafe { core::slice::from_raw_parts(data.as_ptr().cast::<u32>(), data.len()) }
}

impl<R: Renderer + 'static> ThreeDClass<R>
where
    R::Program: 'static,
{
    /// Creates a new instance of the 3D engine class, bound to `context` and
    /// `channel`. Mirrors the C# constructor: the engine helpers are built in
    /// the same order, and `RenderEnableCondition` defaults to `Always` (a
    /// direct post-construction register store; reads of that register return
    /// 0 regardless -- see [`read`](Self::read)).
    ///
    /// The embedded inline-to-memory engine is created with
    /// `initialize_state = false` (mirrors C# `new InlineToMemoryClass(context,
    /// channel, initializeState: false)`): it shares the 3D engine's register
    /// file rather than owning its own.
    #[must_use]
    pub fn new(context: Arc<GpuContext<R>>, channel: Arc<GpuChannel>) -> Self {
        let i2m = InlineToMemoryClass::new(Arc::clone(&context), channel, false);

        let mut state = DeviceStateWithShadow::new();

        // C#: "This defaults to 'always', even without any register write."
        *state.field_mut::<u32>(RENDER_ENABLE_CONDITION) = Condition::Always as u32;
        // Maxwell hardware resets PointSize to 1.0 so POINT_LIST draws before an
        // explicit PointSize register write do not rasterize zero-area points.
        *state.field_mut::<f32>(offset_of!(ThreedClassState, point_size)) = 1.0;

        let mut state_updater = StateUpdater::new();
        let plain_group_table: &'static [u16; ENGINE_METHOD_END] =
            PLAIN_GROUP_TABLE.get_or_init(|| {
                let (groups_ptr, _) = state_updater.window_pointers();
                let mut table = Box::new([0u16; ENGINE_METHOD_END]);
                for m in 0..ENGINE_METHOD_END {
                    // SAFETY: `groups_ptr` points to `BLOCK_SIZE == ENGINE_METHOD_END` valid `u8`s.
                    let g = unsafe { *groups_ptr.add(m) };
                    table[m] = u16::from(PLAIN_RUN_LEN[m]) | (u16::from(g) << 8);
                }
                table
            });

        Self {
            draw_state: DrawState::new(),
            state,
            cb_updater: ConstantBufferUpdater::new(),
            blend_manager: AdvancedBlendManager::new(),
            spec: SpecializationStateUpdater::new(Arc::clone(&context)),
            state_updater,
            draw_manager: DrawManager::new(),
            context,
            i2m,
            guest_writes: Arc::default(),
            indirect_page_cache: Box::new([IndirectPageEntry::EMPTY; 64]),
            pb_clean_last: PbCleanEntry::EMPTY,
            pb_clean_prev: PbCleanEntry::EMPTY,
            pb_clean_extra: [PbCleanEntry::EMPTY; PB_CLEAN_EXTRA_LEN],
            pb_burst_cache: Box::new(BurstPbCleanCache::new(
                [PbCleanEntry::EMPTY; BURST_PB_CLEAN_PAGES],
            )),
            pb_clean_pages: vec![[PbCleanEntry::EMPTY; 2]; PB_CLEAN_PAGE_CACHE_SETS]
                .into_boxed_slice(),
            pb_unmod_bufs: Box::new([const { None }; PB_UNMOD_BUF_SLOTS]),
            pb_unmod_bufs_gen: u64::MAX,
            pb_unmod_bufs_live: 0,
            plain_group_table,
            report_page_cache: semaphore_updater::ReportPageCache::new(),
            readback_sync: ThreedReadbackSyncPacer::new(),
            counter_draws_since_reset: [0; 3],
            counter_reset_pending: [false; 3],
            has_ever_drawn_for_kind: [false; 3],
            counter_draws_since_report: [0; 3],
        }
    }

    /// Emits a host sync promptly after a 3D draw when `pending_readback_sync`
    /// indicates a `had_guest_readback` buffer was modified (1 fast atomic load
    /// on normal draws).
    #[inline]
    fn maybe_sync_readback_after_draw(&mut self) {
        if self.context.has_pending_readback_sync() {
            self.readback_sync.maybe_sync(&self.context);
        }
    }

    /// Records a deferred `RESET_COUNTER` without immediately pushing a
    /// `RenderCmd::ResetCounter` into `BatchStream` until the first draw runs.
    #[inline]
    fn reset_counter_deferred(&mut self, argument: i32) {
        let idx = match argument as u32 {
            1 => 0usize,    // SamplesPassed
            0x1f => 1usize, // PrimitivesGenerated
            0x10 => 2usize, // TransformFeedbackPrimitivesWritten
            _ => return,
        };
        self.counter_draws_since_reset[idx] = 0;
        self.counter_reset_pending[idx] = true;
    }

    /// Flushes any deferred `ResetCounter` commands right before a draw runs
    /// and advances per-kind draw counters so subsequent `REPORT_COUNTER`
    /// queries use the hardware query path. Transform-feedback counters
    /// (index `2`) only flush/increment when `tf_enable != 0`.
    #[inline]
    fn note_draw_for_counters(&mut self) {
        if self.counter_reset_pending[0] {
            self.counter_reset_pending[0] = false;
            self.context
                .renderer()
                .reset_counter(CounterType::SamplesPassed);
        }
        if self.counter_reset_pending[1] {
            self.counter_reset_pending[1] = false;
            self.context
                .renderer()
                .reset_counter(CounterType::PrimitivesGenerated);
        }
        self.has_ever_drawn_for_kind[0] = true;
        self.has_ever_drawn_for_kind[1] = true;
        self.counter_draws_since_reset[0] = self.counter_draws_since_reset[0].saturating_add(1);
        self.counter_draws_since_reset[1] = self.counter_draws_since_reset[1].saturating_add(1);
        self.counter_draws_since_report[0] = self.counter_draws_since_report[0].saturating_add(1);
        self.counter_draws_since_report[1] = self.counter_draws_since_report[1].saturating_add(1);

        let tf_enabled = self
            .state
            .field::<u32>(offset_of!(ThreedClassState, tf_enable))
            != 0;
        if tf_enabled {
            if self.counter_reset_pending[2] {
                self.counter_reset_pending[2] = false;
                self.context
                    .renderer()
                    .reset_counter(CounterType::TransformFeedbackPrimitivesWritten);
            }
            self.has_ever_drawn_for_kind[2] = true;
            self.counter_draws_since_reset[2] = self.counter_draws_since_reset[2].saturating_add(1);
            self.counter_draws_since_report[2] =
                self.counter_draws_since_report[2].saturating_add(1);
        }
    }

    /// Notes that a `REPORT_COUNTER` completed for `kind_idx`
    /// (`0 = SamplesPassed`, `1 = PrimitivesGenerated`, `2 = TransformFeedback`),
    /// resetting its intervening-draw counter to `0`.
    #[inline]
    pub(crate) fn note_counter_reported_kind(&mut self, kind_idx: usize) {
        if let Some(slot) = self.counter_draws_since_report.get_mut(kind_idx) {
            *slot = 0;
        }
    }

    /// Returns the number of applicable draws executed since the last
    /// `REPORT_COUNTER` for `kind_idx` (`0 = SamplesPassed`,
    /// `1 = PrimitivesGenerated`, `2 = TransformFeedback`).
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn draws_since_last_report(&self, kind_idx: usize) -> u64 {
        self.counter_draws_since_report
            .get(kind_idx)
            .copied()
            .unwrap_or(0)
    }

    /// Calls [`Self::note_counter_reported_kind`] when a semaphore/report op
    /// (`op == 2`, non-syncpoint) reports one of the three tracked HW counters.
    #[inline]
    fn note_report_op_if_counter(&mut self, gpu_va: u64, op: u32, report_type: u32) {
        if op == 2 && try_decode_syncpt_shim(gpu_va).is_none() {
            let kind_idx = match report_type {
                0x15 => 0,
                0x12 => 1,
                0x0b => 2,
                _ => return,
            };
            self.note_counter_reported_kind(kind_idx);
        }
    }

    /// Bitmask of counter kinds that have zero applicable draws since either
    /// `RESET_COUNTER` or engine creation (eligible for O(1) `{0, ticks}` report).
    #[inline]
    #[must_use]
    pub(crate) const fn zero_draw_counter_mask(&self) -> u8 {
        let mut mask = 0u8;
        if (self.counter_reset_pending[0] || !self.has_ever_drawn_for_kind[0])
            && self.counter_draws_since_reset[0] == 0
        {
            mask |= semaphore_updater::ZERO_DRAW_SAMPLES_PASSED;
        }
        if (self.counter_reset_pending[1] || !self.has_ever_drawn_for_kind[1])
            && self.counter_draws_since_reset[1] == 0
        {
            mask |= semaphore_updater::ZERO_DRAW_PRIMITIVES_GENERATED;
        }
        if (self.counter_reset_pending[2] || !self.has_ever_drawn_for_kind[2])
            && self.counter_draws_since_reset[2] == 0
        {
            mask |= semaphore_updater::ZERO_DRAW_TRANSFORM_FEEDBACK;
        }
        mask
    }

    /// Combined bitmask of zero-draw counters (bits 0..3) and zero-delta repeat
    /// counters (bits 3..6) eligible for O(1) reuse without `BatchStream` traffic.
    #[inline]
    #[must_use]
    pub(crate) const fn report_counter_fast_mask(&self) -> u8 {
        let mut mask = self.zero_draw_counter_mask();
        if self.has_ever_drawn_for_kind[0] && self.counter_draws_since_report[0] == 0 {
            mask |= semaphore_updater::REUSE_COUNTER_SAMPLES_PASSED;
        }
        if self.has_ever_drawn_for_kind[1] && self.counter_draws_since_report[1] == 0 {
            mask |= semaphore_updater::REUSE_COUNTER_PRIMITIVES_GENERATED;
        }
        if self.has_ever_drawn_for_kind[2] && self.counter_draws_since_report[2] == 0 {
            mask |= semaphore_updater::REUSE_COUNTER_TRANSFORM_FEEDBACK;
        }
        mask
    }

    /// Flushes pending inline UBO updates ahead of a `CLASS_REPORT` operation
    /// only when required for visibility or host-sync correctness:
    /// - Syncpoint increments and non-HW-query reports with a pending host sync
    ///   flush all pending dirty/staged UBO spans.
    /// - Plain reports with no pending host sync (and HW counter queries) flush
    ///   staged `ub_data` (not yet in guest RAM) while preserving coalesced
    ///   direct-DRAM `pending_dirty` spans whose bytes are already live in RAM.
    ///
    /// Returns `true` iff `cb_updater.flush_ubo_dirty` actually ran.
    #[inline]
    fn flush_ubo_for_report<D: PacketDeps<R>>(
        &mut self,
        fast_deps: &mut D,
        gpu_va: u64,
        op: u32,
        report_type: u32,
    ) -> bool {
        if !self.cb_updater.has_pending_dirty() {
            return false;
        }
        let needs_ubo_flush = self.cb_updater.has_staged_data() || {
            let is_syncpt = try_decode_syncpt_shim(gpu_va).is_some();
            let is_hw_query = !is_syncpt && op == 2 && matches!(report_type, 0x0b | 0x12 | 0x15);
            is_syncpt || (!is_hw_query && self.context.has_pending_sync())
        };
        if needs_ubo_flush {
            let (mm, _, bc, _) = fast_deps.get();
            self.cb_updater.flush_ubo_dirty(mm, bc);
            true
        } else {
            false
        }
    }

    #[inline]
    const fn pb_clean_page_slot(va_page: u64) -> usize {
        const { assert!(PB_CLEAN_PAGE_CACHE_SETS == 1024) };
        ((va_page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize
    }

    #[inline]
    fn resolve_host_page_ptr(mm: &MemoryManager, pa_page: u64) -> usize {
        let phys = mm.physical();
        let Some((base, backing_size)) = phys.backing_host_info() else {
            return 0;
        };
        if base == 0 {
            return 0;
        }
        let Some(backing_pa) = phys.translate_to_backing_pa(pa_page) else {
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

    #[inline]
    fn find_pb_clean_candidate(&self, va_page: u64) -> Option<(PbCleanEntry, u8)> {
        if self.pb_clean_last.va_page == va_page {
            return Some((self.pb_clean_last, 0));
        }
        if self.pb_clean_prev.va_page == va_page {
            return Some((self.pb_clean_prev, 1));
        }
        for &extra in &self.pb_clean_extra {
            if extra.va_page == va_page {
                return Some((extra, 1));
            }
        }
        let pair = &self.pb_clean_pages[Self::pb_clean_page_slot(va_page)];
        if pair[0].va_page == va_page {
            return Some((pair[0], 1));
        }
        if pair[1].va_page == va_page {
            return Some((pair[1], 2));
        }
        None
    }

    /// Drops only disposed `Arc<Buffer>` entries from `pb_unmod_bufs` when
    /// `buf_removal_gen` advances, preserving all live unmodified buffer slots
    /// in place so unrelated buffer evictions/merges never cause `buf_unmod`
    /// clean-pushbuffer misses.
    #[inline]
    fn prune_disposed_pb_unmod_bufs(&mut self, buf_removal_gen: u64) {
        if self.pb_unmod_bufs_gen == buf_removal_gen || self.pb_unmod_bufs_live == 0 {
            return;
        }
        self.pb_unmod_bufs_gen = buf_removal_gen;
        let mut live = 0usize;
        for slot in &mut *self.pb_unmod_bufs {
            if let Some((_, _, buf)) = slot.as_ref() {
                if buf.is_disposed() {
                    *slot = None;
                } else {
                    live += 1;
                }
            }
        }
        self.pb_unmod_bufs_live = live;
    }

    #[inline]
    fn entry_buf_matches_pb_clean(&self, entry: PbCleanEntry, buffer_cache: &BufferCache) -> bool {
        if entry.buf_slot == PB_STRICT_CLEAN_SLOT {
            return entry.buf_gen == buffer_cache.struct_gen_for_4m_bucket(entry.pa_page);
        }
        if entry.buf_slot == PB_PARTIAL_UNMOD_SLOT {
            return entry.buf_gen == buffer_cache.gpu_mod_gen_for_4m_bucket(entry.pa_page);
        }
        let slot = usize::from(entry.buf_slot);
        if slot >= PB_UNMOD_BUF_SLOTS {
            return false;
        }
        self.pb_unmod_bufs[slot]
            .as_ref()
            .is_some_and(|(bs, be, buf)| {
                entry.pa_page >= *bs
                    && entry.pa_page.saturating_add(0x1000) <= *be
                    && !buf.is_disposed()
                    && buf.fully_contains(entry.pa_page, 0x1000)
                    && !buf.is_modified(entry.pa_page, 0x1000)
            })
    }

    /// Registers a sole enclosing unmodified [`Buffer`] into a free (or
    /// already-matching) `pb_unmod_bufs` slot without evicting any live slot.
    /// Returns `None` when all [`PB_UNMOD_BUF_SLOTS`] slots are occupied so
    /// callers fall back cleanly to [`PB_PARTIAL_UNMOD_SLOT`] instead of
    /// round-robin eviction thrash.
    #[inline]
    fn try_register_pb_unmod_buf(&mut self, buf_removal_gen: u64, buf: Arc<Buffer>) -> Option<u8> {
        self.prune_disposed_pb_unmod_bufs(buf_removal_gen);
        let bs = buf.address();
        let be = buf.end_address();
        let mut first_free: Option<usize> = None;
        for (i, slot) in self.pb_unmod_bufs.iter_mut().enumerate() {
            if let Some((s, e, existing)) = slot.as_mut() {
                if existing.is_disposed() {
                    *slot = None;
                    self.pb_unmod_bufs_live = self.pb_unmod_bufs_live.saturating_sub(1);
                    if first_free.is_none() {
                        first_free = Some(i);
                    }
                } else if Arc::ptr_eq(existing, &buf) || (*s == bs && *e == be) {
                    *s = bs;
                    *e = be;
                    return Some(i as u8);
                }
            } else if first_free.is_none() {
                first_free = Some(i);
            }
        }
        let idx = first_free?;
        self.pb_unmod_bufs_live += 1;
        self.pb_unmod_bufs[idx] = Some((bs, be, buf));
        self.pb_unmod_bufs_gen = buf_removal_gen;
        Some(idx as u8)
    }

    /// Builds a [`PbCleanEntry`] for a 4 KiB page that overlaps one or more
    /// physical buffers with zero GPU-modified bytes (`!is_range_modified`).
    ///
    /// Uses [`PB_PARTIAL_UNMOD_SLOT`] (`gpu_mod_gen_for_4m_bucket`) by default
    /// so partial-page buffers, adjacent multi-buffer pages, merged buffers,
    /// and >64 buffers all validate in 1 atomic load with zero `Arc<Buffer>`
    /// slot pressure; if a prior [`PB_PARTIAL_UNMOD_SLOT`] entry on this page
    /// was just invalidated by a neighbor GPU write in the same 4 MiB bucket,
    /// promotes a sole enclosing unmodified buffer into a free `pb_unmod_bufs`
    /// slot when available.
    #[inline]
    fn build_pb_unmod_entry(
        &mut self,
        va_page: u64,
        pa_page: u64,
        remap_gen: u64,
        buf_removal_gen: u64,
        tex_gen: u64,
        host_page_ptr: usize,
        mod_bkt_gen: u64,
        stale_was_partial_unmod: bool,
        buffer_cache: &BufferCache,
    ) -> PbCleanEntry {
        if stale_was_partial_unmod {
            if let Some(buf) = buffer_cache
                .find_buffer_arc(pa_page, 0x1000)
                .filter(|b| b.fully_contains(pa_page, 0x1000))
            {
                if let Some(buf_slot) = self.try_register_pb_unmod_buf(buf_removal_gen, buf) {
                    return PbCleanEntry {
                        va_page,
                        pa_page,
                        remap_gen,
                        buf_gen: buf_removal_gen,
                        tex_gen,
                        host_page_ptr,
                        buf_slot,
                    };
                }
            }
        }
        PbCleanEntry {
            va_page,
            pa_page,
            remap_gen,
            buf_gen: mod_bkt_gen,
            tex_gen,
            host_page_ptr,
            buf_slot: PB_PARTIAL_UNMOD_SLOT,
        }
    }

    /// Looks up `va_page` in `pb_clean_pages` against per-bucket generations,
    /// returning the validated [`PbCleanEntry`] on hit.
    #[inline]
    fn lookup_pb_clean_page_with_caches(
        &mut self,
        va_page: u64,
        remap_gen: u64,
        buffer_cache: &BufferCache,
        buf_removal_gen: u64,
        texture_cache: &TextureCache<R>,
    ) -> Option<PbCleanEntry> {
        self.prune_disposed_pb_unmod_bufs(buf_removal_gen);
        let (entry, src) = self.find_pb_clean_candidate(va_page)?;
        if entry.remap_gen != remap_gen
            || entry.tex_gen != texture_cache.generation_for_64m_bucket(entry.pa_page)
            || !self.entry_buf_matches_pb_clean(entry, buffer_cache)
        {
            return None;
        }
        if src == 1 {
            self.set_pb_clean_mru(entry);
        } else if src == 2 {
            let slot = Self::pb_clean_page_slot(va_page);
            self.pb_clean_pages[slot].swap(0, 1);
            self.set_pb_clean_mru(entry);
        }
        Some(entry)
    }

    /// O(1) proof that the 4 KiB page `va_page` has zero GPU-modified buffer bytes,
    /// including what shaders may have written through the address of a buffer there.
    ///
    /// Uses `PB_STRICT_CLEAN_SLOT` or a live unmodified `pb_unmod_bufs` entry so
    /// indirect draw HLE macros can skip `translate` and
    /// `BufferCache::resolve_modified_indirect_buffer`.
    #[inline]
    pub(crate) fn is_pb_page_buffer_unmodified(
        &mut self,
        va_page: u64,
        memory_manager: &MemoryManager,
        buffer_cache: &BufferCache,
    ) -> bool {
        let Some((entry, src)) = self.find_pb_clean_candidate(va_page) else {
            return false;
        };
        if entry.remap_gen != memory_manager.remap_generation() {
            return false;
        }
        if self.pb_unmod_bufs_live != 0 {
            self.prune_disposed_pb_unmod_bufs(buffer_cache.removal_generation());
        }
        if !self.entry_buf_matches_pb_clean(entry, buffer_cache)
            || (entry.buf_slot != PB_STRICT_CLEAN_SLOT
                && buffer_cache.may_range_be_modified(entry.pa_page, 0x1000))
        {
            return false;
        }
        if src == 1 {
            self.set_pb_clean_mru(entry);
        } else if src == 2 {
            let slot = Self::pb_clean_page_slot(va_page);
            self.pb_clean_pages[slot].swap(0, 1);
            self.set_pb_clean_mru(entry);
        }
        true
    }

    #[inline]
    fn set_pb_clean_mru(&mut self, entry: PbCleanEntry) {
        if self.pb_clean_last.va_page == entry.va_page {
            self.pb_clean_last = entry;
            return;
        }
        if self.pb_clean_prev.va_page == entry.va_page {
            self.pb_clean_prev = self.pb_clean_last;
            self.pb_clean_last = entry;
            return;
        }
        let extra_len = self.pb_clean_extra.len();
        let pos = self
            .pb_clean_extra
            .iter()
            .position(|e| e.va_page == entry.va_page)
            .unwrap_or(extra_len - 1);
        for i in (1..=pos).rev() {
            self.pb_clean_extra[i] = self.pb_clean_extra[i - 1];
        }
        self.pb_clean_extra[0] = self.pb_clean_prev;
        self.pb_clean_prev = self.pb_clean_last;
        self.pb_clean_last = entry;
    }

    #[inline]
    fn insert_pb_clean_page(&mut self, entry: PbCleanEntry) {
        let pair = &mut self.pb_clean_pages[Self::pb_clean_page_slot(entry.va_page)];
        if pair[0].va_page == entry.va_page {
            pair[0] = entry;
        } else {
            pair[1] = pair[0];
            pair[0] = entry;
        }
        self.set_pb_clean_mru(entry);
    }

    /// Burst-hoisted wrapper around [`Self::validate_pb_pair_for_advance`]: when
    /// no cache-mutating operation ran since the last validated advance
    /// (`!*pb_gens_dirty`), checks only `mm.remap_generation()` and inline
    /// `pending_dirty` disjointness. When `*pb_gens_dirty`, validates BOTH
    /// strict AND `non_strict_mask != 0` caches in O(1) whenever
    /// `(remap_gen, buf_struct_gen, tex_gen, gpu_mod_gen, buf_removal_gen)` all
    /// match (with zero `active_page_flush_gen` gate — UBO CPU-dirty flushes
    /// never GPU-modify a buffer, and any `create_buffer` bumps `buf_struct_gen`).
    #[inline]
    fn resolve_pb_pages_for_advance<D: PacketDeps<R>>(
        &mut self,
        pb_gens_dirty: &mut bool,
        fast_deps: &mut D,
    ) -> [(u64, usize); BURST_PB_CLEAN_PAGES] {
        if self.pb_burst_cache.validated {
            let has_pending_dirty = self.cb_updater.has_pending_dirty();
            let fast_dirty_ok = !has_pending_dirty
                || (!self.cb_updater.has_staged_data()
                    && self.cb_updater.pending_dirty_len() <= PENDING_DIRTY_SLOTS);
            if fast_dirty_ok {
                let gens_ok = if !*pb_gens_dirty {
                    let (mm, _, _, _) = fast_deps.get();
                    mm.remap_generation() == self.pb_burst_cache.remap_gen
                } else if let Some((mm, bc, cur_tex_gen)) = fast_deps.fast_cache_gens() {
                    if mm.remap_generation() == self.pb_burst_cache.remap_gen
                        && bc.structure_generation() == self.pb_burst_cache.buf_struct_gen
                        && cur_tex_gen == self.pb_burst_cache.tex_gen
                        && (self.pb_burst_cache.non_strict_mask == 0
                            || (bc.gpu_mod_generation() == self.pb_burst_cache.gpu_mod_gen
                                && bc.removal_generation() == self.pb_burst_cache.buf_removal_gen))
                    {
                        *pb_gens_dirty = false;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if gens_ok {
                    if !has_pending_dirty
                        || (self.pb_burst_cache.pages_bloom
                            & self.cb_updater.pending_dirty_page_bloom())
                            == 0
                    {
                        return self.pb_burst_cache.pages;
                    }
                    let mut out = self.pb_burst_cache.pages;
                    for i in 0..BURST_PB_CLEAN_PAGES {
                        if out[i].1 != 0 {
                            let e = self.pb_burst_cache.entries[i];
                            if !self
                                .cb_updater
                                .pending_dirty_disjoint_fast(e.va_page, e.pa_page)
                            {
                                out[i] = (u64::MAX, 0);
                            }
                        }
                    }
                    return out;
                }
            }
        }
        let pages = self.validate_pb_pair_for_advance(fast_deps);
        *pb_gens_dirty = !self.pb_burst_cache.validated;
        pages
    }

    /// Validates the persisted 16-page (8×2-way) [`BurstPbCleanCache`] in place
    /// for single-call same-page fast advance.
    ///
    /// Stays on the fast path even when `cb_updater` has `1..=PENDING_DIRTY_SLOTS`
    /// coalesced direct dirty UBO spans (`!has_staged_data() && pending_dirty_len() <= 8`)
    /// by checking inline VA/PA page disjointness against `pending_dirty[0..len]`,
    /// and revalidates per-entry 4 MiB buffer / 64 MiB texture buckets when
    /// unrelated allocations advance global `structure_generation` or `tex_gen`.
    #[inline]
    fn validate_pb_pair_for_advance<D: PacketDeps<R>>(
        &mut self,
        fast_deps: &mut D,
    ) -> [(u64, usize); BURST_PB_CLEAN_PAGES] {
        if self
            .pb_burst_cache
            .entries
            .iter()
            .all(|e| e.host_page_ptr == 0)
        {
            return [(u64::MAX, 0); BURST_PB_CLEAN_PAGES];
        }
        let has_pending_dirty = self.cb_updater.has_pending_dirty();
        let fast_dirty_ok = !has_pending_dirty
            || (!self.cb_updater.has_staged_data()
                && self.cb_updater.pending_dirty_len() <= PENDING_DIRTY_SLOTS);
        if fast_dirty_ok && self.pb_burst_cache.validated {
            let mut revalidate_tex_info: Option<(u64, u64, bool, u64, u64)> = None;
            if let Some((mm, bc, cur_tex_gen)) = fast_deps.fast_cache_gens() {
                if mm.remap_generation() == self.pb_burst_cache.remap_gen {
                    let cur_buf_struct_gen = bc.structure_generation();
                    let cur_gpu_mod_gen = bc.gpu_mod_generation();
                    let cur_buf_removal_gen = bc.removal_generation();
                    let gens_exact = cur_buf_struct_gen == self.pb_burst_cache.buf_struct_gen
                        && cur_tex_gen == self.pb_burst_cache.tex_gen;
                    if gens_exact {
                        let non_strict_ok = if self.pb_burst_cache.non_strict_mask == 0
                            || (cur_gpu_mod_gen == self.pb_burst_cache.gpu_mod_gen
                                && cur_buf_removal_gen == self.pb_burst_cache.buf_removal_gen)
                        {
                            true
                        } else {
                            if self.pb_unmod_bufs_live != 0 {
                                self.prune_disposed_pb_unmod_bufs(cur_buf_removal_gen);
                            }
                            let ok = (0..BURST_PB_CLEAN_PAGES).all(|i| {
                                (self.pb_burst_cache.non_strict_mask & (1u16 << i)) == 0
                                    || self.entry_buf_matches_pb_clean(
                                        self.pb_burst_cache.entries[i],
                                        bc,
                                    )
                            });
                            if ok {
                                self.pb_burst_cache.gpu_mod_gen = cur_gpu_mod_gen;
                                self.pb_burst_cache.buf_removal_gen = cur_buf_removal_gen;
                            }
                            ok
                        };
                        if non_strict_ok {
                            if !has_pending_dirty
                                || (self.pb_burst_cache.pages_bloom
                                    & self.cb_updater.pending_dirty_page_bloom())
                                    == 0
                            {
                                return self.pb_burst_cache.pages;
                            }
                            let mut out = self.pb_burst_cache.pages;
                            for i in 0..BURST_PB_CLEAN_PAGES {
                                if out[i].1 != 0 {
                                    let e = self.pb_burst_cache.entries[i];
                                    if !self
                                        .cb_updater
                                        .pending_dirty_disjoint_fast(e.va_page, e.pa_page)
                                    {
                                        out[i] = (u64::MAX, 0);
                                    }
                                }
                            }
                            return out;
                        }
                    } else {
                        // Unrelated buffer/texture allocation bumped global gens:
                        // first revalidate per-entry 4M buffer buckets and live
                        // unmodified buffers while holding `(mm, bc)`, then release
                        // `fast_deps` before checking per-entry 64M texture buckets.
                        let buf_changed = cur_buf_struct_gen != self.pb_burst_cache.buf_struct_gen;
                        let tex_changed = cur_tex_gen != self.pb_burst_cache.tex_gen;
                        if self.pb_unmod_bufs_live != 0 {
                            self.prune_disposed_pb_unmod_bufs(cur_buf_removal_gen);
                        }
                        let mut any_buf_ok = false;
                        for i in 0..BURST_PB_CLEAN_PAGES {
                            if self.pb_burst_cache.pages[i].1 == 0 {
                                continue;
                            }
                            let e = self.pb_burst_cache.entries[i];
                            let buf_ok = if !buf_changed && e.buf_slot == PB_STRICT_CLEAN_SLOT {
                                true
                            } else {
                                self.entry_buf_matches_pb_clean(e, bc)
                            };
                            if buf_ok {
                                any_buf_ok = true;
                            } else {
                                self.pb_burst_cache.pages[i] = (u64::MAX, 0);
                                self.pb_burst_cache.non_strict_mask &= !(1u16 << i);
                            }
                        }
                        if any_buf_ok {
                            revalidate_tex_info = Some((
                                cur_buf_struct_gen,
                                cur_tex_gen,
                                tex_changed,
                                cur_gpu_mod_gen,
                                cur_buf_removal_gen,
                            ));
                        }
                    }
                }
            }
            if let Some((
                cur_buf_struct_gen,
                cur_tex_gen,
                tex_changed,
                cur_gpu_mod_gen,
                cur_buf_removal_gen,
            )) = revalidate_tex_info
            {
                let mut any_valid = !tex_changed;
                if tex_changed {
                    let mut last_tex_bkt = u64::MAX;
                    let mut last_tex_val = u64::MAX;
                    for i in 0..BURST_PB_CLEAN_PAGES {
                        if self.pb_burst_cache.pages[i].1 == 0 {
                            continue;
                        }
                        let e = self.pb_burst_cache.entries[i];
                        let bkt = e.pa_page >> 26;
                        let cur_bkt_tex = if bkt == last_tex_bkt {
                            last_tex_val
                        } else if let Some((_, _, tg)) = fast_deps.fast_pb_bucket_gens(e.pa_page) {
                            last_tex_bkt = bkt;
                            last_tex_val = tg;
                            tg
                        } else {
                            u64::MAX
                        };
                        if e.tex_gen == cur_bkt_tex {
                            any_valid = true;
                        } else {
                            self.pb_burst_cache.pages[i] = (u64::MAX, 0);
                            self.pb_burst_cache.non_strict_mask &= !(1u16 << i);
                        }
                    }
                }
                if any_valid {
                    self.pb_burst_cache.buf_struct_gen = cur_buf_struct_gen;
                    self.pb_burst_cache.tex_gen = cur_tex_gen;
                    self.pb_burst_cache.gpu_mod_gen = cur_gpu_mod_gen;
                    self.pb_burst_cache.buf_removal_gen = cur_buf_removal_gen;
                    self.pb_burst_cache.recompute_pages_bloom();
                    if !has_pending_dirty
                        || (self.pb_burst_cache.pages_bloom
                            & self.cb_updater.pending_dirty_page_bloom())
                            == 0
                    {
                        return self.pb_burst_cache.pages;
                    }
                    let mut out = self.pb_burst_cache.pages;
                    for i in 0..BURST_PB_CLEAN_PAGES {
                        if out[i].1 != 0 {
                            let e = self.pb_burst_cache.entries[i];
                            if !self
                                .cb_updater
                                .pending_dirty_disjoint_fast(e.va_page, e.pa_page)
                            {
                                out[i] = (u64::MAX, 0);
                            }
                        }
                    }
                    return out;
                }
            }
            self.pb_burst_cache.validated = false;
        }
        self.validate_pb_pair_for_advance_slow(fast_deps, has_pending_dirty)
    }

    #[inline]
    fn validate_pb_pair_for_advance_slow<D: PacketDeps<R>>(
        &mut self,
        fast_deps: &mut D,
        has_pending_dirty: bool,
    ) -> [(u64, usize); BURST_PB_CLEAN_PAGES] {
        let mut pages = [(u64::MAX, 0usize); BURST_PB_CLEAN_PAGES];
        let mut non_strict_mask = 0u16;
        let has_staged = has_pending_dirty && self.cb_updater.has_staged_data();
        let mut cand_ok = [false; BURST_PB_CLEAN_PAGES];
        let mut any_cand = false;
        let mut first_pa = 0u64;
        for i in 0..BURST_PB_CLEAN_PAGES {
            let e = self.pb_burst_cache.entries[i];
            if e.host_page_ptr == 0 {
                continue;
            }
            if (i & 1) == 1 && self.pb_burst_cache.entries[i - 1].va_page == e.va_page {
                continue;
            }
            if has_staged
                && self
                    .cb_updater
                    .pending_may_overlap_page(e.va_page, e.pa_page)
            {
                continue;
            }
            cand_ok[i] = true;
            if !any_cand {
                first_pa = e.pa_page;
                any_cand = true;
            }
        }
        if !any_cand {
            self.pb_burst_cache.validated = false;
            return pages;
        }
        let first_bkt = first_pa >> 26;
        let (remap_gen, tex_gen_first, mut any_valid, pending_other_bkt) = {
            let Some((mm, bc, tex_gen_first)) = fast_deps.fast_pb_bucket_gens(first_pa) else {
                self.pb_burst_cache.validated = false;
                return pages;
            };
            let remap_gen = mm.remap_generation();
            if self.pb_unmod_bufs_live != 0 {
                self.prune_disposed_pb_unmod_bufs(bc.removal_generation());
            }
            let mut any_valid = false;
            let mut pending_other_bkt = 0u16;
            for i in 0..BURST_PB_CLEAN_PAGES {
                if !cand_ok[i] {
                    continue;
                }
                let e = self.pb_burst_cache.entries[i];
                if e.remap_gen != remap_gen {
                    continue;
                }
                if !self.entry_buf_matches_pb_clean(e, bc) {
                    continue;
                }
                if (e.pa_page >> 26) == first_bkt {
                    if e.tex_gen == tex_gen_first {
                        pages[i] = (e.va_page, e.host_page_ptr);
                        if e.buf_slot != PB_STRICT_CLEAN_SLOT {
                            non_strict_mask |= 1u16 << i;
                        }
                        any_valid = true;
                    }
                } else {
                    pending_other_bkt |= 1u16 << i;
                }
            }
            (remap_gen, tex_gen_first, any_valid, pending_other_bkt)
        };
        if pending_other_bkt != 0 {
            let mut last_bkt = first_bkt;
            let mut last_tex_gen = tex_gen_first;
            for i in 0..BURST_PB_CLEAN_PAGES {
                if (pending_other_bkt & (1u16 << i)) == 0 {
                    continue;
                }
                let e = self.pb_burst_cache.entries[i];
                let bkt = e.pa_page >> 26;
                let bkt_tex_gen = if bkt == last_bkt {
                    last_tex_gen
                } else if let Some((_, _, tg)) = fast_deps.fast_pb_bucket_gens(e.pa_page) {
                    last_bkt = bkt;
                    last_tex_gen = tg;
                    tg
                } else {
                    continue;
                };
                if e.tex_gen == bkt_tex_gen {
                    pages[i] = (e.va_page, e.host_page_ptr);
                    if e.buf_slot != PB_STRICT_CLEAN_SLOT {
                        non_strict_mask |= 1u16 << i;
                    }
                    any_valid = true;
                }
            }
        }
        let can_cache_validated = !has_staged
            && any_valid
            && (!has_pending_dirty || self.cb_updater.pending_dirty_len() <= PENDING_DIRTY_SLOTS);
        if can_cache_validated {
            if let Some((mm_g, bc_g, global_tex_gen)) = fast_deps.fast_cache_gens() {
                if mm_g.remap_generation() == remap_gen {
                    self.pb_burst_cache.pages = pages;
                    self.pb_burst_cache.remap_gen = remap_gen;
                    self.pb_burst_cache.buf_struct_gen = bc_g.structure_generation();
                    self.pb_burst_cache.tex_gen = global_tex_gen;
                    self.pb_burst_cache.gpu_mod_gen = bc_g.gpu_mod_generation();
                    self.pb_burst_cache.buf_removal_gen = bc_g.removal_generation();
                    self.pb_burst_cache.non_strict_mask = non_strict_mask;
                    self.pb_burst_cache.validated = true;
                    self.pb_burst_cache.recompute_pages_bloom();
                    if has_pending_dirty
                        && (self.pb_burst_cache.pages_bloom
                            & self.cb_updater.pending_dirty_page_bloom())
                            != 0
                    {
                        let mut out = pages;
                        for i in 0..BURST_PB_CLEAN_PAGES {
                            if out[i].1 != 0 {
                                let e = self.pb_burst_cache.entries[i];
                                if !self
                                    .cb_updater
                                    .pending_dirty_disjoint_fast(e.va_page, e.pa_page)
                                {
                                    out[i] = (u64::MAX, 0);
                                }
                            }
                        }
                        return out;
                    }
                    return pages;
                }
            }
        }
        self.pb_burst_cache.validated = false;
        pages
    }

    /// Re-validates the burst-hoisted [`PbCleanEntry`] against live bucket
    /// generations when `!cb_updater.pending_may_overlap_page(va_page, pa_page)`,
    /// returning `(va_page, host_page_ptr)` for single-call same-page fast
    /// advance or `(u64::MAX, 0)` on miss/invalidation.
    #[cfg(test)]
    #[inline]
    fn validate_last_pb_clean_for_advance<D: PacketDeps<R>>(
        &mut self,
        last_pb: PbCleanEntry,
        fast_deps: &mut D,
    ) -> (u64, usize) {
        if last_pb.host_page_ptr == 0
            || self
                .cb_updater
                .pending_may_overlap_page(last_pb.va_page, last_pb.pa_page)
        {
            return (u64::MAX, 0);
        }
        let Some((mm, bc, tex_bucket_gen)) = fast_deps.fast_pb_bucket_gens(last_pb.pa_page) else {
            return (u64::MAX, 0);
        };
        if mm.remap_generation() != last_pb.remap_gen || tex_bucket_gen != last_pb.tex_gen {
            return (u64::MAX, 0);
        }
        if self.pb_unmod_bufs_live != 0 {
            self.prune_disposed_pb_unmod_bufs(bc.removal_generation());
        }
        let buf_ok = self.entry_buf_matches_pb_clean(last_pb, bc);
        if buf_ok {
            (last_pb.va_page, last_pb.host_page_ptr)
        } else {
            (u64::MAX, 0)
        }
    }

    /// Single-page ultra-fast clean-pushbuffer lookup using per-bucket
    /// generations (`fast_pb_bucket_gens` + 4 MiB buffer buckets), returning
    /// the validated [`PbCleanEntry`] without constructing a full 12-field
    /// `StateUpdaterDeps`.
    #[inline]
    fn try_lookup_pb_clean_single_page<D: PacketDeps<R>>(
        &mut self,
        first_page: u64,
        fast_deps: &mut D,
        diag: bool,
    ) -> Option<PbCleanEntry> {
        let (entry, src) = self.find_pb_clean_candidate(first_page)?;
        let (mm, bc, tex_bucket_gen) = fast_deps.fast_pb_bucket_gens(entry.pa_page)?;
        let remap_gen = mm.remap_generation();
        if entry.remap_gen != remap_gen || entry.tex_gen != tex_bucket_gen {
            return None;
        }
        if self.pb_unmod_bufs_live != 0 {
            self.prune_disposed_pb_unmod_bufs(bc.removal_generation());
        }
        if !self.entry_buf_matches_pb_clean(entry, bc)
            || self
                .cb_updater
                .pending_may_overlap_page(first_page, entry.pa_page)
        {
            return None;
        }
        if src == 1 {
            self.set_pb_clean_mru(entry);
        } else if src == 2 {
            let slot = Self::pb_clean_page_slot(first_page);
            self.pb_clean_pages[slot].swap(0, 1);
            self.set_pb_clean_mru(entry);
        }
        if diag {
            sub0_diag::record_pb_clean(true);
            pb_clean_diag::record_hit(entry.buf_slot == PB_STRICT_CLEAN_SLOT);
        }
        Some(entry)
    }

    /// Two-page ultra-fast clean-pushbuffer lookup using `fast_pb_bucket_gens`
    /// and 4 MiB buffer buckets, skipping `fast_deps.full()` and returning
    /// `(pa0, host0, pa1, host1)` so 2-page GPFIFO entries avoid double
    /// translation.
    #[inline]
    fn try_lookup_pb_clean_two_page<D: PacketDeps<R>>(
        &mut self,
        first_page: u64,
        last_page: u64,
        fast_deps: &mut D,
        diag: bool,
    ) -> Option<PbCleanHit> {
        let (entry0, src0) = self.find_pb_clean_candidate(first_page)?;
        let (entry1, src1) = self.find_pb_clean_candidate(last_page)?;
        let same_tex_bucket = (entry0.pa_page >> 26) == (entry1.pa_page >> 26);
        let (mm, bc, tex_bucket_gen0) = fast_deps.fast_pb_bucket_gens(entry0.pa_page)?;
        let remap_gen = mm.remap_generation();
        if entry0.remap_gen != remap_gen
            || entry1.remap_gen != remap_gen
            || entry0.tex_gen != tex_bucket_gen0
            || (same_tex_bucket && entry1.tex_gen != tex_bucket_gen0)
        {
            return None;
        }
        let both_strict =
            entry0.buf_slot == PB_STRICT_CLEAN_SLOT && entry1.buf_slot == PB_STRICT_CLEAN_SLOT;
        if self.pb_unmod_bufs_live != 0 {
            self.prune_disposed_pb_unmod_bufs(bc.removal_generation());
        }
        if !self.entry_buf_matches_pb_clean(entry0, bc)
            || !self.entry_buf_matches_pb_clean(entry1, bc)
            || self
                .cb_updater
                .pending_may_overlap_page(first_page, entry0.pa_page)
            || self
                .cb_updater
                .pending_may_overlap_page(last_page, entry1.pa_page)
        {
            return None;
        }
        if !same_tex_bucket {
            let (_, _, tex_bucket_gen1) = fast_deps.fast_pb_bucket_gens(entry1.pa_page)?;
            if entry1.tex_gen != tex_bucket_gen1 {
                return None;
            }
        }
        let slot0 = Self::pb_clean_page_slot(first_page);
        let slot1 = Self::pb_clean_page_slot(last_page);
        if src0 == 2 {
            self.pb_clean_pages[slot0].swap(0, 1);
        }
        if src1 == 2 && slot0 != slot1 {
            self.pb_clean_pages[slot1].swap(0, 1);
        }
        self.set_pb_clean_mru(entry1);
        if diag {
            sub0_diag::record_pb_clean(true);
            pb_clean_diag::record_hit(both_strict);
        }
        Some(PbCleanHit::TwoPage {
            pa0: entry0.pa_page,
            host0: entry0.host_page_ptr,
            pa1: entry1.pa_page,
            host1: entry1.host_page_ptr,
            page1_whole: Some(entry1),
        })
    }

    /// Multi-page (`3..=16` pages, up to 64 KiB) ultra-fast clean-pushbuffer
    /// lookup via `pb_clean_pages`, checking shared `remap_gen`, per-64-MiB
    /// `tex_gen`, per-4-MiB `buf_gen` (or live unmodified `pb_unmod_bufs`),
    /// and `!cb_updater.pending_may_overlap_page(...)` for every page.
    ///
    /// Populates `multi_hosts[..page_count]` with cached linear-DRAM backing
    /// page pointers so `FifoEntryFeed` copies the entry directly without a
    /// second GPU page-table walk.
    #[inline]
    fn try_lookup_pb_clean_multi_page<D: PacketDeps<R>>(
        &mut self,
        first_page: u64,
        page_count: usize,
        fast_deps: &mut D,
        diag: bool,
        multi_hosts: &mut [usize; MAX_PB_CLEAN_MULTI_PAGES],
    ) -> Option<PbCleanHit> {
        debug_assert!((3..=MAX_PB_CLEAN_MULTI_PAGES).contains(&page_count));
        let mut entries = [PbCleanEntry::EMPTY; MAX_PB_CLEAN_MULTI_PAGES];
        let mut srcs = [0u8; MAX_PB_CLEAN_MULTI_PAGES];
        for i in 0..page_count {
            let va_page = first_page.wrapping_add((i as u64) << 12);
            let (entry, src) = self.find_pb_clean_candidate(va_page)?;
            entries[i] = entry;
            srcs[i] = src;
        }
        let cached_tex_bucket = entries[0].pa_page >> 26;
        let (mm, bc, cached_tex_gen) = fast_deps.fast_pb_bucket_gens(entries[0].pa_page)?;
        let remap_gen = mm.remap_generation();
        let mut all_strict = true;
        for &e in &entries[..page_count] {
            if e.remap_gen != remap_gen {
                return None;
            }
            if e.buf_slot != PB_STRICT_CLEAN_SLOT {
                all_strict = false;
            }
        }
        if self.pb_unmod_bufs_live != 0 {
            self.prune_disposed_pb_unmod_bufs(bc.removal_generation());
        }
        let mut need_other_tex_bucket = false;
        for (i, &e) in entries[..page_count].iter().enumerate() {
            let va_page = first_page.wrapping_add((i as u64) << 12);
            if !self.entry_buf_matches_pb_clean(e, bc)
                || self.cb_updater.pending_may_overlap_page(va_page, e.pa_page)
            {
                return None;
            }
            if (e.pa_page >> 26) == cached_tex_bucket {
                if e.tex_gen != cached_tex_gen {
                    return None;
                }
            } else {
                need_other_tex_bucket = true;
            }
        }
        if need_other_tex_bucket {
            let mut last_bucket = cached_tex_bucket;
            let mut last_gen = cached_tex_gen;
            for &e in &entries[..page_count] {
                let bucket = e.pa_page >> 26;
                if bucket == cached_tex_bucket {
                    continue;
                }
                let tgen = if bucket == last_bucket {
                    last_gen
                } else {
                    let (_, _, g) = fast_deps.fast_pb_bucket_gens(e.pa_page)?;
                    last_bucket = bucket;
                    last_gen = g;
                    g
                };
                if e.tex_gen != tgen {
                    return None;
                }
            }
        }
        let host0 = entries[0].host_page_ptr;
        let mut contiguous = host0 != 0;
        for (i, &e) in entries[..page_count].iter().enumerate() {
            let h = e.host_page_ptr;
            multi_hosts[i] = h;
            if contiguous && host0.checked_add(i * 0x1000) != Some(h) {
                contiguous = false;
            }
            if srcs[i] == 2 {
                let va_page = first_page.wrapping_add((i as u64) << 12);
                let slot = Self::pb_clean_page_slot(va_page);
                if self.pb_clean_pages[slot][1].va_page == va_page {
                    self.pb_clean_pages[slot].swap(0, 1);
                }
            }
        }
        let last_entry = entries[page_count - 1];
        self.set_pb_clean_mru(last_entry);
        if diag {
            sub0_diag::record_pb_clean(true);
            pb_clean_diag::record_hit(all_strict);
        }
        Some(PbCleanHit::MultiPage {
            page_count: page_count as u8,
            contiguous,
            last_page_whole: Some(last_entry),
        })
    }

    /// Cold/miss verification and `pb_clean_pages` population for multi-page
    /// (`3..=16` pages) pushbuffer entries.
    fn verify_pb_clean_multi_page_slow(
        &mut self,
        va: u64,
        end_va: u64,
        first_page: u64,
        page_count: usize,
        deps: &mut StateUpdaterDeps<'_, R>,
        remap_gen: u64,
        mut buf_removal_gen: u64,
        global_tex_gen: u64,
        diag: bool,
        multi_hosts: &mut [usize; MAX_PB_CLEAN_MULTI_PAGES],
    ) -> Option<PbCleanHit> {
        debug_assert!((3..=MAX_PB_CLEAN_MULTI_PAGES).contains(&page_count));
        let mut pa_pages = [crate::memory::PTE_UNMAPPED; MAX_PB_CLEAN_MULTI_PAGES];
        let mut hosts = [0usize; MAX_PB_CLEAN_MULTI_PAGES];
        let mut stale_same_map = [None; MAX_PB_CLEAN_MULTI_PAGES];
        let mut need_ubo_flush = false;

        for i in 0..page_count {
            let va_page = first_page.wrapping_add((i as u64) << 12);
            let stale = self
                .find_pb_clean_candidate(va_page)
                .map(|(e, _)| e)
                .filter(|e| e.remap_gen == remap_gen);
            let (pa_page, host_page_ptr) = if let Some(e) = stale {
                (e.pa_page, e.host_page_ptr)
            } else {
                let pa_page = deps.memory_manager.translate(va_page);
                if pa_page == crate::memory::PTE_UNMAPPED {
                    if diag {
                        sub0_diag::record_pb_clean(false);
                    }
                    return None;
                }
                (
                    pa_page,
                    Self::resolve_host_page_ptr(deps.memory_manager, pa_page),
                )
            };
            stale_same_map[i] = stale;
            pa_pages[i] = pa_page;
            hosts[i] = host_page_ptr;
            if !need_ubo_flush && self.cb_updater.pending_may_overlap_page(va_page, pa_page) {
                need_ubo_flush = true;
            }
        }

        if need_ubo_flush {
            let tex_cache = &*deps.texture_cache;
            let mut has_tex_overlap = |p: u64| tex_cache.has_overlap_range(p, 0x1000);
            self.cb_updater.flush_ubo_dirty_with_tex(
                deps.memory_manager,
                deps.buffer_cache,
                Some((global_tex_gen, &mut has_tex_overlap)),
            );
            buf_removal_gen = deps.buffer_cache.removal_generation();
        }
        self.prune_disposed_pb_unmod_bufs(buf_removal_gen);

        let mut last_page_whole = None;
        for i in 0..page_count {
            let va_page = first_page.wrapping_add((i as u64) << 12);
            let pa_page = pa_pages[i];
            let host_page_ptr = hosts[i];
            let stale = stale_same_map[i];
            let page_off = if i == 0 { va & 0xFFF } else { 0 };
            let page_end_off = if i + 1 == page_count {
                ((end_va - 1) & 0xFFF) + 1
            } else {
                0x1000
            };
            let page_sub_len = page_end_off - page_off;

            let tex_bucket_gen = deps.texture_cache.generation_for_64m_bucket(pa_page);
            let tex_already_clean = stale.is_some_and(|e| e.tex_gen == tex_bucket_gen);
            let whole_entry =
                if !tex_already_clean && deps.texture_cache.has_overlap_range(pa_page, 0x1000) {
                    let pa = pa_page | page_off;
                    if deps.buffer_cache.is_range_modified(pa, page_sub_len)
                        || deps.texture_cache.has_overlap_range(pa, page_sub_len)
                    {
                        if diag {
                            sub0_diag::record_pb_clean(false);
                        }
                        return None;
                    }
                    None
                } else if let Some(s) =
                    stale.filter(|&e| self.entry_buf_matches_pb_clean(e, deps.buffer_cache))
                {
                    if s.tex_gen == tex_bucket_gen {
                        Some(s)
                    } else {
                        let refreshed = PbCleanEntry {
                            tex_gen: tex_bucket_gen,
                            ..s
                        };
                        self.insert_pb_clean_page(refreshed);
                        Some(refreshed)
                    }
                } else if deps
                    .buffer_cache
                    .has_physical_buffer_overlap(pa_page, 0x1000)
                {
                    let mod_bkt_gen = deps.buffer_cache.gpu_mod_gen_for_4m_bucket(pa_page);
                    if deps.buffer_cache.is_range_modified(pa_page, 0x1000) {
                        if deps
                            .buffer_cache
                            .is_range_modified(pa_page | page_off, page_sub_len)
                        {
                            if diag {
                                sub0_diag::record_pb_clean(false);
                            }
                            return None;
                        }
                        None
                    } else {
                        let fresh = self.build_pb_unmod_entry(
                            va_page,
                            pa_page,
                            remap_gen,
                            buf_removal_gen,
                            tex_bucket_gen,
                            host_page_ptr,
                            mod_bkt_gen,
                            stale.is_some_and(|e| e.buf_slot == PB_PARTIAL_UNMOD_SLOT),
                            deps.buffer_cache,
                        );
                        self.insert_pb_clean_page(fresh);
                        Some(fresh)
                    }
                } else {
                    let fresh = PbCleanEntry {
                        va_page,
                        pa_page,
                        remap_gen,
                        buf_gen: deps.buffer_cache.struct_gen_for_4m_bucket(pa_page),
                        tex_gen: tex_bucket_gen,
                        host_page_ptr,
                        buf_slot: PB_STRICT_CLEAN_SLOT,
                    };
                    self.insert_pb_clean_page(fresh);
                    Some(fresh)
                };
            if i + 1 == page_count {
                last_page_whole = whole_entry;
                if let Some(last_e) = whole_entry {
                    self.set_pb_clean_mru(last_e);
                }
            }
        }

        let host0 = hosts[0];
        let mut contiguous = host0 != 0;
        for (i, &h) in hosts[..page_count].iter().enumerate() {
            multi_hosts[i] = h;
            if contiguous && host0.checked_add(i * 0x1000) != Some(h) {
                contiguous = false;
            }
        }
        if diag {
            sub0_diag::record_pb_clean(false);
        }
        Some(PbCleanHit::MultiPage {
            page_count: page_count as u8,
            contiguous,
            last_page_whole,
        })
    }

    /// Checks whether the lazy pushbuffer range `[va, va + byte_len)` is clean
    /// (free of GPU-modified buffers and overlapping cached textures) using the
    /// L0 + 1024-set × 2-way whole-page clean cache validated against per-4-MiB
    /// buffer and per-64-MiB texture bucket generations plus live
    /// `Buffer::is_modified` checks for unmodified-buffer pages.
    ///
    /// Returns [`PbCleanHit`] carrying pre-validated `(pa, host)` page info for
    /// 1-page, 2-page, and 3..=16-page entries so lazy pushbuffer reads skip
    /// double translation.
    #[inline]
    fn is_pb_range_clean_pa<D: PacketDeps<R>>(
        &mut self,
        va: u64,
        byte_len: usize,
        fast_deps: &mut D,
        diag: bool,
        multi_hosts: &mut [usize; MAX_PB_CLEAN_MULTI_PAGES],
    ) -> Option<PbCleanHit> {
        if byte_len == 0 {
            return Some(PbCleanHit::Uncached);
        }
        let end_va = va.checked_add(byte_len as u64)?;
        let first_page = va & !0xFFF;
        let last_page = (end_va - 1) & !0xFFF;
        let page_count = ((last_page - first_page) >> 12) as usize + 1;
        let single_page = page_count == 1;

        if single_page {
            if let Some(entry) = self.try_lookup_pb_clean_single_page(first_page, fast_deps, diag) {
                return Some(PbCleanHit::Single {
                    pa: entry.pa_page,
                    host: entry.host_page_ptr,
                    whole_page: Some(entry),
                });
            }
        } else if page_count == 2 {
            if let Some(hit) =
                self.try_lookup_pb_clean_two_page(first_page, last_page, fast_deps, diag)
            {
                return Some(hit);
            }
        } else if page_count <= MAX_PB_CLEAN_MULTI_PAGES {
            if let Some(hit) = self.try_lookup_pb_clean_multi_page(
                first_page,
                page_count,
                fast_deps,
                diag,
                multi_hosts,
            ) {
                return Some(hit);
            }
        } else {
            let flushed_staged = if self.cb_updater.has_staged_data() {
                let (mm, _, bc, _) = fast_deps.get();
                self.cb_updater.flush_ubo_dirty(mm, bc);
                true
            } else {
                false
            };
            if let Some(deps) = fast_deps.full() {
                let span_bytes = (page_count as u64) * 0x1000;
                if let Some(pa0) = deps
                    .memory_manager
                    .translate_contiguous(first_page, span_bytes as usize)
                {
                    let off = va & 0xFFF;
                    let pa_start = pa0 | off;
                    let len_u64 = byte_len as u64;
                    if !deps.buffer_cache.is_range_modified(pa_start, len_u64)
                        && !deps.texture_cache.has_overlap_range(pa_start, len_u64)
                    {
                        if (off & 3) == 0 {
                            let phys = deps.memory_manager.physical();
                            if let Some((base, backing_size)) = phys.backing_host_info() {
                                if base != 0 {
                                    if let Some((backing_pa, run_len)) =
                                        phys.translate_contiguous_backing_run(pa0, span_bytes)
                                    {
                                        if run_len >= span_bytes {
                                            if let Some(host_base) = usize::try_from(backing_pa)
                                                .ok()
                                                .and_then(|o| o.checked_add(off as usize))
                                                .filter(|&o| {
                                                    o.checked_add(byte_len)
                                                        .is_some_and(|e| e <= backing_size)
                                                })
                                                .and_then(|o| base.checked_add(o))
                                                .filter(|&p| (p & 3) == 0)
                                            {
                                                return Some(PbCleanHit::ContiguousSpan {
                                                    host_base,
                                                    flushed_staged,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        return Some(PbCleanHit::Uncached);
                    }
                    return None;
                }
            }
            return fast_deps
                .is_clean_gpu_va_range(va, byte_len)
                .then_some(PbCleanHit::Uncached);
        }

        let Some(mut deps) = fast_deps.full() else {
            if self.cb_updater.has_staged_data() {
                let (mm, _, bc, _) = fast_deps.get();
                self.cb_updater.flush_ubo_dirty(mm, bc);
            }
            return fast_deps
                .is_clean_gpu_va_range(va, byte_len)
                .then_some(PbCleanHit::Uncached);
        };
        let remap_gen = deps.memory_manager.remap_generation();
        let mut buf_removal_gen = deps.buffer_cache.removal_generation();
        let global_tex_gen = deps.texture_cache.generation();

        if page_count >= 3 {
            return self.verify_pb_clean_multi_page_slow(
                va,
                end_va,
                first_page,
                page_count,
                &mut deps,
                remap_gen,
                buf_removal_gen,
                global_tex_gen,
                diag,
                multi_hosts,
            );
        }

        if single_page {
            let existing = self.find_pb_clean_candidate(first_page).map(|(e, _)| e);
            if diag {
                sub0_diag::record_pb_clean(false);
                pb_clean_diag::record_miss_cause(existing.is_some());
            }
            // Reuse `pa_page` + `host_page_ptr` on a `va_page` + `remap_gen` hit
            // with stale `buf_gen` or `tex_gen`, skipping `mm.translate` and
            // re-checking only whichever cache generation actually changed.
            let stale_same_map = existing.filter(|e| e.remap_gen == remap_gen);
            let (pa_page, host_page_ptr) = if let Some(stale) = stale_same_map {
                (stale.pa_page, stale.host_page_ptr)
            } else {
                let pa_page = deps.memory_manager.translate(first_page);
                if pa_page == crate::memory::PTE_UNMAPPED {
                    return None;
                }
                (
                    pa_page,
                    Self::resolve_host_page_ptr(deps.memory_manager, pa_page),
                )
            };
            if self
                .cb_updater
                .pending_may_overlap_page(first_page, pa_page)
            {
                let tex_cache = &*deps.texture_cache;
                let mut has_tex_overlap = |p: u64| tex_cache.has_overlap_range(p, 0x1000);
                self.cb_updater.flush_ubo_dirty_with_tex(
                    deps.memory_manager,
                    deps.buffer_cache,
                    Some((global_tex_gen, &mut has_tex_overlap)),
                );
                buf_removal_gen = deps.buffer_cache.removal_generation();
            }
            self.prune_disposed_pb_unmod_bufs(buf_removal_gen);
            let tex_bucket_gen = deps.texture_cache.generation_for_64m_bucket(pa_page);
            let tex_already_clean = stale_same_map.is_some_and(|e| e.tex_gen == tex_bucket_gen);
            if !tex_already_clean && deps.texture_cache.has_overlap_range(pa_page, 0x1000) {
                if diag {
                    pb_clean_diag::record_miss_tex_ov();
                }
                let pa = pa_page | (va & 0xFFF);
                return (!deps.buffer_cache.is_range_modified(pa, byte_len as u64)
                    && !deps.texture_cache.has_overlap_range(pa, byte_len as u64))
                .then_some(PbCleanHit::Single {
                    pa: pa_page,
                    host: host_page_ptr,
                    whole_page: None,
                });
            }
            if let Some(stale) =
                stale_same_map.filter(|&e| self.entry_buf_matches_pb_clean(e, deps.buffer_cache))
            {
                let refreshed = PbCleanEntry {
                    tex_gen: tex_bucket_gen,
                    ..stale
                };
                self.insert_pb_clean_page(refreshed);
                return Some(PbCleanHit::Single {
                    pa: pa_page,
                    host: host_page_ptr,
                    whole_page: Some(refreshed),
                });
            }
            let buf_bucket_gen = deps.buffer_cache.struct_gen_for_4m_bucket(pa_page);
            if !deps
                .buffer_cache
                .has_physical_buffer_overlap(pa_page, 0x1000)
            {
                let fresh = PbCleanEntry {
                    va_page: first_page,
                    pa_page,
                    remap_gen,
                    buf_gen: buf_bucket_gen,
                    tex_gen: tex_bucket_gen,
                    host_page_ptr,
                    buf_slot: PB_STRICT_CLEAN_SLOT,
                };
                self.insert_pb_clean_page(fresh);
                return Some(PbCleanHit::Single {
                    pa: pa_page,
                    host: host_page_ptr,
                    whole_page: Some(fresh),
                });
            }
            let mod_bkt_gen = deps.buffer_cache.gpu_mod_gen_for_4m_bucket(pa_page);
            if deps.buffer_cache.is_range_modified(pa_page, 0x1000) {
                if diag {
                    pb_clean_diag::record_miss_buf_ov_mod();
                }
                let pa = pa_page | (va & 0xFFF);
                return (!deps.buffer_cache.is_range_modified(pa, byte_len as u64)).then_some(
                    PbCleanHit::Single {
                        pa: pa_page,
                        host: host_page_ptr,
                        whole_page: None,
                    },
                );
            }
            if diag {
                pb_clean_diag::record_miss_buf_ov_unmod();
            }
            let fresh = self.build_pb_unmod_entry(
                first_page,
                pa_page,
                remap_gen,
                buf_removal_gen,
                tex_bucket_gen,
                host_page_ptr,
                mod_bkt_gen,
                stale_same_map.is_some_and(|e| e.buf_slot == PB_PARTIAL_UNMOD_SLOT),
                deps.buffer_cache,
            );
            self.insert_pb_clean_page(fresh);
            return Some(PbCleanHit::Single {
                pa: pa_page,
                host: host_page_ptr,
                whole_page: Some(fresh),
            });
        }

        // Entry crosses one 4 KiB page boundary: fast-hit when both pages are
        // cached clean and disjoint from any staged inline UBO write.
        let hit0 = self.lookup_pb_clean_page_with_caches(
            first_page,
            remap_gen,
            deps.buffer_cache,
            buf_removal_gen,
            deps.texture_cache,
        );
        let hit1 = self.lookup_pb_clean_page_with_caches(
            last_page,
            remap_gen,
            deps.buffer_cache,
            buf_removal_gen,
            deps.texture_cache,
        );
        if let (Some(e0), Some(e1)) = (hit0, hit1) {
            if !self
                .cb_updater
                .pending_may_overlap_page(first_page, e0.pa_page)
                && !self
                    .cb_updater
                    .pending_may_overlap_page(last_page, e1.pa_page)
            {
                if diag {
                    sub0_diag::record_pb_clean(true);
                    let both_strict =
                        e0.buf_slot == PB_STRICT_CLEAN_SLOT && e1.buf_slot == PB_STRICT_CLEAN_SLOT;
                    pb_clean_diag::record_hit(both_strict);
                }
                return Some(PbCleanHit::TwoPage {
                    pa0: e0.pa_page,
                    host0: e0.host_page_ptr,
                    pa1: e1.pa_page,
                    host1: e1.host_page_ptr,
                    page1_whole: Some(e1),
                });
            }
        }
        let (pa0_pre, host0_pre, stale0_was_partial) = if let Some(e0) = hit0 {
            (e0.pa_page, e0.host_page_ptr, false)
        } else if let Some(stale0) = self
            .find_pb_clean_candidate(first_page)
            .map(|(e, _)| e)
            .filter(|e| e.remap_gen == remap_gen)
        {
            (
                stale0.pa_page,
                stale0.host_page_ptr,
                stale0.buf_slot == PB_PARTIAL_UNMOD_SLOT,
            )
        } else {
            let pa0 = deps.memory_manager.translate(first_page);
            if pa0 == crate::memory::PTE_UNMAPPED {
                if diag {
                    sub0_diag::record_pb_clean(false);
                }
                return None;
            }
            (
                pa0,
                Self::resolve_host_page_ptr(deps.memory_manager, pa0),
                false,
            )
        };
        let (pa1_pre, host1_pre, stale1_was_partial) = if let Some(e1) = hit1 {
            (e1.pa_page, e1.host_page_ptr, false)
        } else if let Some(stale1) = self
            .find_pb_clean_candidate(last_page)
            .map(|(e, _)| e)
            .filter(|e| e.remap_gen == remap_gen)
        {
            (
                stale1.pa_page,
                stale1.host_page_ptr,
                stale1.buf_slot == PB_PARTIAL_UNMOD_SLOT,
            )
        } else {
            let pa1 = deps.memory_manager.translate(last_page);
            if pa1 == crate::memory::PTE_UNMAPPED {
                if diag {
                    sub0_diag::record_pb_clean(false);
                }
                return None;
            }
            (
                pa1,
                Self::resolve_host_page_ptr(deps.memory_manager, pa1),
                false,
            )
        };
        let flushed = if self
            .cb_updater
            .pending_may_overlap_page(first_page, pa0_pre)
            || self.cb_updater.pending_may_overlap_page(last_page, pa1_pre)
        {
            let tex_cache = &*deps.texture_cache;
            let mut has_tex_overlap = |p: u64| tex_cache.has_overlap_range(p, 0x1000);
            self.cb_updater.flush_ubo_dirty_with_tex(
                deps.memory_manager,
                deps.buffer_cache,
                Some((global_tex_gen, &mut has_tex_overlap)),
            );
            buf_removal_gen = deps.buffer_cache.removal_generation();
            true
        } else {
            false
        };

        let first_off = va & 0xFFF;
        let first_len = 0x1000 - first_off;
        let second_len = (byte_len as u64) - first_len;
        let hit0_post = if flushed {
            self.lookup_pb_clean_page_with_caches(
                first_page,
                remap_gen,
                deps.buffer_cache,
                buf_removal_gen,
                deps.texture_cache,
            )
        } else {
            hit0
        };
        let (pa0, host0) = if let Some(e0) = hit0_post {
            (e0.pa_page, e0.host_page_ptr)
        } else {
            let (pa0, host0) = (pa0_pre, host0_pre);
            let tex_bucket_0 = deps.texture_cache.generation_for_64m_bucket(pa0);
            let page0_clean = if deps.texture_cache.has_overlap_range(pa0, 0x1000) {
                !deps
                    .buffer_cache
                    .is_range_modified(pa0 | first_off, first_len)
                    && !deps
                        .texture_cache
                        .has_overlap_range(pa0 | first_off, first_len)
            } else if deps.buffer_cache.has_physical_buffer_overlap(pa0, 0x1000) {
                let mod_bkt_gen0 = deps.buffer_cache.gpu_mod_gen_for_4m_bucket(pa0);
                if deps.buffer_cache.is_range_modified(pa0, 0x1000) {
                    !deps
                        .buffer_cache
                        .is_range_modified(pa0 | first_off, first_len)
                } else {
                    let fresh0 = self.build_pb_unmod_entry(
                        first_page,
                        pa0,
                        remap_gen,
                        buf_removal_gen,
                        tex_bucket_0,
                        host0,
                        mod_bkt_gen0,
                        stale0_was_partial,
                        deps.buffer_cache,
                    );
                    self.insert_pb_clean_page(fresh0);
                    true
                }
            } else {
                self.insert_pb_clean_page(PbCleanEntry {
                    va_page: first_page,
                    pa_page: pa0,
                    remap_gen,
                    buf_gen: deps.buffer_cache.struct_gen_for_4m_bucket(pa0),
                    tex_gen: tex_bucket_0,
                    host_page_ptr: host0,
                    buf_slot: PB_STRICT_CLEAN_SLOT,
                });
                true
            };
            if !page0_clean {
                if diag {
                    sub0_diag::record_pb_clean(false);
                }
                return None;
            }
            (pa0, host0)
        };
        let hit1_post = if flushed {
            self.lookup_pb_clean_page_with_caches(
                last_page,
                remap_gen,
                deps.buffer_cache,
                buf_removal_gen,
                deps.texture_cache,
            )
        } else {
            hit1
        };
        if let Some(e1) = hit1_post {
            if diag {
                sub0_diag::record_pb_clean(hit0_post.is_some());
            }
            return Some(PbCleanHit::TwoPage {
                pa0,
                host0,
                pa1: e1.pa_page,
                host1: e1.host_page_ptr,
                page1_whole: Some(e1),
            });
        }
        if diag {
            sub0_diag::record_pb_clean(false);
        }
        let (pa1, host1) = (pa1_pre, host1_pre);
        let tex_bucket_1 = deps.texture_cache.generation_for_64m_bucket(pa1);
        if deps.texture_cache.has_overlap_range(pa1, 0x1000) {
            return (!deps.buffer_cache.is_range_modified(pa1, second_len)
                && !deps.texture_cache.has_overlap_range(pa1, second_len))
            .then_some(PbCleanHit::TwoPage {
                pa0,
                host0,
                pa1,
                host1,
                page1_whole: None,
            });
        }
        if !deps.buffer_cache.has_physical_buffer_overlap(pa1, 0x1000) {
            let fresh1 = PbCleanEntry {
                va_page: last_page,
                pa_page: pa1,
                remap_gen,
                buf_gen: deps.buffer_cache.struct_gen_for_4m_bucket(pa1),
                tex_gen: tex_bucket_1,
                host_page_ptr: host1,
                buf_slot: PB_STRICT_CLEAN_SLOT,
            };
            self.insert_pb_clean_page(fresh1);
            return Some(PbCleanHit::TwoPage {
                pa0,
                host0,
                pa1,
                host1,
                page1_whole: Some(fresh1),
            });
        }
        let mod_bkt_gen1 = deps.buffer_cache.gpu_mod_gen_for_4m_bucket(pa1);
        if deps.buffer_cache.is_range_modified(pa1, 0x1000) {
            return (!deps.buffer_cache.is_range_modified(pa1, second_len)).then_some(
                PbCleanHit::TwoPage {
                    pa0,
                    host0,
                    pa1,
                    host1,
                    page1_whole: None,
                },
            );
        }
        let fresh1 = self.build_pb_unmod_entry(
            last_page,
            pa1,
            remap_gen,
            buf_removal_gen,
            tex_bucket_1,
            host1,
            mod_bkt_gen1,
            stale1_was_partial,
            deps.buffer_cache,
        );
        self.insert_pb_clean_page(fresh1);
        Some(PbCleanHit::TwoPage {
            pa0,
            host0,
            pa1,
            host1,
            page1_whole: Some(fresh1),
        })
    }

    /// Probes the 64-entry direct-mapped `indirect_page_cache` FIRST (before
    /// `is_pb_page_buffer_unmodified`) for an in-page indirect-draw parameter
    /// range `[gpu_va, gpu_va + size)`.
    ///
    /// Shaders that write through addresses leave no trace in what the cache is validated
    /// with. Hence, pages with buffers also ask those before they count as clean.
    #[inline]
    pub(crate) fn probe_indirect_page(
        &mut self,
        gpu_va: u64,
        size: u64,
        memory_manager: &MemoryManager,
        buffer_cache: &BufferCache,
    ) -> IndirectPageProbe {
        let off = gpu_va & 0xFFF;
        if off + size > 0x1000 {
            return IndirectPageProbe::Miss;
        }
        let va_page = gpu_va & !0xFFF;
        let remap_gen = memory_manager.remap_generation();
        let idx = ((va_page >> 12) & 63) as usize;
        let entry = self.indirect_page_cache[idx];
        if entry.va_page == va_page && entry.remap_gen == remap_gen {
            let pa = entry.pa_page | off;
            match entry.buf_slot {
                PB_INDIRECT_MODIFIED => return IndirectPageProbe::KnownModified { pa },
                PB_STRICT_CLEAN_SLOT => {
                    if entry.buf_gen == buffer_cache.struct_gen_for_4m_bucket(entry.pa_page) {
                        return IndirectPageProbe::Clean;
                    }
                    self.indirect_page_cache[idx].buf_slot = PB_INDIRECT_UNKNOWN;
                    return IndirectPageProbe::Unknown { pa };
                }
                PB_PARTIAL_UNMOD_SLOT => {
                    if entry.buf_gen == buffer_cache.gpu_mod_gen_for_4m_bucket(entry.pa_page) {
                        if buffer_cache.may_range_be_modified(pa, size) {
                            return IndirectPageProbe::Unknown { pa };
                        }
                        return IndirectPageProbe::Clean;
                    }
                    self.indirect_page_cache[idx].buf_slot = PB_INDIRECT_UNKNOWN;
                    return IndirectPageProbe::Unknown { pa };
                }
                PB_INDIRECT_UNKNOWN => {
                    if self.is_pb_page_buffer_unmodified(va_page, memory_manager, buffer_cache) {
                        return IndirectPageProbe::Clean;
                    }
                    return IndirectPageProbe::Unknown { pa };
                }
                slot_u8 => {
                    let slot = usize::from(slot_u8);
                    if self.pb_unmod_bufs_live != 0 {
                        self.prune_disposed_pb_unmod_bufs(buffer_cache.removal_generation());
                    }
                    let valid = slot < PB_UNMOD_BUF_SLOTS
                        && self.pb_unmod_bufs[slot]
                            .as_ref()
                            .is_some_and(|(bs, be, buf)| {
                                entry.pa_page >= *bs
                                    && entry.pa_page.saturating_add(0x1000) <= *be
                                    && !buf.is_disposed()
                                    && buf.fully_contains(entry.pa_page, 0x1000)
                                    && !buf.is_modified(entry.pa_page, 0x1000)
                                    && !buf.may_hold_bda_writes_for(pa, size)
                            });
                    if valid {
                        return IndirectPageProbe::Clean;
                    }
                    self.indirect_page_cache[idx].buf_slot = PB_INDIRECT_UNKNOWN;
                    return IndirectPageProbe::Unknown { pa };
                }
            }
        }
        if self.is_pb_page_buffer_unmodified(va_page, memory_manager, buffer_cache) {
            return IndirectPageProbe::Clean;
        }
        IndirectPageProbe::Miss
    }

    /// Populates `indirect_page_cache` after `resolve_modified_indirect_buffer`
    /// (or `may_range_be_modified`) returned `None` / `false` for an in-page range:
    /// verifies whole-page buffer cleanliness once (`PB_STRICT_CLEAN_SLOT`,
    /// sole enclosing unmodified `pb_unmod_bufs` slot, or
    /// `PB_PARTIAL_UNMOD_SLOT` for partial-page/multi-buffer/>64 unmodified
    /// pages; else `PB_INDIRECT_MODIFIED` so mixed pages skip `pb_clean_*`
    /// probes on subsequent draws).
    #[inline]
    pub(crate) fn note_indirect_page_clean(
        &mut self,
        gpu_va: u64,
        pa: u64,
        memory_manager: &MemoryManager,
        buffer_cache: &BufferCache,
    ) {
        let va_page = gpu_va & !0xFFF;
        let pa_page = pa & !0xFFF;
        let remap_gen = memory_manager.remap_generation();
        let idx = ((va_page >> 12) & 63) as usize;
        if !buffer_cache.has_physical_buffer_overlap(pa_page, 0x1000) {
            self.indirect_page_cache[idx] = IndirectPageEntry {
                va_page,
                pa_page,
                remap_gen,
                buf_gen: buffer_cache.struct_gen_for_4m_bucket(pa_page),
                buf_slot: PB_STRICT_CLEAN_SLOT,
            };
            return;
        }
        let mod_bkt_gen = buffer_cache.gpu_mod_gen_for_4m_bucket(pa_page);
        if let Some(buf) = buffer_cache
            .find_buffer_arc(pa_page, 0x1000)
            .filter(|b| b.fully_contains(pa_page, 0x1000) && !b.is_modified(pa_page, 0x1000))
        {
            let buf_removal_gen = buffer_cache.removal_generation();
            let (buf_slot, buf_gen) =
                if let Some(slot) = self.try_register_pb_unmod_buf(buf_removal_gen, buf) {
                    (slot, buf_removal_gen)
                } else {
                    (PB_PARTIAL_UNMOD_SLOT, mod_bkt_gen)
                };
            self.indirect_page_cache[idx] = IndirectPageEntry {
                va_page,
                pa_page,
                remap_gen,
                buf_gen,
                buf_slot,
            };
            return;
        }
        if !buffer_cache.is_range_modified(pa_page, 0x1000) {
            self.indirect_page_cache[idx] = IndirectPageEntry {
                va_page,
                pa_page,
                remap_gen,
                buf_gen: mod_bkt_gen,
                buf_slot: PB_PARTIAL_UNMOD_SLOT,
            };
            return;
        }
        self.indirect_page_cache[idx] = IndirectPageEntry {
            va_page,
            pa_page,
            remap_gen,
            buf_gen: u64::MAX,
            buf_slot: PB_INDIRECT_MODIFIED,
        };
    }

    /// Populates `indirect_page_cache` with `PB_INDIRECT_MODIFIED` after
    /// `resolve_modified_indirect_buffer` (or `may_range_be_modified`) found a
    /// GPU-modified indirect buffer on `gpu_va`'s 4 KiB page.
    #[inline]
    pub(crate) fn note_indirect_page_modified(
        &mut self,
        gpu_va: u64,
        pa: u64,
        memory_manager: &MemoryManager,
    ) {
        let va_page = gpu_va & !0xFFF;
        let pa_page = pa & !0xFFF;
        let remap_gen = memory_manager.remap_generation();
        let idx = ((va_page >> 12) & 63) as usize;
        self.indirect_page_cache[idx] = IndirectPageEntry {
            va_page,
            pa_page,
            remap_gen,
            buf_gen: u64::MAX,
            buf_slot: PB_INDIRECT_MODIFIED,
        };
    }

    /// Translates `gpu_va` using a 64-entry direct-mapped 4 KiB page cache
    /// keyed by `(va_page >> 12) & 63` and validated against
    /// `memory_manager.remap_generation()`.
    #[inline]
    pub(crate) fn translate_indirect_cached(
        &mut self,
        memory_manager: &MemoryManager,
        gpu_va: u64,
    ) -> u64 {
        let page = gpu_va & !0xFFF;
        let remap_gen = memory_manager.remap_generation();
        let slot = &mut self.indirect_page_cache[((page >> 12) & 63) as usize];
        if slot.va_page == page && slot.remap_gen == remap_gen {
            return slot.pa_page | (gpu_va & 0xFFF);
        }
        let pa = memory_manager.translate(gpu_va);
        if pa != crate::memory::PTE_UNMAPPED {
            *slot = IndirectPageEntry {
                va_page: page,
                pa_page: pa & !0xFFF,
                remap_gen,
                buf_gen: u64::MAX,
                buf_slot: PB_INDIRECT_UNKNOWN,
            };
        }
        pa
    }

    /// Records the guest memory writes of this engine in `guest_writes` from now
    /// on.
    pub fn share_guest_writes(&mut self, guest_writes: &Arc<GuestWriteJournal>) {
        self.i2m.share_guest_writes(Arc::clone(guest_writes));
        self.cb_updater.share_guest_writes(Arc::clone(guest_writes));
        self.guest_writes = Arc::clone(guest_writes);
    }

    /// Direct access to the 3D register file and dirty tracker for native MME
    /// JIT writes.
    ///
    /// In [`SetMmeShadowRamControlMode::MethodReplay`] this returns a window
    /// with `count = 0` rather than `None` at the macro-target boundary: every
    /// write takes the slow path during Replay while keeping `direct_writes`
    /// and window renewal enabled if the macro changes `SetMmeShadowRamControl`
    /// mid-execution.
    #[inline]
    #[must_use]
    pub(crate) fn register_window(&mut self) -> RegisterWindow {
        let (registers, shadow, mode) = self.state.window_pointers();
        let (plain, shadow) = match mode {
            SetMmeShadowRamControlMode::MethodPassthrough => {
                (WINDOW_PLAIN_PASSTHROUGH.as_ptr(), core::ptr::null_mut())
            }
            SetMmeShadowRamControlMode::MethodTrack
            | SetMmeShadowRamControlMode::MethodTrackWithFilter => {
                (WINDOW_PLAIN_TRACK.as_ptr(), shadow)
            }
            SetMmeShadowRamControlMode::MethodReplay => {
                // SAFETY: `count` is zero, so generated code branches to the
                // slow path before touching any pointer in the window.
                return unsafe {
                    RegisterWindow::new(
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        core::ptr::null(),
                        core::ptr::null(),
                        core::ptr::null_mut(),
                        0,
                    )
                };
            }
        };
        if self.state_updater.has_va_dirty() {
            self.state_updater.mark_va_dirty_mask(u32::MAX);
        }
        let (dirty_groups, dirty_mask) = self.state_updater.window_pointers();
        // SAFETY: `ENGINE_METHOD_END == BLOCK_SIZE <= REGISTER_COUNT`, so
        // `registers`, `shadow` (when non-null), `plain`, and `dirty_groups`
        // are valid for `ENGINE_METHOD_END` elements, and `dirty_mask` points
        // to the tracker's `u64` mask. All borrows come from disjoint fields
        // of `self` and stay valid until `self` is accessed again.
        unsafe {
            RegisterWindow::new(
                registers,
                shadow,
                plain,
                dirty_groups,
                dirty_mask,
                ENGINE_METHOD_END as u32,
            )
            .with_read_callback_offset(RENDER_ENABLE_CONDITION as i32)
        }
    }

    /// Reads data from the class registers. Mirrors C# `ThreedClass.Read`,
    /// including the `RenderEnableCondition` read callback that always
    /// returns 0 (C# `new RwCallback(null, Zero)`).
    #[must_use]
    pub fn read(&self, offset: i32) -> i32 {
        if usize::try_from(offset) == Ok(RENDER_ENABLE_CONDITION) {
            return 0;
        }
        self.state.read(offset)
    }

    /// Writes a non-triggering channel-initialization register directly into
    /// the 3D state block and marks its state-updater group dirty.
    ///
    /// Used by [`crate::engine::channel_initialization::initialize_state`] to
    /// populate Maxwell hardware reset defaults before any guest commands run.
    pub fn write_initial_register(&mut self, offset: i32, data: i32) {
        if self.state.write_with_redundancy_check(offset, data) {
            self.state_updater.set_dirty(offset);
        }
    }

    /// Returns `true` when writing `offset` (byte offset into `ThreedClassState`)
    /// requires locking external dependencies (draws, clears, UBO updates/binds,
    /// Ampere root-table updates, semaphores, syncpoints, inline data).
    #[inline]
    #[must_use]
    pub const fn offset_needs_deps(offset: usize) -> bool {
        classify_register(offset) & CLASS_ANY_EXTERNAL != 0
    }

    /// Returns `true` when writing `offset` (byte offset into `ThreedClassState`)
    /// requires full [`StateUpdaterDeps`] (draws, clears, semaphores, syncpoints,
    /// single-word inline data), as opposed to plain/side-effect/UBO/root-table
    /// writes handled by [`try_write_fast_with_deps`](Self::try_write_fast_with_deps).
    #[inline]
    #[must_use]
    pub const fn offset_needs_full_deps(offset: i32) -> bool {
        if offset < 0 {
            return false;
        }
        register_class(offset as usize) & CLASS_FULL_DEPS != 0
    }

    /// Returns `true` when packet header `word` targets subchannel 0 at a starting
    /// register handled by
    /// [`write_packets_with_deps`](Self::write_packets_with_deps), given full
    /// [`StateUpdaterDeps`].
    #[inline]
    #[must_use]
    pub const fn can_start_packet_burst(word: i32) -> bool {
        let header = CompressedMethod {
            method: word as u32,
        };
        let method = header.method_address() as usize;
        header.method_subchannel() == 0
            && burst_method_end(method).is_some()
            && REGISTER_CLASS[method] & CLASS_NEEDS_DEPS == 0
    }

    /// Returns `true` when packet header `word` targets subchannel 0 at a
    /// side-effect-free or inline-handled GPFIFO class method (`< 0x60`,
    /// outside `0x56..=0x5a`) whose full touched span
    /// [`write_packets_with_deps_va`](Self::write_packets_with_deps_va) can
    /// execute inline when `fifo_class` is supplied.
    #[inline]
    #[must_use]
    pub fn can_start_inline_fifo_burst(word: i32, fifo_class: &GPFifoClass) -> bool {
        let header = CompressedMethod {
            method: word as u32,
        };
        header.method_subchannel() == 0
            && GPFifoClass::can_inline_fifo_packet(header, fifo_class.is_ampere())
    }

    /// Returns `true` when `words` is a 2-word split `OneInc` fast subchannel-0
    /// HLE macro launch (`[OneInc(slot, count > 1), arg0]`) whose trailing
    /// arguments reside in the next entry of a [`FifoEntryFeed`].
    #[inline]
    #[must_use]
    pub fn can_start_split_macro_burst(words: &[i32], fifo_class: &GPFifoClass) -> bool {
        let Some(&first) = words.first() else {
            return false;
        };
        let header = CompressedMethod {
            method: first as u32,
        };
        let method = header.method_address() as usize;
        if header.method_subchannel() != 0 || method < ENGINE_METHOD_END || (method & 1) != 0 {
            return false;
        }
        let Some(hle_fn) = fifo_class.try_peek_fast_sub0_hle((method >> 1) & MACRO_INDEX_MASK)
        else {
            return false;
        };
        let count = header.method_count() as usize;
        if words.len() == 1 {
            let valid_count = match header.sec_op() {
                SecOp::OneInc => count >= 1,
                SecOp::NonIncMethod => count == 1,
                SecOp::IncMethod => count == 1 || count == 2,
                _ => false,
            };
            return valid_count
                && !matches!(
                    hle_fn.skip_flush(),
                    MacroStartResult::SkipFlush(n) if n != 1
                );
        }
        if header.sec_op() != SecOp::OneInc || count < words.len() {
            return false;
        }
        if words.len() == 2 {
            !matches!(
                hle_fn.skip_flush(),
                MacroStartResult::SkipFlush(n) if n != 1
            )
        } else {
            count - 1 <= 32 && matches!(hle_fn.skip_flush(), MacroStartResult::None)
        }
    }

    /// Returns `true` when `words` starts with a complete subchannel-0 packet
    /// invoking a cached fast HLE macro or prepared non-HLE macro that
    /// [`write_packets_with_deps_va`](Self::write_packets_with_deps_va) can
    /// execute inline.
    #[inline]
    #[must_use]
    pub fn can_start_inline_macro_burst(words: &[i32], fifo_class: &GPFifoClass) -> bool {
        let Some(&first) = words.first() else {
            return false;
        };
        let header = CompressedMethod {
            method: first as u32,
        };
        let method = header.method_address() as usize;
        if header.method_subchannel() != 0 || method < ENGINE_METHOD_END || (method & 1) != 0 {
            return false;
        }
        let macro_index = (method >> 1) & MACRO_INDEX_MASK;
        (fifo_class.try_peek_fast_sub0_hle(macro_index).is_some()
            || fifo_class.is_inline_non_hle_sub0(macro_index))
            && decode_inline_macro_packet_va(header, u64::MAX, words, 0).is_some()
    }

    /// Dispatches a `UNIFORM_BUFFER_BIND_*` side effect after its register
    /// value has been stored.
    #[inline]
    fn dispatch_ubo_bind(
        &mut self,
        off: usize,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let stage = (off - UNIFORM_BUFFER_BIND_VERTEX) >> 5;
        let ub = self.uniform_buffer_state();
        self.cb_updater.bind_stage(
            stage,
            argument,
            ub,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Selects a uniform buffer (`size`, `addr_high`, `addr_low`) and binds it
    /// to graphics shader `stage` (`0..5`) in one fused step (honoring MME
    /// shadow RAM), avoiding re-reading `UniformBufferState` or running the
    /// full `ThreeDClass::write` dispatch table on hot `BindUniformBuffer` /
    /// `BindShaderProgram` HLE macros.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn select_and_bind_uniform_buffer(
        &mut self,
        stage: usize,
        bind_argument: i32,
        size: i32,
        addr_high: u32,
        addr_low: u32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.update_uniform_buffer_state(size, addr_high, addr_low);
        let bind_off = (UNIFORM_BUFFER_BIND_VERTEX + (stage & 7) * 0x20) as i32;
        if self
            .state
            .write_with_redundancy_check(bind_off, bind_argument)
            && stage >= 5
        {
            self.state_updater.set_dirty(bind_off);
        }
        if stage < 5 {
            let (ub, arg) =
                if self.state.shadow_ram_control() == SetMmeShadowRamControlMode::MethodReplay {
                    (self.uniform_buffer_state(), self.state.read(bind_off))
                } else {
                    (
                        UniformBufferState {
                            size,
                            address: GpuVa {
                                high: addr_high,
                                low: addr_low,
                            },
                            offset: 0,
                        },
                        bind_argument,
                    )
                };
            self.cb_updater.bind_stage(
                stage,
                arg,
                ub,
                memory_manager,
                buffer_manager,
                buffer_cache,
            );
        }
    }

    /// Specialized fast path for [`Self::select_and_bind_uniform_buffer_with_mode`]
    /// when `bind_argument & 1 != 0` (`enable == true`) and `index` is already
    /// extracted (used by `AmpereBindUniformBuffer` / `BindUniformBuffer`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_and_bind_uniform_buffer_enabled_with_mode(
        &mut self,
        stage: usize,
        index: usize,
        bind_argument: i32,
        size: i32,
        addr_high: u32,
        addr_low: u32,
        mode: SetMmeShadowRamControlMode,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        if mode == SetMmeShadowRamControlMode::MethodReplay || stage >= 5 {
            self.select_and_bind_uniform_buffer(
                stage,
                bind_argument,
                size,
                addr_high,
                addr_low,
                memory_manager,
                buffer_manager,
                buffer_cache,
            );
            return;
        }
        let bind_method = UNIFORM_BUFFER_BIND_VERTEX_METHOD + stage * 8;
        let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
        // SAFETY: `UNIFORM_BUFFER_STATE_METHOD + 2 < ENGINE_METHOD_END <= REGISTER_COUNT`
        // and `bind_method < ENGINE_METHOD_END <= REGISTER_COUNT`, both above
        // `SHADOW_TRACKED_START_METHOD`.
        unsafe {
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_high as i32;
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_low as i32;
            *regs_ptr.add(bind_method) = bind_argument;
            if mode != SetMmeShadowRamControlMode::MethodPassthrough {
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_high as i32;
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_low as i32;
                *shadow_ptr.add(bind_method) = bind_argument;
            }
        }
        let address = (u64::from(addr_high) << 32) | u64::from(addr_low);
        self.cb_updater.bind_stage_enabled_direct(
            stage,
            index,
            address,
            u64::from(size as u32),
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Mode-hoisted fast path for [`Self::select_and_bind_uniform_buffer`] used
    /// inside subchannel-0 bursts where `mode` is already known.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_and_bind_uniform_buffer_with_mode(
        &mut self,
        stage: usize,
        bind_argument: i32,
        size: i32,
        addr_high: u32,
        addr_low: u32,
        mode: SetMmeShadowRamControlMode,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        if mode == SetMmeShadowRamControlMode::MethodReplay || stage >= 5 {
            self.select_and_bind_uniform_buffer(
                stage,
                bind_argument,
                size,
                addr_high,
                addr_low,
                memory_manager,
                buffer_manager,
                buffer_cache,
            );
            return;
        }
        let bind_method = UNIFORM_BUFFER_BIND_VERTEX_METHOD + stage * 8;
        let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
        // SAFETY: `UNIFORM_BUFFER_STATE_METHOD + 2 < ENGINE_METHOD_END <= REGISTER_COUNT`
        // and `bind_method < ENGINE_METHOD_END <= REGISTER_COUNT`, both above
        // `SHADOW_TRACKED_START_METHOD`.
        unsafe {
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_high as i32;
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_low as i32;
            *regs_ptr.add(bind_method) = bind_argument;
            if mode != SetMmeShadowRamControlMode::MethodPassthrough {
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_high as i32;
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_low as i32;
                *shadow_ptr.add(bind_method) = bind_argument;
            }
        }
        if (bind_argument & 1) != 0 {
            let index = ((bind_argument >> 4) & 0x1f) as usize;
            let address = (u64::from(addr_high) << 32) | u64::from(addr_low);
            self.cb_updater.bind_stage_enabled_direct(
                stage,
                index,
                address,
                u64::from(size as u32),
                memory_manager,
                buffer_manager,
                buffer_cache,
            );
        } else {
            let ub = UniformBufferState {
                size,
                address: GpuVa {
                    high: addr_high,
                    low: addr_low,
                },
                offset: 0,
            };
            self.cb_updater.bind_stage(
                stage,
                bind_argument,
                ub,
                memory_manager,
                buffer_manager,
                buffer_cache,
            );
        }
    }

    /// Stores a single shadow-tracked register (`method` in
    /// `SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END`) directly through the
    /// register-window pointers when `mode != MethodReplay`.
    #[inline]
    fn write_tracked_reg_no_replay(
        &mut self,
        method: usize,
        value: i32,
        mode: SetMmeShadowRamControlMode,
    ) {
        debug_assert!(
            (SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END).contains(&method)
                && mode != SetMmeShadowRamControlMode::MethodReplay
        );
        let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
        // SAFETY: `method < ENGINE_METHOD_END <= REGISTER_COUNT`.
        unsafe {
            *regs_ptr.add(method) = value;
            if mode != SetMmeShadowRamControlMode::MethodPassthrough {
                *shadow_ptr.add(method) = value;
            }
        }
    }

    /// Mode-hoisted fast path for [`Self::constant_buffer_update_bulk`] used
    /// inside subchannel-0 bursts where `mode` is already known.
    #[inline]
    fn constant_buffer_update_bulk_with_mode(
        &mut self,
        data: &[i32],
        mode: SetMmeShadowRamControlMode,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) {
        if mode == SetMmeShadowRamControlMode::MethodReplay {
            self.constant_buffer_update_bulk(data, memory_manager, buffer_cache);
            return;
        }
        let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
        // SAFETY: `UNIFORM_BUFFER_STATE_METHOD + 3 < ENGINE_METHOD_END <= REGISTER_COUNT`,
        // above `SHADOW_TRACKED_START_METHOD`.
        let (gpu_va, offset) = unsafe {
            let high = *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) as u32;
            let low = *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) as u32;
            let offset = *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3);
            (
                ((u64::from(high) << 32) | u64::from(low)) + u64::from(offset as u32),
                offset,
            )
        };
        let written = self
            .cb_updater
            .update_bulk_at(gpu_va, data, memory_manager, buffer_cache);
        let new_offset = offset.wrapping_add(written);
        // SAFETY: same as above.
        unsafe {
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3) = new_offset;
            if mode != SetMmeShadowRamControlMode::MethodPassthrough {
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3) = new_offset;
            }
        }
    }

    /// Direct fast path for a non-replay `CLASS_UBO_UPDATE` packet starting at
    /// `method >= UNIFORM_BUFFER_STATE_METHOD` (`OneInc(0x8e3, 1+N)`,
    /// `Inc(0x8e0, 4+N)`, `Immd(0x8e4..)`, or `NonInc/Inc(0x8e4.., N)`): writes
    /// header fields directly without touching `state_updater`, tries the
    /// 16-way L0 linear-DRAM hot path first via live `fast_cache_gens()`, and
    /// updates `offset` (plus `UNIFORM_BUFFER_UPDATE_DATA` live/shadow slots
    /// for `Immd` and straddling packets) once.
    #[inline]
    fn constant_buffer_update_packet_no_replay<D: PacketDeps<R>>(
        &mut self,
        sec_op: SecOp,
        method: usize,
        data: &[i32],
        mode: SetMmeShadowRamControlMode,
        fast_deps: &mut D,
    ) {
        debug_assert!(
            mode != SetMmeShadowRamControlMode::MethodReplay
                && (UNIFORM_BUFFER_STATE_METHOD..UNIFORM_BUFFER_UPDATE_DATA_END_METHOD)
                    .contains(&method)
        );
        let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
        let track_shadow = mode != SetMmeShadowRamControlMode::MethodPassthrough;
        // SAFETY: `UNIFORM_BUFFER_STATE_METHOD..UNIFORM_BUFFER_UPDATE_DATA_END_METHOD`
        // lies inside `SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END <= REGISTER_COUNT`
        // and carries no `StateUpdater` dirty group.
        unsafe {
            let (offset, tail) = if method >= UNIFORM_BUFFER_UPDATE_DATA_METHOD {
                if sec_op == SecOp::ImmdDataMethod {
                    if let Some(&val) = data.first() {
                        *regs_ptr.add(method) = val;
                        if track_shadow {
                            *shadow_ptr.add(method) = val;
                        }
                    }
                }
                (*regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3), data)
            } else if method == UNIFORM_BUFFER_STATE_METHOD + 3 {
                // `OneInc(0x8e3, 1+N)` or `Inc(0x8e3, 1+N)`: `data[0]` is the
                // new offset; skip writing it twice by only storing `offset + written`.
                let Some((&off, rest)) = data.split_first() else {
                    return;
                };
                if !rest.is_empty() {
                    if sec_op == SecOp::OneInc {
                        let last = *rest.get_unchecked(rest.len() - 1);
                        *regs_ptr.add(UNIFORM_BUFFER_UPDATE_DATA_METHOD) = last;
                        if track_shadow {
                            *shadow_ptr.add(UNIFORM_BUFFER_UPDATE_DATA_METHOD) = last;
                        }
                    } else if sec_op == SecOp::IncMethod {
                        debug_assert!(
                            UNIFORM_BUFFER_UPDATE_DATA_METHOD + rest.len()
                                <= UNIFORM_BUFFER_UPDATE_DATA_END_METHOD
                        );
                        for (i, &w) in rest.iter().enumerate() {
                            let m = UNIFORM_BUFFER_UPDATE_DATA_METHOD + i;
                            *regs_ptr.add(m) = w;
                            if track_shadow {
                                *shadow_ptr.add(m) = w;
                            }
                        }
                    }
                }
                (off, rest)
            } else {
                let hdr_len = (UNIFORM_BUFFER_UPDATE_DATA_METHOD - method).min(data.len());
                for (i, &val) in data[..hdr_len].iter().enumerate() {
                    let m = method + i;
                    *regs_ptr.add(m) = val;
                    if track_shadow {
                        *shadow_ptr.add(m) = val;
                    }
                }
                let rest = &data[hdr_len..];
                if !rest.is_empty() && sec_op == SecOp::IncMethod {
                    debug_assert!(
                        UNIFORM_BUFFER_UPDATE_DATA_METHOD + rest.len()
                            <= UNIFORM_BUFFER_UPDATE_DATA_END_METHOD
                    );
                    for (i, &w) in rest.iter().enumerate() {
                        let m = UNIFORM_BUFFER_UPDATE_DATA_METHOD + i;
                        *regs_ptr.add(m) = w;
                        if track_shadow {
                            *shadow_ptr.add(m) = w;
                        }
                    }
                }
                (*regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3), rest)
            };
            if tail.is_empty() {
                if method == UNIFORM_BUFFER_STATE_METHOD + 3 {
                    *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3) = offset;
                    if track_shadow {
                        *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3) = offset;
                    }
                }
                return;
            }
            let high = *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) as u32;
            let low = *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) as u32;
            let gpu_va = ((u64::from(high) << 32) | u64::from(low)) + u64::from(offset as u32);
            let tail_len = tail.len();
            let byte_size = (tail_len as u64) * 4;
            let hit = if tail_len > 0
                && tail_len <= 1024
                && !self.cb_updater.has_staged_data()
                && (gpu_va & 3) == 0
            {
                if let Some((remap_gen, mut buf_removal_gen, tex_gen)) = fast_deps
                    .fast_cache_gens()
                    .map(|(mm, bc, tg)| (mm.remap_generation(), bc.removal_generation(), tg))
                {
                    if let Some(mut active) = self.cb_updater.resolve_active_hot_page_with_bucket(
                        gpu_va,
                        byte_size,
                        remap_gen,
                        tex_gen,
                        |pa| fast_deps.fast_pb_bucket_gens(pa).map(|(_, _, tg)| tg),
                    ) {
                        let diag_ubo =
                            crate::engine::threed::constant_buffer_updater::ubo_diag::enabled();
                        let span_off = active.off_for(gpu_va);
                        if let Some((first, last_excl)) = self
                            .cb_updater
                            .write_bulk_active(&active, span_off, tail, diag_ubo)
                        {
                            let (_, _, bc, _) = fast_deps.get();
                            let dirty_va = gpu_va + (first as u64) * 4;
                            let dirty_size = ((last_excl - first) as u64) * 4;
                            self.cb_updater.record_active_dirty_range(
                                dirty_va,
                                dirty_size,
                                &mut buf_removal_gen,
                                bc,
                                &mut active,
                            );
                        }
                        Some((tail_len as i32) * 4)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let written = if let Some(w) = hit {
                w
            } else if let Some(deps) = fast_deps.full() {
                let tex_cache = &*deps.texture_cache;
                let tex_gen = tex_cache.generation();
                self.cb_updater.update_bulk_direct_with_bucket(
                    gpu_va,
                    tail,
                    deps.memory_manager,
                    deps.buffer_cache,
                    tex_gen,
                    |pa| tex_cache.generation_for_64m_bucket(pa),
                    |pa, sz| tex_cache.has_overlap_range(pa, sz),
                )
            } else {
                let (mm, _, bc, _) = fast_deps.get();
                self.cb_updater
                    .update_bulk_direct(gpu_va, tail, mm, bc, None)
            };
            let new_offset = offset.wrapping_add(written);
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3) = new_offset;
            if track_shadow {
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3) = new_offset;
            }
        }
    }

    /// Tight register-resident run consumer for consecutive non-replay inline
    /// UBO update packets (`Inc(0x8e0, 3..=20)`, `OneInc/Inc(0x8e3, 1+N)`,
    /// `NonInc/Inc/OneInc/Immd(0x8e4..0x8f4)`), single-word `CLASS_UBO_BIND`,
    /// and interleaved `AmpereUpdateUniformBufferState`,
    /// `AmpereUpdateUniformBufferStateCbu`, and `AmpereBindUniformBuffer` HLE
    /// macros.
    ///
    /// Hoists `fast_cache_gens()`, `remap_gen`, `buf_removal_gen`, `ub_base`,
    /// `ub_offset`, and the 4-slot [`ActiveHotUboMru`] into locals across
    /// the entire run, writing `ub_offset` back once on exit and mirroring final
    /// `UNIFORM_BUFFER_UPDATE_DATA` (`0x8e4..0x8f3`) register words into live
    /// and shadow RAM for exact MME `STATE` / `MethodReplay` parity. Stops
    /// immediately on any L0 miss or other packet so the outer burst loop
    /// handles it seamlessly.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn consume_ubo_update_run<D: PacketDeps<R>>(
        &mut self,
        fast_deps: &mut D,
        mut fifo_class: Option<&mut GPFifoClass>,
        can_inline_ubo_macros: bool,
        mode: SetMmeShadowRamControlMode,
        words: &[i32],
        mut index: usize,
        active_mru: &mut ActiveHotUboMru,
        active_gens: &mut (u64, u64, u64, u64),
    ) -> UboRunStats {
        debug_assert_ne!(mode, SetMmeShadowRamControlMode::MethodReplay);
        if self.cb_updater.has_staged_data() {
            return UboRunStats {
                next_index: index,
                ubo_pkts: 0,
                hle_upd: 0,
                hle_cbu: 0,
                hle_bind: 0,
                ubo_bind_pkts: 0,
            };
        }
        let (remap_gen, mut buf_removal_gen, tex_gen) = {
            let Some((mm, bc, tex_gen)) = fast_deps.fast_cache_gens() else {
                return UboRunStats {
                    next_index: index,
                    ubo_pkts: 0,
                    hle_upd: 0,
                    hle_cbu: 0,
                    hle_bind: 0,
                    ubo_bind_pkts: 0,
                };
            };
            (mm.remap_generation(), bc.removal_generation(), tex_gen)
        };
        let is_lazy_gp_ubos = {
            let (_, bm, _, _) = fast_deps.get();
            bm.is_lazy_gp_ubos()
        };
        let flush_gen = self.cb_updater.active_page_flush_gen();
        if !active_mru.is_all_empty() {
            active_mru.revalidate(
                &self.cb_updater,
                fast_deps,
                *active_gens,
                remap_gen,
                tex_gen,
                buf_removal_gen,
                flush_gen,
            );
        }
        let diag_ubo = crate::engine::threed::constant_buffer_updater::ubo_diag::enabled();
        let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
        let track_shadow = mode != SetMmeShadowRamControlMode::MethodPassthrough;
        let words_len = words.len();
        const _: () = assert!(
            UNIFORM_BUFFER_UPDATE_DATA_END_METHOD - UNIFORM_BUFFER_UPDATE_DATA_METHOD == 16
        );
        let mut ubo_pkts = 0u64;
        let mut hle_upd_cnt = 0u64;
        let mut hle_cbu_cnt = 0u64;
        let mut hle_bind_cnt = 0u64;
        let mut ubo_bind_pkts = 0u64;
        let mut ub_offset_dirty = false;
        let mut deferred_data = DeferredUboData::new();
        // Run-local single-4-KiB-page physical dirty bounds `[run_dirty_min, run_dirty_max)`
        // and 64-byte line mask for `run_dirty_va_page`, merged into
        // `cb_updater.pending_dirty` once on 4 KiB page switch, span switch, or run exit.
        let mut run_dirty_va_page = u64::MAX;
        let mut run_dirty_min = u64::MAX;
        let mut run_dirty_max = 0u64;
        let mut run_dirty_mask = 0u64;

        macro_rules! flush_run_dirty {
            (no_reset) => {
                if run_dirty_min < run_dirty_max {
                    let (_, _, bc, _) = fast_deps.get();
                    self.cb_updater.record_active_dirty_span(
                        run_dirty_va_page,
                        run_dirty_min,
                        run_dirty_max,
                        run_dirty_mask,
                        &mut buf_removal_gen,
                        bc,
                        &mut active_mru.slots[0],
                    );
                }
            };
            () => {
                if run_dirty_min < run_dirty_max {
                    let (_, _, bc, _) = fast_deps.get();
                    self.cb_updater.record_active_dirty_span(
                        run_dirty_va_page,
                        run_dirty_min,
                        run_dirty_max,
                        run_dirty_mask,
                        &mut buf_removal_gen,
                        bc,
                        &mut active_mru.slots[0],
                    );
                    run_dirty_va_page = u64::MAX;
                    run_dirty_min = u64::MAX;
                    run_dirty_max = 0;
                    run_dirty_mask = 0;
                }
            };
        }

        macro_rules! record_run_dirty {
            ($gpu_va:expr, $byte_size:expr) => {{
                let pa = active_mru.slots[0].pa_for($gpu_va);
                let end = pa + $byte_size;
                let va_pg0 = $gpu_va & !0xFFF;
                if (pa ^ (end - 1)) < 0x1000 {
                    let line_mask = page_64b_line_mask(pa, end);
                    if run_dirty_va_page == va_pg0 {
                        if pa < run_dirty_min {
                            run_dirty_min = pa;
                        }
                        if end > run_dirty_max {
                            run_dirty_max = end;
                        }
                        run_dirty_mask |= line_mask;
                    } else {
                        flush_run_dirty!(no_reset);
                        run_dirty_va_page = va_pg0;
                        run_dirty_min = pa;
                        run_dirty_max = end;
                        run_dirty_mask = line_mask;
                    }
                } else {
                    let mid_pa = (pa & !0xFFF) + 0x1000;
                    let mask0 = page_64b_line_mask(pa, mid_pa);
                    let mask1 = page_64b_line_mask(mid_pa, end);
                    if run_dirty_va_page == va_pg0 {
                        if pa < run_dirty_min {
                            run_dirty_min = pa;
                        }
                        if mid_pa > run_dirty_max {
                            run_dirty_max = mid_pa;
                        }
                        run_dirty_mask |= mask0;
                        flush_run_dirty!(no_reset);
                    } else {
                        flush_run_dirty!(no_reset);
                        let (_, _, bc, _) = fast_deps.get();
                        self.cb_updater.record_active_dirty_span(
                            va_pg0,
                            pa,
                            mid_pa,
                            mask0,
                            &mut buf_removal_gen,
                            bc,
                            &mut active_mru.slots[0],
                        );
                    }
                    run_dirty_va_page = va_pg0 + 0x1000;
                    run_dirty_min = mid_pa;
                    run_dirty_max = end;
                    run_dirty_mask = mask1;
                }
            }};
        }

        macro_rules! ensure_active_slot {
            ($gpu_va:expr, $byte_size:expr) => {
                if !active_mru.slots[0].covers_range($gpu_va, $byte_size) {
                    flush_run_dirty!();
                    if !active_mru.select_covering($gpu_va, $byte_size) {
                        let Some(hp) = self.cb_updater.resolve_active_hot_page_with_bucket(
                            $gpu_va,
                            $byte_size,
                            remap_gen,
                            tex_gen,
                            |pa| fast_deps.fast_pb_bucket_gens(pa).map(|(_, _, tg)| tg),
                        ) else {
                            break;
                        };
                        active_mru.insert(hp);
                    }
                }
            };
        }

        // SAFETY: `UNIFORM_BUFFER_STATE_METHOD..UNIFORM_BUFFER_UPDATE_DATA_END_METHOD`
        // and all `CLASS_UBO_BIND` methods lie inside
        // `SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END <= REGISTER_COUNT`
        // and carry no `StateUpdater` dirty group; `self.cb_updater` is a
        // disjoint field from `self.state`; `index` is bounds-checked against
        // `words_len` before every `get_unchecked`.
        unsafe {
            let mut ub_base = (u64::from(*regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) as u32)
                << 32)
                | u64::from(*regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) as u32);
            let mut ub_offset = *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3);
            while index < words_len {
                let header = CompressedMethod {
                    method: *words.get_unchecked(index) as u32,
                };
                if header.method_subchannel() != 0 {
                    break;
                }
                let method = header.method_address() as usize;
                if method == UNIFORM_BUFFER_STATE_METHOD && header.sec_op() == SecOp::IncMethod {
                    let count = header.method_count() as usize;
                    if count < 3
                        || method + count > UNIFORM_BUFFER_UPDATE_DATA_END_METHOD
                        || index + 1 + count > words_len
                    {
                        break;
                    }
                    let sz = *words.get_unchecked(index + 1);
                    let hi = *words.get_unchecked(index + 2);
                    let lo = *words.get_unchecked(index + 3);
                    let new_base = (u64::from(hi as u32) << 32) | u64::from(lo as u32);
                    if count == 3 {
                        *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = sz;
                        *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = hi;
                        *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = lo;
                        if track_shadow {
                            *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = sz;
                            *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = hi;
                            *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = lo;
                        }
                        ub_base = new_base;
                        index += 4;
                        continue;
                    }
                    let off = *words.get_unchecked(index + 4);
                    if count == 4 {
                        *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = sz;
                        *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = hi;
                        *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = lo;
                        if track_shadow {
                            *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = sz;
                            *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = hi;
                            *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = lo;
                        }
                        ub_base = new_base;
                        ub_offset = off;
                        ub_offset_dirty = true;
                        index += 5;
                        continue;
                    }
                    let tail = words.get_unchecked(index + 5..index + 1 + count);
                    let len = tail.len();
                    let gpu_va = new_base + u64::from(off as u32);
                    let byte_size = (len as u64) * 4;
                    if len == 0 || len > 1024 || (gpu_va & 3) != 0 {
                        break;
                    }
                    ensure_active_slot!(gpu_va, byte_size);
                    *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = sz;
                    *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = hi;
                    *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = lo;
                    if track_shadow {
                        *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = sz;
                        *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = hi;
                        *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = lo;
                    }
                    ub_base = new_base;
                    let span_off = active_mru.slots[0].off_for(gpu_va);
                    if let Some((first, last_excl)) = self.cb_updater.write_bulk_active(
                        &active_mru.slots[0],
                        span_off,
                        tail,
                        diag_ubo,
                    ) {
                        record_run_dirty!(
                            gpu_va + (first as u64) * 4,
                            ((last_excl - first) as u64) * 4
                        );
                    }
                    deferred_data.write_inc(0, tail);
                    ub_offset = off.wrapping_add((len as i32) * 4);
                    ub_offset_dirty = true;
                    index += 1 + count;
                    ubo_pkts += 1;
                    continue;
                }
                if method == UNIFORM_BUFFER_STATE_METHOD + 3 {
                    let sec_op = header.sec_op();
                    if !matches!(sec_op, SecOp::OneInc | SecOp::IncMethod) {
                        break;
                    }
                    let count = header.method_count() as usize;
                    if count < 2 || index + 1 + count > words_len {
                        break;
                    }
                    if sec_op == SecOp::IncMethod
                        && method + count > UNIFORM_BUFFER_UPDATE_DATA_END_METHOD
                    {
                        break;
                    }
                    let off = *words.get_unchecked(index + 1);
                    let tail = words.get_unchecked(index + 2..index + 1 + count);
                    let len = tail.len();
                    let gpu_va = ub_base + u64::from(off as u32);
                    let byte_size = (len as u64) * 4;
                    if len == 0 || len > 1024 || (gpu_va & 3) != 0 {
                        break;
                    }
                    ensure_active_slot!(gpu_va, byte_size);
                    let span_off = active_mru.slots[0].off_for(gpu_va);
                    if let Some((first, last_excl)) = self.cb_updater.write_bulk_active(
                        &active_mru.slots[0],
                        span_off,
                        tail,
                        diag_ubo,
                    ) {
                        record_run_dirty!(
                            gpu_va + (first as u64) * 4,
                            ((last_excl - first) as u64) * 4
                        );
                    }
                    let written = (len as i32) * 4;
                    if sec_op == SecOp::OneInc {
                        deferred_data.write_slot(0, *tail.get_unchecked(tail.len() - 1));
                    } else {
                        deferred_data.write_inc(0, tail);
                    }
                    ub_offset = off.wrapping_add(written);
                    ub_offset_dirty = true;
                    index += 1 + count;
                    ubo_pkts += 1;
                    continue;
                }
                if (UNIFORM_BUFFER_UPDATE_DATA_METHOD..UNIFORM_BUFFER_UPDATE_DATA_END_METHOD)
                    .contains(&method)
                {
                    let sec_op = header.sec_op();
                    let slot = method - UNIFORM_BUFFER_UPDATE_DATA_METHOD;
                    if sec_op == SecOp::ImmdDataMethod {
                        let val = header.immd_data();
                        let gpu_va = ub_base + u64::from(ub_offset as u32);
                        if (gpu_va & 3) != 0 {
                            break;
                        }
                        ensure_active_slot!(gpu_va, 4);
                        let span_off = active_mru.slots[0].off_for(gpu_va);
                        if self.cb_updater.write_immd_word_active(
                            &active_mru.slots[0],
                            span_off,
                            val,
                            diag_ubo,
                        ) {
                            record_run_dirty!(gpu_va, 4);
                        }
                        deferred_data.write_slot(slot, val);
                        ub_offset = ub_offset.wrapping_add(4);
                        ub_offset_dirty = true;
                        index += 1;
                        ubo_pkts += 1;
                        continue;
                    }
                    let count = header.method_count() as usize;
                    let span = match sec_op {
                        SecOp::IncMethod => count,
                        SecOp::NonIncMethod => count.min(1),
                        SecOp::OneInc => count.min(2),
                        _ => break,
                    };
                    if count == 0
                        || method + span > UNIFORM_BUFFER_UPDATE_DATA_END_METHOD
                        || index + 1 + count > words_len
                    {
                        break;
                    }
                    let tail = words.get_unchecked(index + 1..index + 1 + count);
                    let len = tail.len();
                    let gpu_va = ub_base + u64::from(ub_offset as u32);
                    let byte_size = (len as u64) * 4;
                    if len == 0 || len > 1024 || (gpu_va & 3) != 0 {
                        break;
                    }
                    ensure_active_slot!(gpu_va, byte_size);
                    let span_off = active_mru.slots[0].off_for(gpu_va);
                    if let Some((first, last_excl)) = self.cb_updater.write_bulk_active(
                        &active_mru.slots[0],
                        span_off,
                        tail,
                        diag_ubo,
                    ) {
                        record_run_dirty!(
                            gpu_va + (first as u64) * 4,
                            ((last_excl - first) as u64) * 4
                        );
                    }
                    let written = (len as i32) * 4;
                    match sec_op {
                        SecOp::NonIncMethod => {
                            deferred_data.write_slot(slot, *tail.get_unchecked(count - 1));
                        }
                        SecOp::OneInc => {
                            deferred_data.write_one_inc(slot, tail);
                        }
                        SecOp::IncMethod => {
                            deferred_data.write_inc(slot, tail);
                        }
                        _ => unreachable!(),
                    }
                    ub_offset = ub_offset.wrapping_add(written);
                    ub_offset_dirty = true;
                    index += 1 + count;
                    ubo_pkts += 1;
                    continue;
                }
                if method < ENGINE_METHOD_END && REGISTER_CLASS[method] == CLASS_UBO_BIND {
                    let (bind_arg, advance) = match header.sec_op() {
                        SecOp::ImmdDataMethod => (header.immd_data(), 1usize),
                        SecOp::IncMethod | SecOp::NonIncMethod | SecOp::OneInc
                            if header.method_count() == 1 && index + 2 <= words_len =>
                        {
                            (*words.get_unchecked(index + 1), 2usize)
                        }
                        _ => break,
                    };
                    *regs_ptr.add(method) = bind_arg;
                    if track_shadow {
                        *shadow_ptr.add(method) = bind_arg;
                    }
                    let stage = (method - UNIFORM_BUFFER_BIND_VERTEX_METHOD) >> 3;
                    let ub_size = *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD);
                    if (bind_arg & 1) == 0 {
                        let ub = UniformBufferState {
                            size: ub_size,
                            address: GpuVa {
                                high: (ub_base >> 32) as u32,
                                low: ub_base as u32,
                            },
                            offset: ub_offset,
                        };
                        let (mm, bm, bc, _) = fast_deps.get();
                        self.cb_updater.bind_stage(stage, bind_arg, ub, mm, bm, bc);
                    } else {
                        let slot_idx = ((bind_arg >> 4) & 0x1f) as usize;
                        if !is_lazy_gp_ubos {
                            flush_run_dirty!();
                        }
                        let (mm, bm, bc, _) = fast_deps.get();
                        self.cb_updater.bind_stage_enabled_direct(
                            stage,
                            slot_idx,
                            ub_base,
                            u64::from(ub_size as u32),
                            mm,
                            bm,
                            bc,
                        );
                        if !is_lazy_gp_ubos {
                            active_mru.invalidate_all_pending_slots();
                            let new_buf_gen = bc.removal_generation();
                            if new_buf_gen != buf_removal_gen {
                                buf_removal_gen = new_buf_gen;
                                active_mru.check_unmodified_after_op(&self.cb_updater);
                            }
                        }
                    }
                    index += advance;
                    ubo_bind_pkts += 1;
                    continue;
                }
                if can_inline_ubo_macros && method >= ENGINE_METHOD_END && (method & 1) == 0 {
                    let Some(fc) = fifo_class.as_deref_mut() else {
                        break;
                    };
                    let macro_index = (method >> 1) & MACRO_INDEX_MASK;
                    let Some(hle_fn) = fc.try_peek_fast_sub0_hle(macro_index) else {
                        break;
                    };
                    if hle_fn == MacroHleFunctionName::AmpereBindUniformBuffer {
                        if header.sec_op() != SecOp::OneInc {
                            break;
                        }
                        let count = header.method_count() as usize;
                        if count < 4 || index + 1 + count > words_len {
                            break;
                        }
                        let r5 = *words.get_unchecked(index + 1) as u32;
                        let r4 = *words.get_unchecked(index + 2) as u32;
                        let r3 = *words.get_unchecked(index + 3) as u32;
                        let r2 = *words.get_unchecked(index + 4) as u32;
                        let r5_eff = if (r5 as i32) >= 8 {
                            fc.mme2_shared().dram_read(0x520_u32.wrapping_add(r5))
                        } else {
                            r5
                        };
                        if (r5_eff as i32) < 0xF && ((r5_eff & 7) as usize) >= 5 {
                            break;
                        }
                        if (r5 as i32) >= 8 {
                            let shared = fc.mme2_shared_mut();
                            let r1 = 0x480_u32 | ((r5 & 3) << 5) | ((r4 & 0xF) << 1);
                            shared.dram_write(r1, r3);
                            shared.dram_write(r1.wrapping_add(1), r2);
                        }
                        if (r5_eff as i32) < 0xF {
                            let stage = (r5_eff & 7) as usize;
                            let slot_raw = r4.wrapping_add(3);
                            let bind_val = 1 | ((slot_raw as i32) << 4);
                            let slot_idx = (slot_raw & 0x1F) as usize;
                            let size = (r2 >> 12) as i32;
                            let addr_high = r2 & 0xFF;
                            let addr_low = r3;
                            let bind_method = UNIFORM_BUFFER_BIND_VERTEX_METHOD + stage * 8;
                            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
                            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_high as i32;
                            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_low as i32;
                            *regs_ptr.add(bind_method) = bind_val;
                            if track_shadow {
                                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
                                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_high as i32;
                                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_low as i32;
                                *shadow_ptr.add(bind_method) = bind_val;
                            }
                            let address = (u64::from(addr_high) << 32) | u64::from(addr_low);
                            ub_base = address;
                            if !is_lazy_gp_ubos {
                                flush_run_dirty!();
                            }
                            let (mm, bm, bc, _) = fast_deps.get();
                            self.cb_updater.bind_stage_enabled_direct(
                                stage,
                                slot_idx,
                                address,
                                u64::from(size as u32),
                                mm,
                                bm,
                                bc,
                            );
                            if !is_lazy_gp_ubos {
                                active_mru.invalidate_all_pending_slots();
                                let new_buf_gen = bc.removal_generation();
                                if new_buf_gen != buf_removal_gen {
                                    buf_removal_gen = new_buf_gen;
                                    active_mru.check_unmodified_after_op(&self.cb_updater);
                                }
                            }
                        }
                        index += 1 + count;
                        hle_bind_cnt += 1;
                        continue;
                    }
                    let (arg0, advance) = match header.sec_op() {
                        SecOp::ImmdDataMethod => (header.immd_data(), 1usize),
                        SecOp::IncMethod | SecOp::NonIncMethod | SecOp::OneInc
                            if header.method_count() == 1 && index + 2 <= words_len =>
                        {
                            (*words.get_unchecked(index + 1), 2usize)
                        }
                        _ => break,
                    };
                    match hle_fn {
                        MacroHleFunctionName::AmpereUpdateUniformBufferState => {
                            let shared = fc.mme2_shared();
                            let size = shared.dram_read(0x543) as i32;
                            let addr = shared.dram_read(0x53c_u32.wrapping_add(arg0 as u32));
                            let addr_hi = (addr >> 24) as i32;
                            let addr_lo = (addr << 8) as i32;
                            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
                            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_hi;
                            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_lo;
                            if track_shadow {
                                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
                                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_hi;
                                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_lo;
                            }
                            ub_base = u64::from(addr) << 8;
                            index += advance;
                            hle_upd_cnt += 1;
                            continue;
                        }
                        MacroHleFunctionName::AmpereUpdateUniformBufferStateCbu => {
                            let addr = fc.mme2_shared().dram_read(0x537);
                            let addr_hi = (addr >> 24) as i32;
                            let addr_lo = (addr << 8) as i32;
                            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = 0x900;
                            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_hi;
                            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_lo;
                            if track_shadow {
                                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = 0x900;
                                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_hi;
                                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_lo;
                            }
                            ub_base = u64::from(addr) << 8;
                            ub_offset = ((arg0 as u32) << 2) as i32;
                            ub_offset_dirty = true;
                            index += advance;
                            hle_cbu_cnt += 1;
                            continue;
                        }
                        _ => break,
                    }
                }
                break;
            }
            deferred_data.flush_to_regs(regs_ptr, shadow_ptr, track_shadow);
            if ub_offset_dirty {
                *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3) = ub_offset;
                if track_shadow {
                    *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3) = ub_offset;
                }
            }
        }
        if run_dirty_min < run_dirty_max {
            let (_, _, bc, _) = fast_deps.get();
            self.cb_updater.record_active_dirty_span(
                run_dirty_va_page,
                run_dirty_min,
                run_dirty_max,
                run_dirty_mask,
                &mut buf_removal_gen,
                bc,
                &mut active_mru.slots[0],
            );
        }
        *active_gens = (
            remap_gen,
            tex_gen,
            buf_removal_gen,
            self.cb_updater.active_page_flush_gen(),
        );
        UboRunStats {
            next_index: index,
            ubo_pkts,
            hle_upd: hle_upd_cnt,
            hle_cbu: hle_cbu_cnt,
            hle_bind: hle_bind_cnt,
            ubo_bind_pkts,
        }
    }

    /// Tight run consumer for consecutive `AmpereBindUniformBuffer` inline HLE
    /// packets (`OneInc` with `count >= 4`), hoisting `fast_deps.get()` across
    /// the entire run and avoiding outer packet-loop re-dispatch overhead.
    #[inline]
    fn consume_ampere_ubo_bind_run<D: PacketDeps<R>>(
        &mut self,
        fast_deps: &mut D,
        fc: &mut GPFifoClass,
        shadow_mode: SetMmeShadowRamControlMode,
        words: &[i32],
        mut index: usize,
        macro_index: usize,
    ) -> (usize, u64) {
        let (mm, bm, bc, _) = fast_deps.get();
        let track_shadow = shadow_mode != SetMmeShadowRamControlMode::MethodPassthrough;
        let is_replay = shadow_mode == SetMmeShadowRamControlMode::MethodReplay;
        let words_len = words.len();
        let mut pkts = 0u64;
        while index < words_len {
            // SAFETY: `index < words_len`.
            let header = CompressedMethod {
                method: unsafe { *words.get_unchecked(index) } as u32,
            };
            if header.method_subchannel() != 0 || header.sec_op() != SecOp::OneInc {
                break;
            }
            let method = header.method_address() as usize;
            if method < ENGINE_METHOD_END || (method & 1) != 0 {
                break;
            }
            let cur_macro = (method >> 1) & MACRO_INDEX_MASK;
            if cur_macro != macro_index
                && fc.try_peek_fast_sub0_hle(cur_macro)
                    != Some(MacroHleFunctionName::AmpereBindUniformBuffer)
            {
                break;
            }
            let count = header.method_count() as usize;
            let end = index + 1 + count;
            if count < 4 || end > words_len {
                break;
            }
            // SAFETY: `count >= 4` and `index + 5 <= end <= words_len`.
            let (mut r5, r4, r3, r2) = unsafe {
                (
                    *words.get_unchecked(index + 1) as u32,
                    *words.get_unchecked(index + 2) as u32,
                    *words.get_unchecked(index + 3) as u32,
                    *words.get_unchecked(index + 4) as u32,
                )
            };
            if (r5 as i32) >= 8 {
                let shared = fc.mme2_shared_mut();
                let r0_old = 0x520_u32.wrapping_add(r5);
                let r1 = 0x480_u32 | ((r5 & 3) << 5) | ((r4 & 0xF) << 1);
                r5 = shared.dram_read(r0_old);
                shared.dram_write(r1, r3);
                shared.dram_write(r1.wrapping_add(1), r2);
            }
            if (r5 as i32) < 0xF {
                let stage = (r5 & 7) as usize;
                let slot_raw = r4.wrapping_add(3);
                let bind_val = 1 | ((slot_raw as i32) << 4);
                let slot_idx = (slot_raw & 0x1F) as usize;
                let size = (r2 >> 12) as i32;
                let addr_high = r2 & 0xFF;
                let addr_low = r3;
                if is_replay || stage >= 5 {
                    self.select_and_bind_uniform_buffer(
                        stage, bind_val, size, addr_high, addr_low, mm, bm, bc,
                    );
                } else {
                    let bind_method = UNIFORM_BUFFER_BIND_VERTEX_METHOD + stage * 8;
                    let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
                    // SAFETY: `UNIFORM_BUFFER_STATE_METHOD + 2` and `bind_method`
                    // lie strictly inside `SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END`.
                    unsafe {
                        *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
                        *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_high as i32;
                        *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_low as i32;
                        *regs_ptr.add(bind_method) = bind_val;
                        if track_shadow {
                            *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
                            *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_high as i32;
                            *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_low as i32;
                            *shadow_ptr.add(bind_method) = bind_val;
                        }
                    }
                    let address = (u64::from(addr_high) << 32) | u64::from(addr_low);
                    self.cb_updater.bind_stage_enabled_direct(
                        stage,
                        slot_idx,
                        address,
                        u64::from(size as u32),
                        mm,
                        bm,
                        bc,
                    );
                }
            }
            index = end;
            pkts += 1;
        }
        (index, pkts)
    }

    /// Following an `AmpereUpdateUniformBufferState` or
    /// `AmpereUpdateUniformBufferStateCbu` inline HLE macro, immediately enters
    /// [`Self::consume_ubo_update_run`] when the next packet begins an inline
    /// UBO data update run (non-replay modes).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn try_follow_ubo_update_run<D: PacketDeps<R>>(
        &mut self,
        fast_deps: &mut D,
        fc: &mut GPFifoClass,
        can_inline: bool,
        shadow_mode: SetMmeShadowRamControlMode,
        words: &[i32],
        index: &mut usize,
        diag: bool,
        reg_sample: &mut u32,
        ubo_sample: &mut u32,
        ubo_ns: Option<&mut u64>,
        active_ubo_mru: &mut ActiveHotUboMru,
        active_ubo_gens: &mut (u64, u64, u64, u64),
    ) {
        if shadow_mode == SetMmeShadowRamControlMode::MethodReplay || *index >= words.len() {
            return;
        }
        // SAFETY: `*index < words.len()` verified above.
        let next_hdr = CompressedMethod {
            method: unsafe { *words.get_unchecked(*index) } as u32,
        };
        let next_m = next_hdr.method_address() as usize;
        let next_is_ubo_pkt = next_hdr.method_subchannel() == 0
            && ((UNIFORM_BUFFER_UPDATE_DATA_METHOD..UNIFORM_BUFFER_UPDATE_DATA_END_METHOD)
                .contains(&next_m)
                || (next_m == UNIFORM_BUFFER_STATE_METHOD + 3
                    && matches!(next_hdr.sec_op(), SecOp::OneInc | SecOp::IncMethod)
                    && next_hdr.method_count() >= 2)
                || (next_m == UNIFORM_BUFFER_STATE_METHOD
                    && next_hdr.sec_op() == SecOp::IncMethod
                    && next_hdr.method_count() >= 5));
        if !next_is_ubo_pkt {
            return;
        }
        let run_reg_t0 = (diag && {
            let n = *reg_sample;
            *reg_sample = n.wrapping_add(1);
            (n & 63) == 0
        })
        .then(std::time::Instant::now);
        let run_ubo_t0 = (ubo_ns.is_some() && {
            let n = *ubo_sample;
            *ubo_sample = n.wrapping_add(1);
            (n & 63) == 0
        })
        .then(std::time::Instant::now);
        let start_idx = *index;
        let stats = self.consume_ubo_update_run(
            fast_deps,
            Some(fc),
            can_inline,
            shadow_mode,
            words,
            start_idx,
            active_ubo_mru,
            active_ubo_gens,
        );
        *index = stats.next_index;
        if let (Some(t), Some(acc)) = (run_ubo_t0.filter(|_| stats.ubo_pkts != 0), ubo_ns) {
            *acc = acc.saturating_add(scale_sub0_sampled_ns(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            ));
        }
        if let Some(t) = run_reg_t0 {
            record_ubo_run_reg_sample(&stats, start_idx, t);
        }
    }

    /// Mode-hoisted fast path for [`Self::update_uniform_buffer_state`].
    #[inline]
    pub(crate) fn update_uniform_buffer_state_with_mode(
        &mut self,
        size: i32,
        addr_high: u32,
        addr_low: u32,
        mode: SetMmeShadowRamControlMode,
    ) {
        if mode == SetMmeShadowRamControlMode::MethodReplay {
            self.update_uniform_buffer_state(size, addr_high, addr_low);
            return;
        }
        let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
        // SAFETY: `UNIFORM_BUFFER_STATE_METHOD + 2 < ENGINE_METHOD_END <= REGISTER_COUNT`,
        // above `SHADOW_TRACKED_START_METHOD`.
        unsafe {
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_high as i32;
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_low as i32;
            if mode != SetMmeShadowRamControlMode::MethodPassthrough {
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_high as i32;
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_low as i32;
            }
        }
    }

    /// Mode-hoisted fast path for [`Self::update_uniform_buffer_state_full`].
    #[inline]
    pub(crate) fn update_uniform_buffer_state_full_with_mode(
        &mut self,
        size: i32,
        addr_high: u32,
        addr_low: u32,
        offset: i32,
        mode: SetMmeShadowRamControlMode,
    ) {
        if mode == SetMmeShadowRamControlMode::MethodReplay {
            self.update_uniform_buffer_state_full(size, addr_high, addr_low, offset);
            return;
        }
        let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
        // SAFETY: `UNIFORM_BUFFER_STATE_METHOD + 3 < ENGINE_METHOD_END <= REGISTER_COUNT`,
        // above `SHADOW_TRACKED_START_METHOD`.
        unsafe {
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_high as i32;
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_low as i32;
            *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3) = offset;
            if mode != SetMmeShadowRamControlMode::MethodPassthrough {
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_high as i32;
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_low as i32;
                *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 3) = offset;
            }
        }
    }

    /// Writes a plain (non-side-effect) register directly with redundancy check
    /// and dirty tracking.
    #[inline]
    pub fn write_plain_fast(&mut self, offset: i32, data: i32) {
        debug_assert!(offset >= 0 && register_class(offset as usize) == CLASS_PLAIN);
        if self.state.write_with_redundancy_check(offset, data) {
            self.state_updater.set_dirty(offset);
        }
    }

    /// Current MME shadow RAM mode, hoisted once before a batch of
    /// [`Self::write_plain_dirty`] register writes.
    #[inline]
    #[must_use]
    pub(crate) fn shadow_ram_control(&self) -> SetMmeShadowRamControlMode {
        self.state.shadow_ram_control()
    }

    /// Writes a plain (non-side-effect) register at byte `offset` directly
    /// through the register window, accumulating dirty group bits into
    /// `local_dirty` instead of updating `state_updater` on every write.
    ///
    /// Caller MUST pass the accumulated `local_dirty` to
    /// [`Self::flush_plain_dirty`] before any draw or clear reads dirty state.
    #[inline]
    pub(crate) fn write_plain_dirty(
        &mut self,
        offset: i32,
        data: i32,
        mode: SetMmeShadowRamControlMode,
        local_dirty: &mut u64,
    ) {
        debug_assert!(offset >= 0 && register_class(offset as usize) == CLASS_PLAIN);
        Self::write_plain_one_direct(
            &mut self.state,
            &mut self.state_updater,
            local_dirty,
            mode,
            (offset as usize) >> 2,
            data,
        );
    }

    /// Writes an increasing burst of `CLASS_PLAIN` registers starting at
    /// `start_method`, accumulating dirty group bits into `local_dirty`.
    #[inline]
    pub(crate) fn write_plain_inc_dirty(
        &mut self,
        start_method: usize,
        data: &[i32],
        mode: SetMmeShadowRamControlMode,
        local_dirty: &mut u64,
    ) {
        debug_assert!(
            start_method >= ENGINE_METHOD_START
                && start_method.saturating_add(data.len()) <= ENGINE_METHOD_END
                && REGISTER_CLASS[start_method..start_method + data.len()]
                    .iter()
                    .all(|&c| c == CLASS_PLAIN)
        );
        Self::write_plain_inc_direct(
            &mut self.state,
            &mut self.state_updater,
            local_dirty,
            mode,
            start_method,
            data,
        );
    }

    /// Flushes a `local_dirty` group bitmask accumulated by
    /// [`Self::write_plain_dirty`] / [`Self::write_plain_inc_dirty`] into the
    /// state updater in one operation.
    #[inline]
    pub(crate) fn flush_plain_dirty(&mut self, local_dirty: u64) {
        Self::flush_local_dirty(&mut self.state_updater, local_dirty);
    }

    /// Writes an increasing burst of registers starting at `start_method` if
    /// every touched register is `CLASS_PLAIN` within `ENGINE_METHOD_START..ENGINE_METHOD_END`.
    /// Returns `true` if handled.
    #[inline]
    pub fn try_write_plain_increasing_batch(&mut self, start_method: usize, data: &[i32]) -> bool {
        let len = data.len();
        if start_method < ENGINE_METHOD_START
            || start_method.saturating_add(len) > ENGINE_METHOD_END
        {
            return false;
        }
        let class = REGISTER_CLASS[start_method..start_method + len]
            .iter()
            .fold(CLASS_PLAIN, |all, &c| all | c);
        if class != CLASS_PLAIN {
            return false;
        }
        let mode = self.state.shadow_ram_control();
        let mut local_dirty = 0u64;
        Self::write_plain_inc_direct(
            &mut self.state,
            &mut self.state_updater,
            &mut local_dirty,
            mode,
            start_method,
            data,
        );
        Self::flush_local_dirty(&mut self.state_updater, local_dirty);
        true
    }

    /// Writes a single plain register in `0..ENGINE_METHOD_END` directly
    /// through the register-window pointers, accumulating dirty group bits into
    /// `local_dirty`.
    #[inline]
    fn write_plain_one_direct(
        state: &mut DeviceStateWithShadow<ThreedClassState>,
        state_updater: &mut StateUpdater<R>,
        local_dirty: &mut u64,
        mode: SetMmeShadowRamControlMode,
        method: usize,
        value: i32,
    ) {
        debug_assert!(method < ENGINE_METHOD_END);
        debug_assert!(method * 4 != ThreedClassState::SHADOW_RAM_CONTROL_OFFSET);
        let (regs_ptr, shadow_ptr, _) = state.window_pointers();
        // SAFETY: `method < ENGINE_METHOD_END == BLOCK_SIZE <= REGISTER_COUNT`.
        unsafe {
            let actual = match mode {
                SetMmeShadowRamControlMode::MethodPassthrough => value,
                SetMmeShadowRamControlMode::MethodTrack
                | SetMmeShadowRamControlMode::MethodTrackWithFilter => {
                    if method >= SHADOW_TRACKED_START_METHOD {
                        *shadow_ptr.add(method) = value;
                    }
                    value
                }
                SetMmeShadowRamControlMode::MethodReplay => {
                    if method >= SHADOW_TRACKED_START_METHOD {
                        *shadow_ptr.add(method)
                    } else {
                        value
                    }
                }
            };
            let slot = &mut *regs_ptr.add(method);
            if *slot != actual {
                *slot = actual;
                let (groups_ptr, _) = state_updater.window_pointers();
                let g = *groups_ptr.add(method);
                *local_dirty |= u64::from(g != 0) << (g.wrapping_sub(1) & 63);
                if g == 2 {
                    const VA_START_METHOD: usize =
                        offset_of!(ThreedClassState, vertex_attrib_state) / 4;
                    let idx = method.wrapping_sub(VA_START_METHOD);
                    if idx < 32 {
                        state_updater.mark_va_dirty_mask(1u32 << idx);
                    }
                }
            }
        }
    }

    /// Direct hoisted write helper for `AmpereSetVertexBuffers` (`slot=0x4d`)
    /// when `mode != MethodReplay`: writes all vertex-buffer enable/stride
    /// words (`0x1C00 + slot*16`), divisor words (`0x1C0C + slot*16`), and
    /// instanced flags (`0x1880 + slot*4`) in one window-pointer acquisition.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_ampere_vertex_buffers_direct(
        &mut self,
        ctrl_words: &[i32],
        ctrl_zero_end: usize,
        div_words: &[i32],
        inst_bits: u32,
        inst_active: usize,
        inst_total: usize,
        mode: SetMmeShadowRamControlMode,
        local_dirty: &mut u64,
    ) {
        const VB_CTRL_START_METHOD: usize = 0x1C00 / 4;
        const VB_DIV_START_METHOD: usize = 0x1C0C / 4;
        const VB_INST_START_METHOD: usize = 0x1880 / 4;
        debug_assert!(
            mode != SetMmeShadowRamControlMode::MethodReplay
                && ctrl_words.len() <= 16
                && ctrl_zero_end <= 16
                && div_words.len() <= 16
                && inst_active <= 16
                && inst_total <= 16
        );
        let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
        let (groups_ptr, _) = self.state_updater.window_pointers();
        let track_shadow = mode != SetMmeShadowRamControlMode::MethodPassthrough;
        let mut dirty = *local_dirty;
        // SAFETY: all written methods lie in `0x620..=0x73F` which is strictly
        // inside `SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END <= REGISTER_COUNT`.
        unsafe {
            let mut write_one = |m: usize, val: i32| {
                if track_shadow {
                    *shadow_ptr.add(m) = val;
                }
                let slot = &mut *regs_ptr.add(m);
                if *slot != val {
                    *slot = val;
                    let g = *groups_ptr.add(m);
                    dirty |= u64::from(g != 0) << (g.wrapping_sub(1) & 63);
                }
            };
            for (i, &val) in ctrl_words.iter().enumerate() {
                write_one(VB_CTRL_START_METHOD + i * 4, val);
            }
            for i in ctrl_words.len()..ctrl_zero_end {
                write_one(VB_CTRL_START_METHOD + i * 4, 0);
            }
            for (i, &val) in div_words.iter().enumerate() {
                write_one(VB_DIV_START_METHOD + i * 4, val);
            }
            let mut bits = inst_bits;
            for i in 0..inst_active {
                write_one(VB_INST_START_METHOD + i, (bits & 1) as i32);
                bits >>= 1;
            }
            for i in inst_active..inst_total {
                write_one(VB_INST_START_METHOD + i, 0);
            }
        }
        *local_dirty = dirty;
    }

    /// Writes an increasing slice of plain registers in `0..ENGINE_METHOD_END`,
    /// specializing once on `mode` and accumulating dirty bits into `local_dirty`.
    #[inline]
    fn write_plain_inc_direct(
        state: &mut DeviceStateWithShadow<ThreedClassState>,
        state_updater: &mut StateUpdater<R>,
        local_dirty: &mut u64,
        mode: SetMmeShadowRamControlMode,
        start_method: usize,
        data: &[i32],
    ) {
        let len = data.len();
        if len == 0 {
            return;
        }
        debug_assert!(burst_method_end(start_method).is_some_and(|end| start_method + len <= end));
        const VA_START_METHOD: usize = offset_of!(ThreedClassState, vertex_attrib_state) / 4;
        let (regs_ptr, shadow_ptr, _) = state.window_pointers();
        let (groups_ptr, _) = state_updater.window_pointers();
        let mut dirty = *local_dirty;
        let mut va_dirty = 0u32;
        // SAFETY: `start_method + len <= ENGINE_METHOD_END == BLOCK_SIZE <= REGISTER_COUNT`;
        // `regs`, `shadow`, and `groups` come from disjoint fields.
        unsafe {
            let regs = core::slice::from_raw_parts_mut(regs_ptr.add(start_method), len);
            let groups = core::slice::from_raw_parts(groups_ptr.add(start_method), len);
            match mode {
                SetMmeShadowRamControlMode::MethodPassthrough => {
                    for i in 0..len {
                        let value = *data.get_unchecked(i);
                        let slot = regs.get_unchecked_mut(i);
                        let old = *slot;
                        *slot = value;
                        let changed = u64::from(old != value);
                        let g = *groups.get_unchecked(i);
                        dirty |= (changed & u64::from(g != 0)) << (g.wrapping_sub(1) & 63);
                        va_dirty |= u32::from(old != value && g == 2)
                            << ((start_method + i).wrapping_sub(VA_START_METHOD) & 31);
                    }
                }
                SetMmeShadowRamControlMode::MethodTrack
                | SetMmeShadowRamControlMode::MethodTrackWithFilter => {
                    if start_method >= SHADOW_TRACKED_START_METHOD {
                        if len <= 4 {
                            let shadow =
                                core::slice::from_raw_parts_mut(shadow_ptr.add(start_method), len);
                            for i in 0..len {
                                let value = *data.get_unchecked(i);
                                *shadow.get_unchecked_mut(i) = value;
                                let slot = regs.get_unchecked_mut(i);
                                let old = *slot;
                                *slot = value;
                                let changed = u64::from(old != value);
                                let g = *groups.get_unchecked(i);
                                dirty |= (changed & u64::from(g != 0)) << (g.wrapping_sub(1) & 63);
                                va_dirty |= u32::from(old != value && g == 2)
                                    << ((start_method + i).wrapping_sub(VA_START_METHOD) & 31);
                            }
                        } else {
                            core::ptr::copy_nonoverlapping(
                                data.as_ptr(),
                                shadow_ptr.add(start_method),
                                len,
                            );
                            for i in 0..len {
                                let value = *data.get_unchecked(i);
                                let slot = regs.get_unchecked_mut(i);
                                let old = *slot;
                                *slot = value;
                                let changed = u64::from(old != value);
                                let g = *groups.get_unchecked(i);
                                dirty |= (changed & u64::from(g != 0)) << (g.wrapping_sub(1) & 63);
                                va_dirty |= u32::from(old != value && g == 2)
                                    << ((start_method + i).wrapping_sub(VA_START_METHOD) & 31);
                            }
                        }
                    } else {
                        for i in 0..len {
                            let value = *data.get_unchecked(i);
                            let m = start_method + i;
                            if m >= SHADOW_TRACKED_START_METHOD {
                                *shadow_ptr.add(m) = value;
                            }
                            let slot = regs.get_unchecked_mut(i);
                            let old = *slot;
                            *slot = value;
                            let changed = u64::from(old != value);
                            let g = *groups.get_unchecked(i);
                            dirty |= (changed & u64::from(g != 0)) << (g.wrapping_sub(1) & 63);
                            va_dirty |= u32::from(old != value && g == 2)
                                << (m.wrapping_sub(VA_START_METHOD) & 31);
                        }
                    }
                }
                SetMmeShadowRamControlMode::MethodReplay => {
                    for i in 0..len {
                        let m = start_method + i;
                        let actual = if m >= SHADOW_TRACKED_START_METHOD {
                            *shadow_ptr.add(m)
                        } else {
                            *data.get_unchecked(i)
                        };
                        let slot = regs.get_unchecked_mut(i);
                        let old = *slot;
                        *slot = actual;
                        let changed = u64::from(old != actual);
                        let g = *groups.get_unchecked(i);
                        dirty |= (changed & u64::from(g != 0)) << (g.wrapping_sub(1) & 63);
                        va_dirty |= u32::from(old != actual && g == 2)
                            << (m.wrapping_sub(VA_START_METHOD) & 31);
                    }
                }
            }
        }
        *local_dirty = dirty;
        if va_dirty != 0 {
            state_updater.mark_va_dirty_mask(va_dirty);
        }
    }

    /// Consumes a run of consecutive `CLASS_PLAIN` subchannel-0 packets in
    /// `SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END` with `(regs_ptr,
    /// shadow_ptr, packed_ptr)` hoisted and `TRACK_SHADOW` monomorphized.
    /// Returns `(new_index, packets_consumed)`.
    #[cfg(test)]
    #[inline]
    fn consume_plain_run(
        state: &mut DeviceStateWithShadow<ThreedClassState>,
        plain_group_table: &[u16; ENGINE_METHOD_END],
        local_dirty: &mut u64,
        mode: SetMmeShadowRamControlMode,
        words: &[i32],
        index: usize,
    ) -> (usize, u64) {
        let mut ignored_va_dirty = 0u32;
        Self::consume_plain_run_va(
            state,
            plain_group_table,
            local_dirty,
            &mut ignored_va_dirty,
            mode,
            words,
            index,
        )
    }

    #[inline]
    fn consume_plain_run_va(
        state: &mut DeviceStateWithShadow<ThreedClassState>,
        plain_group_table: &[u16; ENGINE_METHOD_END],
        local_dirty: &mut u64,
        va_dirty: &mut u32,
        mode: SetMmeShadowRamControlMode,
        words: &[i32],
        index: usize,
    ) -> (usize, u64) {
        debug_assert_ne!(mode, SetMmeShadowRamControlMode::MethodReplay);
        if mode == SetMmeShadowRamControlMode::MethodPassthrough {
            Self::consume_plain_run_const::<false>(
                state,
                plain_group_table,
                local_dirty,
                va_dirty,
                words,
                index,
            )
        } else {
            Self::consume_plain_run_const::<true>(
                state,
                plain_group_table,
                local_dirty,
                va_dirty,
                words,
                index,
            )
        }
    }

    /// Monomorphized inner loop of [`Self::consume_plain_run_va`].
    #[inline]
    fn consume_plain_run_const<const TRACK_SHADOW: bool>(
        state: &mut DeviceStateWithShadow<ThreedClassState>,
        plain_group_table: &[u16; ENGINE_METHOD_END],
        local_dirty: &mut u64,
        va_dirty: &mut u32,
        words: &[i32],
        mut index: usize,
    ) -> (usize, u64) {
        let (regs_ptr, shadow_ptr, _) = state.window_pointers();
        let packed_ptr = plain_group_table.as_ptr();
        let mut dirty = *local_dirty;
        let mut local_va = *va_dirty;
        let mut pkts = 0u64;
        let words_len = words.len();
        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn write_plain_slot<const TRACK_SHADOW: bool>(
            regs_ptr: *mut i32,
            shadow_ptr: *mut i32,
            dirty: &mut u64,
            va_dirty: &mut u32,
            method: usize,
            value: i32,
            group: u8,
        ) {
            const VA_START_METHOD: usize = offset_of!(ThreedClassState, vertex_attrib_state) / 4;
            // SAFETY: Caller guarantees `method < ENGINE_METHOD_END <= REGISTER_COUNT`
            // and disjoint register/shadow pointers.
            unsafe {
                let slot = &mut *regs_ptr.add(method);
                if *slot != value {
                    *slot = value;
                    if TRACK_SHADOW {
                        *shadow_ptr.add(method) = value;
                    }
                    if group != 0 {
                        *dirty |= 1u64 << (group.wrapping_sub(1) & 63);
                        if group == 2 {
                            *va_dirty |= 1u32 << (method.wrapping_sub(VA_START_METHOD) & 31);
                        }
                    }
                } else if TRACK_SHADOW {
                    let sslot = &mut *shadow_ptr.add(method);
                    if *sslot != value {
                        *sslot = value;
                    }
                }
            }
        }

        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn write_plain_non_inc_slice<const TRACK_SHADOW: bool>(
            regs_ptr: *mut i32,
            shadow_ptr: *mut i32,
            dirty: &mut u64,
            va_dirty: &mut u32,
            method: usize,
            data: &[i32],
            group: u8,
        ) {
            const VA_START_METHOD: usize = offset_of!(ThreedClassState, vertex_attrib_state) / 4;
            // SAFETY: Caller guarantees `method < ENGINE_METHOD_END <= REGISTER_COUNT`
            // and `!data.is_empty()`.
            unsafe {
                let slot = &mut *regs_ptr.add(method);
                let mut cur = *slot;
                let mut changed = false;
                for &value in data {
                    if cur != value {
                        cur = value;
                        changed = true;
                    }
                }
                if TRACK_SHADOW {
                    let last = *data.get_unchecked(data.len() - 1);
                    let sslot = &mut *shadow_ptr.add(method);
                    if *sslot != last {
                        *sslot = last;
                    }
                }
                if changed {
                    *slot = cur;
                    if group != 0 {
                        *dirty |= 1u64 << (group.wrapping_sub(1) & 63);
                        if group == 2 {
                            *va_dirty |= 1u32 << (method.wrapping_sub(VA_START_METHOD) & 31);
                        }
                    }
                }
            }
        }

        // SAFETY: every method written lies in `SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END`,
        // strictly within `REGISTER_COUNT` and `BLOCK_SIZE`; `regs_ptr`, `shadow_ptr`, and
        // `packed_ptr` point to disjoint allocations; `index` is bounds-checked against `words_len`.
        unsafe {
            while index < words_len {
                let raw_word = *words.get_unchecked(index) as u32;
                if raw_word == 0 {
                    index += 1;
                    continue;
                }
                let header = CompressedMethod { method: raw_word };
                if header.method_subchannel() != 0 {
                    break;
                }
                let method = header.method_address() as usize;
                if header.sec_op() == SecOp::ImmdDataMethod {
                    if !(ENGINE_METHOD_START..ENGINE_METHOD_END).contains(&method) {
                        break;
                    }
                    let packed = *packed_ptr.add(method);
                    if (packed as u8) == 0 {
                        break;
                    }
                    if method >= SHADOW_TRACKED_START_METHOD {
                        write_plain_slot::<TRACK_SHADOW>(
                            regs_ptr,
                            shadow_ptr,
                            &mut dirty,
                            &mut local_va,
                            method,
                            header.immd_data(),
                            (packed >> 8) as u8,
                        );
                    } else {
                        // Writes below `SHADOW_TRACKED_START_METHOD` never touch shadow RAM.
                        write_plain_slot::<false>(
                            regs_ptr,
                            shadow_ptr,
                            &mut dirty,
                            &mut local_va,
                            method,
                            header.immd_data(),
                            (packed >> 8) as u8,
                        );
                    }
                    index += 1;
                    pkts += 1;
                    continue;
                }
                if !(SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END).contains(&method) {
                    break;
                }
                match header.sec_op() {
                    SecOp::IncMethod => {
                        let count = header.method_count() as usize;
                        if index + 1 + count > words_len {
                            break;
                        }
                        let packed0 = *packed_ptr.add(method);
                        let run_len = usize::from(packed0 as u8);
                        if run_len < count {
                            if run_len < 255 || method + count > ENGINE_METHOD_END {
                                break;
                            }
                            let mut pos = method + 255;
                            let end = method + count;
                            let mut ok = true;
                            while pos < end {
                                let step = usize::from(*packed_ptr.add(pos) as u8);
                                if step == 0 {
                                    ok = false;
                                    break;
                                }
                                pos += step;
                            }
                            if !ok {
                                break;
                            }
                        }
                        let src = words.as_ptr().add(index + 1);
                        if count == 1 {
                            write_plain_slot::<TRACK_SHADOW>(
                                regs_ptr,
                                shadow_ptr,
                                &mut dirty,
                                &mut local_va,
                                method,
                                *src,
                                (packed0 >> 8) as u8,
                            );
                        } else if count >= 4
                            && core::slice::from_raw_parts(regs_ptr.add(method), count)
                                == core::slice::from_raw_parts(src, count)
                        {
                            if TRACK_SHADOW {
                                let dst_shadow = shadow_ptr.add(method);
                                if core::slice::from_raw_parts(dst_shadow, count)
                                    != core::slice::from_raw_parts(src, count)
                                {
                                    core::ptr::copy_nonoverlapping(src, dst_shadow, count);
                                }
                            }
                        } else if TRACK_SHADOW && count > 4 {
                            let dst_shadow = shadow_ptr.add(method);
                            if core::slice::from_raw_parts(dst_shadow, count)
                                != core::slice::from_raw_parts(src, count)
                            {
                                core::ptr::copy_nonoverlapping(src, dst_shadow, count);
                            }
                            for i in 0..count {
                                let g = (*packed_ptr.add(method + i) >> 8) as u8;
                                write_plain_slot::<false>(
                                    regs_ptr,
                                    shadow_ptr,
                                    &mut dirty,
                                    &mut local_va,
                                    method + i,
                                    *src.add(i),
                                    g,
                                );
                            }
                        } else {
                            for i in 0..count {
                                let g = (*packed_ptr.add(method + i) >> 8) as u8;
                                write_plain_slot::<TRACK_SHADOW>(
                                    regs_ptr,
                                    shadow_ptr,
                                    &mut dirty,
                                    &mut local_va,
                                    method + i,
                                    *src.add(i),
                                    g,
                                );
                            }
                        }
                        index += 1 + count;
                        pkts += 1;
                    }
                    SecOp::NonIncMethod => {
                        let count = header.method_count() as usize;
                        if index + 1 + count > words_len {
                            break;
                        }
                        let packed = *packed_ptr.add(method);
                        if count != 0 && (packed as u8) == 0 {
                            break;
                        }
                        let group = (packed >> 8) as u8;
                        if count == 1 {
                            write_plain_slot::<TRACK_SHADOW>(
                                regs_ptr,
                                shadow_ptr,
                                &mut dirty,
                                &mut local_va,
                                method,
                                *words.get_unchecked(index + 1),
                                group,
                            );
                        } else if count > 1 {
                            write_plain_non_inc_slice::<TRACK_SHADOW>(
                                regs_ptr,
                                shadow_ptr,
                                &mut dirty,
                                &mut local_va,
                                method,
                                words.get_unchecked(index + 1..index + 1 + count),
                                group,
                            );
                        }
                        index += 1 + count;
                        pkts += 1;
                    }
                    SecOp::OneInc => {
                        let count = header.method_count() as usize;
                        let span = count.min(2);
                        if index + 1 + count > words_len {
                            break;
                        }
                        let packed0 = *packed_ptr.add(method);
                        if usize::from(packed0 as u8) < span {
                            break;
                        }
                        let group0 = (packed0 >> 8) as u8;
                        if span == 1 {
                            write_plain_slot::<TRACK_SHADOW>(
                                regs_ptr,
                                shadow_ptr,
                                &mut dirty,
                                &mut local_va,
                                method,
                                *words.get_unchecked(index + 1),
                                group0,
                            );
                        } else if span == 2 {
                            let group1 = (*packed_ptr.add(method + 1) >> 8) as u8;
                            write_plain_slot::<TRACK_SHADOW>(
                                regs_ptr,
                                shadow_ptr,
                                &mut dirty,
                                &mut local_va,
                                method,
                                *words.get_unchecked(index + 1),
                                group0,
                            );
                            if count == 2 {
                                write_plain_slot::<TRACK_SHADOW>(
                                    regs_ptr,
                                    shadow_ptr,
                                    &mut dirty,
                                    &mut local_va,
                                    method + 1,
                                    *words.get_unchecked(index + 2),
                                    group1,
                                );
                            } else {
                                write_plain_non_inc_slice::<TRACK_SHADOW>(
                                    regs_ptr,
                                    shadow_ptr,
                                    &mut dirty,
                                    &mut local_va,
                                    method + 1,
                                    words.get_unchecked(index + 2..index + 1 + count),
                                    group1,
                                );
                            }
                        }
                        index += 1 + count;
                        pkts += 1;
                    }
                    _ => break,
                }
            }
        }
        *local_dirty = dirty;
        *va_dirty = local_va;
        (index, pkts)
    }

    /// Writes a non-incrementing slice of values to a single plain register in
    /// `0..ENGINE_METHOD_END`.
    #[inline]
    fn write_plain_non_inc_direct(
        state: &mut DeviceStateWithShadow<ThreedClassState>,
        state_updater: &mut StateUpdater<R>,
        local_dirty: &mut u64,
        mode: SetMmeShadowRamControlMode,
        method: usize,
        data: &[i32],
    ) {
        if data.is_empty() {
            return;
        }
        debug_assert!(burst_method_end(method).is_some());
        let (regs_ptr, shadow_ptr, _) = state.window_pointers();
        // SAFETY: `method < ENGINE_METHOD_END == BLOCK_SIZE <= REGISTER_COUNT`.
        unsafe {
            let slot = &mut *regs_ptr.add(method);
            let mut cur = *slot;
            let mut changed = false;
            match mode {
                SetMmeShadowRamControlMode::MethodPassthrough => {
                    for &value in data {
                        if cur != value {
                            cur = value;
                            changed = true;
                        }
                    }
                }
                SetMmeShadowRamControlMode::MethodTrack
                | SetMmeShadowRamControlMode::MethodTrackWithFilter => {
                    for &value in data {
                        if cur != value {
                            cur = value;
                            changed = true;
                        }
                    }
                    if method >= SHADOW_TRACKED_START_METHOD {
                        *shadow_ptr.add(method) = *data.last().unwrap_or(&0);
                    }
                }
                SetMmeShadowRamControlMode::MethodReplay => {
                    if method >= SHADOW_TRACKED_START_METHOD {
                        let replayed = *shadow_ptr.add(method);
                        if cur != replayed {
                            cur = replayed;
                            changed = true;
                        }
                    } else {
                        for &value in data {
                            if cur != value {
                                cur = value;
                                changed = true;
                            }
                        }
                    }
                }
            }
            if changed {
                *slot = cur;
                let (groups_ptr, _) = state_updater.window_pointers();
                let g = *groups_ptr.add(method);
                *local_dirty |= u64::from(g != 0) << (g.wrapping_sub(1) & 63);
                if g == 2 {
                    const VA_START_METHOD: usize =
                        offset_of!(ThreedClassState, vertex_attrib_state) / 4;
                    let idx = method.wrapping_sub(VA_START_METHOD);
                    if idx < 32 {
                        state_updater.mark_va_dirty_mask(1u32 << idx);
                    }
                }
            }
        }
    }

    /// Commits accumulated dirty group bits into `state_updater`'s dirty mask.
    #[inline]
    fn flush_local_dirty(state_updater: &mut StateUpdater<R>, local_dirty: u64) {
        if local_dirty != 0 {
            let (_, dirty_mask_ptr) = state_updater.window_pointers();
            // SAFETY: `dirty_mask_ptr` points to the tracker's live `u64` mask.
            unsafe {
                *dirty_mask_ptr |= local_dirty;
            }
        }
    }

    /// Fast path for `UNIFORM_BUFFER_BIND_*` register writes, avoiding locking
    /// texture/shader/support-buffer deps on every UBO rebind.
    #[inline]
    pub fn try_write_ubo_bind_fast(
        &mut self,
        offset: i32,
        data: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) -> bool {
        let Ok(off) = usize::try_from(offset) else {
            return false;
        };
        if register_class(off) != CLASS_UBO_BIND {
            return false;
        }
        self.state.write(offset, data);
        let argument =
            if self.state.shadow_ram_control() == SetMmeShadowRamControlMode::MethodReplay {
                self.state.read(offset)
            } else {
                data
            };
        self.dispatch_ubo_bind(off, argument, memory_manager, buffer_manager, buffer_cache);
        true
    }

    /// Fast path for register writes that do not touch [`StateUpdaterDeps`] or
    /// [`GPFifoClass`] (~95% of Maxwell 3D register writes). Returns `true` if
    /// fully handled, or `false` (leaving the register untouched) when the
    /// caller must provide dependencies and invoke
    /// [`try_write_fast_with_deps`](Self::try_write_fast_with_deps) or
    /// [`Self::write`].
    #[inline]
    pub fn try_write_fast(&mut self, offset: i32, data: i32) -> bool {
        let Ok(off) = usize::try_from(offset) else {
            return true;
        };
        let class = register_class(off);
        if class & CLASS_ANY_EXTERNAL != 0 {
            return false;
        }
        if self.state.write_with_redundancy_check(offset, data) {
            self.state_updater.set_dirty(offset);
        }
        if class & CLASS_SIDE_EFFECT != 0 {
            self.run_side_effect(off);
        }
        true
    }

    /// Extended fast path for subchannel-0 writes that handles plain registers,
    /// self-contained side effects, `UNIFORM_BUFFER_BIND_*`, single-word
    /// `UNIFORM_BUFFER_UPDATE_DATA`, and Ampere root-table updates using lazily
    /// acquired [`PacketFastDeps`].
    ///
    /// Returns `true` if fully handled, or `false` (leaving the register
    /// untouched and without calling [`PacketFastDeps::get`]) when the write
    /// needs full [`StateUpdaterDeps`] (draws, clears, semaphores, syncpoints,
    /// inline I2M data).
    #[inline]
    pub fn try_write_fast_with_deps<D: PacketFastDeps>(
        &mut self,
        offset: i32,
        data: i32,
        fast_deps: &mut D,
    ) -> bool {
        let Ok(off) = usize::try_from(offset) else {
            return true;
        };
        match register_class(off) {
            CLASS_PLAIN => {
                if self.state.write_with_redundancy_check(offset, data) {
                    self.state_updater.set_dirty(offset);
                }
                true
            }
            CLASS_SIDE_EFFECT => {
                if self.state.write_with_redundancy_check(offset, data) {
                    self.state_updater.set_dirty(offset);
                }
                self.run_side_effect(off);
                true
            }
            CLASS_UBO_BIND => {
                self.state.write(offset, data);
                let argument = if self.state.shadow_ram_control()
                    == SetMmeShadowRamControlMode::MethodReplay
                {
                    self.state.read(offset)
                } else {
                    data
                };
                let (mm, bm, bc, _) = fast_deps.get();
                self.dispatch_ubo_bind(off, argument, mm, bm, bc);
                true
            }
            CLASS_UBO_UPDATE => {
                self.state.write(offset, data);
                let argument = if self.state.shadow_ram_control()
                    == SetMmeShadowRamControlMode::MethodReplay
                {
                    self.state.read(offset)
                } else {
                    data
                };
                let (mm, _, bc, _) = fast_deps.get();
                self.constant_buffer_update(argument, mm, bc);
                true
            }
            CLASS_ROOT_TABLE => {
                self.state.write(offset, data);
                let (_, _, _, sbu) = fast_deps.get();
                match off {
                    AMPERE_SET_ROOT_TABLE_SELECTOR => {
                        let argument = if self.state.shadow_ram_control()
                            == SetMmeShadowRamControlMode::MethodReplay
                        {
                            self.state.read(offset)
                        } else {
                            data
                        };
                        sbu.set_root_table_selector(argument as u32);
                    }
                    AMPERE_LOAD_ROOT_TABLE => {
                        // `0x0508` is a streaming push-constant FIFO port; pass
                        // raw `data` directly so `MethodReplay` shadow RAM
                        // cannot replay a stale word across multi-word uploads.
                        sbu.load_root_table_word(data as u32);
                    }
                    _ => unreachable!(),
                }
                true
            }
            _ => false,
        }
    }

    /// Runs the side effect of a [`CLASS_SIDE_EFFECT`] register whose value
    /// was just stored.
    fn run_side_effect(&mut self, off: usize) {
        let offset = off as i32;
        match off {
            LAUNCH_DMA => {
                let argument = self.state.read(offset);
                self.launch_dma(argument);
            }
            BLEND_ENABLE_COMMON => {
                let argument = self.state.read(offset);
                let mut changed = false;
                self.state
                    .write_increasing(BLEND_ENABLE_BASE as i32, &[argument; 8], |_| {
                        changed = true;
                    });
                if changed {
                    self.state_updater
                        .force_dirty(crate::engine::threed::state_updater::BLEND_STATE_INDEX);
                }
            }
            WAIT_FOR_IDLE => {
                self.context.note_guest_barrier(GuestBarrier::WaitForIdle);
                self.invalidate_shader_data_cache();
            }
            INVALIDATE_SHADER_CACHES => {
                // `InvalidateShaderCaches` waits for the GPU to be idle as well.
                self.context
                    .note_guest_barrier(GuestBarrier::CacheInvalidate);
                let argument = self.state.read(offset);
                if argument & INVALIDATE_DATA_OR_CONSTANT != 0 {
                    self.invalidate_shader_data_cache();
                }
            }
            THREED_INVALIDATE_SHADER_CACHES_NO_WFI | INVALIDATE_SHADER_CACHES_NO_WFI => {
                let argument = self.state.read(offset);
                if argument as u32 & INVALIDATE_GLOBAL_DATA != 0 {
                    self.context
                        .note_guest_barrier(GuestBarrier::CacheInvalidate);
                }
                if argument & INVALIDATE_DATA_OR_CONSTANT != 0 {
                    self.invalidate_shader_data_cache();
                }
            }
            INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI | INVALIDATE_TEXTURE_DATA_CACHE => {
                // Raw reads go through the same cache as texture data.
                self.context
                    .note_guest_barrier(GuestBarrier::CacheInvalidate);
            }
            INVALIDATE_SAMPLER_CACHE => self.invalidate_sampler_cache_no_wfi(),
            INVALIDATE_TEXTURE_HEADER_CACHE => self.invalidate_texture_header_cache_no_wfi(),
            TEXTURE_BARRIER => self.texture_barrier(),
            LOAD_BLEND_UCODE_START => {
                let argument = self.state.read(offset);
                self.blend_manager.load_blend_ucode_start(argument);
            }
            LOAD_BLEND_UCODE_INSTRUCTION => {
                let argument = self.state.read(offset);
                self.blend_manager.load_blend_ucode_instruction(argument);
            }
            TEXTURE_BARRIER_TILED => self.texture_barrier_tiled(),
            VB_ELEMENT_U8 => {
                let argument = self.state.read(offset);
                self.draw_state
                    .ib_streamer
                    .vb_element_u8(self.context.renderer(), argument);
            }
            VB_ELEMENT_U16 => {
                let argument = self.state.read(offset);
                self.draw_state
                    .ib_streamer
                    .vb_element_u16(self.context.renderer(), argument);
            }
            VB_ELEMENT_U32 => {
                let argument = self.state.read(offset);
                self.draw_state
                    .ib_streamer
                    .vb_element_u32(self.context.renderer(), argument);
            }
            RESET_COUNTER => {
                let argument = self.state.read(offset);
                self.reset_counter_deferred(argument);
            }
            // C# `DrawManager.SetIndexBufferCount`: the next draw is indexed.
            INDEX_BUFFER_COUNT => self.draw_state.draw_indexed = true,
            SET_FALCON_04 => self.set_falcon04(),
            _ => {}
        }
    }

    /// Applies the leading subchannel-0 packets of `words` that only write
    /// registers [`try_write_fast`](Self::try_write_fast) can handle, and
    /// returns the number of words consumed.
    ///
    /// `words` must start at a packet header. Stops in front of the first
    /// packet that is incomplete, targets another subchannel, leaves the engine
    /// register range, or writes a register needing [`StateUpdaterDeps`]; such
    /// a packet is left entirely unapplied. Register writes happen in stream
    /// order, exactly as if each word had been dispatched individually.
    pub fn write_packets(&mut self, words: &[i32]) -> usize {
        let shadow_mode = self.state.shadow_ram_control();
        let mut local_dirty = 0u64;
        let mut index = 0;
        while let Some(&header) = words.get(index) {
            let header = CompressedMethod {
                method: header as u32,
            };
            let method = header.method_address() as usize;
            if header.method_subchannel() != 0
                || !(ENGINE_METHOD_START..ENGINE_METHOD_END).contains(&method)
            {
                break;
            }

            if header.sec_op() == SecOp::ImmdDataMethod {
                let class = REGISTER_CLASS[method];
                if class == CLASS_PLAIN {
                    Self::write_plain_one_direct(
                        &mut self.state,
                        &mut self.state_updater,
                        &mut local_dirty,
                        shadow_mode,
                        method,
                        header.immd_data(),
                    );
                } else if class == CLASS_SIDE_EFFECT {
                    Self::write_plain_one_direct(
                        &mut self.state,
                        &mut self.state_updater,
                        &mut local_dirty,
                        shadow_mode,
                        method,
                        header.immd_data(),
                    );
                    self.run_side_effect(method * 4);
                } else {
                    break;
                }
                index += 1;
                continue;
            }

            let count = header.method_count() as usize;
            // Number of distinct registers the packet touches.
            let span = match header.sec_op() {
                SecOp::IncMethod => count,
                SecOp::NonIncMethod => count.min(1),
                SecOp::OneInc => count.min(2),
                _ => break,
            };
            if method + span > ENGINE_METHOD_END {
                break;
            }
            let Some(data) = words.get(index + 1..index + 1 + count) else {
                break;
            };
            let class = if span == 1 {
                REGISTER_CLASS[method]
            } else {
                REGISTER_CLASS[method..method + span]
                    .iter()
                    .fold(CLASS_PLAIN, |all, &class| all | class)
            };
            if class & CLASS_ANY_EXTERNAL != 0 {
                break;
            }

            if class == CLASS_PLAIN {
                match header.sec_op() {
                    SecOp::IncMethod => {
                        Self::write_plain_inc_direct(
                            &mut self.state,
                            &mut self.state_updater,
                            &mut local_dirty,
                            shadow_mode,
                            method,
                            data,
                        );
                    }
                    SecOp::NonIncMethod => {
                        Self::write_plain_non_inc_direct(
                            &mut self.state,
                            &mut self.state_updater,
                            &mut local_dirty,
                            shadow_mode,
                            method,
                            data,
                        );
                    }
                    SecOp::OneInc => {
                        if let Some((&first, rest)) = data.split_first() {
                            Self::write_plain_one_direct(
                                &mut self.state,
                                &mut self.state_updater,
                                &mut local_dirty,
                                shadow_mode,
                                method,
                                first,
                            );
                            Self::write_plain_non_inc_direct(
                                &mut self.state,
                                &mut self.state_updater,
                                &mut local_dirty,
                                shadow_mode,
                                method + 1,
                                rest,
                            );
                        }
                    }
                    _ => unreachable!(),
                }
            } else {
                for (i, &value) in data.iter().enumerate() {
                    let register = method + i.min(span - 1);
                    let handled = self.try_write_fast(register as i32 * 4, value);
                    debug_assert!(handled, "burst was classified as not needing deps");
                }
            }
            index += 1 + count;
        }
        Self::flush_local_dirty(&mut self.state_updater, local_dirty);
        index
    }

    /// Applies the leading subchannel-0 packets of `words` that write plain,
    /// self-contained side-effect, `UNIFORM_BUFFER_BIND_*`,
    /// `UNIFORM_BUFFER_UPDATE_DATA`, or Ampere root-table registers, or that
    /// draw, clear, or report a semaphore if `fast_deps` lends what that needs.
    ///
    /// `words` must start at a packet header. Stops in front of the first
    /// packet that is incomplete, targets another subchannel, leaves the engine
    /// register range, or writes any other register needing full
    /// [`StateUpdaterDeps`] (syncpoints, inline I2M data); such a packet is left
    /// entirely unapplied. Also stops behind a semaphore release that lets a
    /// blocked channel go on, which has to see it before it is overwritten.
    ///
    /// `fast_deps` is only queried when one of the packets needs it, so
    /// plain/side-effect bursts avoid touching buffer or shared caches.
    /// `fifo_class` is for draws, like in [`Self::write`]. When `ubo_ns` is
    /// `Some`, elapsed nanoseconds spent in
    /// bulk inline UBO updates (`constant_buffer_update_bulk`) are accumulated
    /// into it so callers can preserve separate `gpu_ubo` vs `gpu_sub0`
    /// profiling totals.
    pub fn write_packets_with_deps<D: PacketDeps<R>>(
        &mut self,
        words: &[i32],
        fast_deps: &mut D,
        fifo_class: Option<&mut GPFifoClass>,
        ubo_ns: Option<&mut u64>,
    ) -> PacketBurst {
        self.write_packets_with_deps_va(u64::MAX, words, fast_deps, fifo_class, true, ubo_ns)
    }

    /// Like [`Self::write_packets_with_deps`], also supplying `base_gpu_va`
    /// (the GPU virtual address of `words[0]`) so indirect draw HLE macros and
    /// prepared non-HLE macros can run inline inside the burst with exact
    /// parameter addresses.
    pub fn write_packets_with_deps_va<D: PacketDeps<R>>(
        &mut self,
        base_gpu_va: u64,
        words: &[i32],
        fast_deps: &mut D,
        fifo_class: Option<&mut GPFifoClass>,
        allow_inline_macros: bool,
        ubo_ns: Option<&mut u64>,
    ) -> PacketBurst {
        let res = self.write_packets_with_deps_core(
            base_gpu_va,
            Some(words),
            0,
            fast_deps,
            fifo_class,
            allow_inline_macros,
            ubo_ns,
            None,
        );
        PacketBurst {
            consumed: res.consumed,
            released: res.released,
        }
    }

    /// Multi-entry variant of [`Self::write_packets_with_deps_va`] that streams
    /// continuously across consecutive pushbuffer entries from `feed` (and
    /// stitches split `OneInc` indirect-draw HLE macros inline across entry
    /// boundaries) without exiting the 3D engine burst loop.
    pub fn write_packets_with_deps_feed<D: PacketDeps<R>>(
        &mut self,
        start_idx: usize,
        fast_deps: &mut D,
        fifo_class: Option<&mut GPFifoClass>,
        allow_inline_macros: bool,
        ubo_ns: Option<&mut u64>,
        feed: &mut dyn FifoEntryFeed,
    ) -> MultiEntryBurst {
        self.write_packets_with_deps_core(
            u64::MAX,
            None,
            start_idx,
            fast_deps,
            fifo_class,
            allow_inline_macros,
            ubo_ns,
            Some(feed),
        )
    }

    /// Shared fast executor for 5-word split `DrawElementsIndirect` (used by
    /// both `EntryAction::FusedDrawElementsIndirect5` and
    /// `PendingSplit::RestArgs { DrawElementsIndirect, rem: 5 }`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn execute_split_draw_elements_indirect_5<D: PacketDeps<R>>(
        &mut self,
        fast_deps: &mut D,
        fc: &mut GPFifoClass,
        macro_index: usize,
        arg0_va: u64,
        arg0: i32,
        ind_va: u64,
        ind_words: [i32; 5],
        local_dirty: &mut u64,
        pb_gens_dirty: &mut bool,
        active_ubo_mru: &mut ActiveHotUboMru,
        active_ubo_gens: &mut (u64, u64, u64, u64),
        diag: bool,
        hle_sample: &mut u32,
    ) {
        let mut ran_mme_fallback = false;
        let mut ran_draw = false;
        let sample = diag && {
            let n = *hle_sample;
            *hle_sample = n.wrapping_add(1);
            (n & 63) == 0
        };
        let hle_t0 = sample.then(std::time::Instant::now);
        let [
            count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
        ] = ind_words;
        if let Some(mut deps) = fast_deps.full() {
            Self::flush_local_dirty(&mut self.state_updater, core::mem::take(local_dirty));
            let topology = match arg0 & 0xFFFF {
                0 => PrimitiveTopology::Points,
                1 => PrimitiveTopology::Lines,
                2 => PrimitiveTopology::LineLoop,
                3 => PrimitiveTopology::LineStrip,
                5 => PrimitiveTopology::TriangleStrip,
                6 => PrimitiveTopology::TriangleFan,
                7 => PrimitiveTopology::Quads,
                8 => PrimitiveTopology::QuadStrip,
                9 => PrimitiveTopology::Polygon,
                10 => PrimitiveTopology::LinesAdjacency,
                11 => PrimitiveTopology::LineStripAdjacency,
                12 => PrimitiveTopology::TrianglesAdjacency,
                13 => PrimitiveTopology::TriangleStripAdjacency,
                14 => PrimitiveTopology::Patches,
                _ => PrimitiveTopology::Triangles,
            };
            let skip_draw = if self.is_ampere() {
                instance_count == 0
            } else {
                (self.read(0xD1B * 4) & instance_count) == 0
            };
            const IND_SIZE: u64 = 20;
            let gpu_va = ind_va;
            if gpu_va == u64::MAX {
                if !skip_draw {
                    self.draw(
                        topology,
                        count,
                        instance_count,
                        first_index,
                        first_vertex,
                        first_instance,
                        true,
                        None,
                        &mut deps,
                    );
                    ran_draw = true;
                }
            } else {
                let t_ind = crate::engine::threed::state_updater::draw_diag::sample_start(
                    crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                );
                let in_page = (gpu_va & 0xFFF) + IND_SIZE <= 0x1000;
                let probe = if in_page {
                    self.probe_indirect_page(
                        gpu_va,
                        IND_SIZE,
                        deps.memory_manager,
                        deps.buffer_cache,
                    )
                } else {
                    IndirectPageProbe::Miss
                };
                if matches!(probe, IndirectPageProbe::Clean) {
                    crate::engine::threed::state_updater::draw_diag::sample_end(
                        crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                        t_ind,
                    );
                    if !skip_draw {
                        self.draw(
                            topology,
                            count,
                            instance_count,
                            first_index,
                            first_vertex,
                            first_instance,
                            true,
                            None,
                            &mut deps,
                        );
                        ran_draw = true;
                    }
                } else {
                    let (contig_pa, known_mod) = match probe {
                        IndirectPageProbe::KnownModified { pa } => (Some(pa), true),
                        IndirectPageProbe::Unknown { pa } => (Some(pa), false),
                        IndirectPageProbe::Miss | IndirectPageProbe::Clean => {
                            let pa_start =
                                self.translate_indirect_cached(deps.memory_manager, gpu_va);
                            let cpa = if pa_start == crate::memory::PTE_UNMAPPED {
                                None
                            } else if in_page {
                                Some(pa_start)
                            } else {
                                let pa_last = self.translate_indirect_cached(
                                    deps.memory_manager,
                                    gpu_va.wrapping_add(IND_SIZE - 1),
                                );
                                (pa_last != crate::memory::PTE_UNMAPPED
                                    && pa_last == pa_start.wrapping_add(IND_SIZE - 1))
                                .then_some(pa_start)
                            };
                            (cpa, false)
                        }
                    };
                    if let Some(address) = contig_pa {
                        let resolved = deps
                            .buffer_cache
                            .resolve_modified_indirect_buffer(address, IND_SIZE);
                        if in_page && !known_mod {
                            if resolved.is_some() {
                                self.note_indirect_page_modified(
                                    gpu_va,
                                    address,
                                    deps.memory_manager,
                                );
                            } else {
                                self.note_indirect_page_clean(
                                    gpu_va,
                                    address,
                                    deps.memory_manager,
                                    deps.buffer_cache,
                                );
                            }
                        }
                        crate::engine::threed::state_updater::draw_diag::sample_end(
                            crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                            t_ind,
                        );
                        if let Some(resolved) = resolved {
                            let index_count = first_index.wrapping_add(count);
                            let indirect_range =
                                ryujinx_memory::range::MultiRange::single(address, IND_SIZE);
                            let param_range = ryujinx_memory::range::MultiRange::single(
                                crate::memory::PTE_UNMAPPED,
                                0,
                            );
                            self.draw_indirect_resolved(
                                topology,
                                &indirect_range,
                                &param_range,
                                1,
                                IND_SIZE as i32,
                                index_count,
                                IndirectDrawType::DRAW_INDEXED_INDIRECT,
                                Some(resolved),
                                None,
                                &mut deps,
                            );
                            ran_draw = true;
                        } else if !skip_draw {
                            self.draw(
                                topology,
                                count,
                                instance_count,
                                first_index,
                                first_vertex,
                                first_instance,
                                true,
                                None,
                                &mut deps,
                            );
                            ran_draw = true;
                        }
                    } else {
                        crate::engine::threed::state_updater::draw_diag::sample_end(
                            crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                            t_ind,
                        );
                        let mut args = crate::engine::mme::macro_hle::MacroArgs::from_slice(
                            &ind_words, gpu_va,
                        );
                        let shared = fc.mme2_shared_mut();
                        crate::engine::mme::macro_hle::execute_with_mme2_args(
                            MacroHleFunctionName::DrawElementsIndirect,
                            FifoWord::new(arg0_va, arg0),
                            &mut args,
                            self,
                            &mut deps,
                            shared,
                        );
                        ran_mme_fallback = true;
                    }
                }
            }
            if self.has_deferred_draws() {
                self.perform_deferred_draws(&mut deps);
                ran_draw = true;
            }
            if (ran_draw || ran_mme_fallback)
                && !*pb_gens_dirty
                && self.pb_burst_cache.needs_dirty_after_op(
                    deps.buffer_cache.structure_generation(),
                    deps.texture_cache.generation(),
                    deps.buffer_cache.gpu_mod_generation(),
                    deps.buffer_cache.removal_generation(),
                )
            {
                *pb_gens_dirty = true;
            }
        } else {
            *pb_gens_dirty = true;
        }
        if ran_mme_fallback
            || (ran_draw
                && !active_ubo_mru.is_all_empty()
                && !active_ubo_mru.check_unmodified_after_op(&self.cb_updater))
        {
            active_ubo_mru.clear();
            active_ubo_gens.0 = u64::MAX;
        } else if !active_ubo_mru.is_all_empty()
            && self.cb_updater.active_page_flush_gen() != active_ubo_gens.3
        {
            active_ubo_mru.invalidate_all_pending_slots();
        }
        if sample {
            let sampled_ns = hle_t0.map_or(0, |t| {
                sub0_outlier_diag::scale_and_track_hle(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                )
            });
            sub0_diag::record_inline_hle_fn_weighted(
                MacroHleFunctionName::DrawElementsIndirect,
                64,
                sampled_ns,
            );
            sub0_diag::record_in_sub0_split_weighted(64, sampled_ns);
            fc.record_inline_hle_diag_weighted(macro_index, 64, 5);
        }
    }

    /// Shared fast executor for 4-word split `DrawArraysIndirect` /
    /// `AmpereDrawArraysIndirect` (used by both
    /// `EntryAction::FusedDrawArraysIndirect4` and
    /// `PendingSplit::RestArgs { DrawArraysIndirect | AmpereDrawArraysIndirect, rem: 4 }`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn execute_split_draw_arrays_indirect_4<D: PacketDeps<R>>(
        &mut self,
        fast_deps: &mut D,
        fc: &mut GPFifoClass,
        hle_fn: MacroHleFunctionName,
        macro_index: usize,
        arg0_va: u64,
        arg0: i32,
        ind_va: u64,
        ind_words: [i32; 4],
        local_dirty: &mut u64,
        pb_gens_dirty: &mut bool,
        active_ubo_mru: &mut ActiveHotUboMru,
        active_ubo_gens: &mut (u64, u64, u64, u64),
        diag: bool,
        hle_sample: &mut u32,
    ) {
        let mut ran_mme_fallback = false;
        let mut ran_draw = false;
        let sample = diag && {
            let n = *hle_sample;
            *hle_sample = n.wrapping_add(1);
            (n & 63) == 0
        };
        let hle_t0 = sample.then(std::time::Instant::now);
        let [count, instance_count, first_vertex, first_instance] = ind_words;
        if let Some(mut deps) = fast_deps.full() {
            Self::flush_local_dirty(&mut self.state_updater, core::mem::take(local_dirty));
            let topology = match arg0 & 0xFFFF {
                0 => PrimitiveTopology::Points,
                1 => PrimitiveTopology::Lines,
                2 => PrimitiveTopology::LineLoop,
                3 => PrimitiveTopology::LineStrip,
                5 => PrimitiveTopology::TriangleStrip,
                6 => PrimitiveTopology::TriangleFan,
                7 => PrimitiveTopology::Quads,
                8 => PrimitiveTopology::QuadStrip,
                9 => PrimitiveTopology::Polygon,
                10 => PrimitiveTopology::LinesAdjacency,
                11 => PrimitiveTopology::LineStripAdjacency,
                12 => PrimitiveTopology::TrianglesAdjacency,
                13 => PrimitiveTopology::TriangleStripAdjacency,
                14 => PrimitiveTopology::Patches,
                _ => PrimitiveTopology::Triangles,
            };
            let skip_draw = if self.is_ampere() {
                instance_count == 0
            } else {
                (self.read(0xD1B * 4) & instance_count) == 0
            };
            let is_native_topology = !matches!(
                topology,
                PrimitiveTopology::LineLoop
                    | PrimitiveTopology::Quads
                    | PrimitiveTopology::QuadStrip
                    | PrimitiveTopology::Polygon
            );
            let supports_gpu_indirect = is_native_topology
                && self.draw_state.vertex_as_compute.is_none()
                && self.draw_state.ampere_mesh.is_none();
            const IND_SIZE: u64 = 16;
            let gpu_va = ind_va;
            if gpu_va == u64::MAX {
                if !skip_draw {
                    self.draw(
                        topology,
                        count,
                        instance_count,
                        0,
                        first_vertex,
                        first_instance,
                        false,
                        None,
                        &mut deps,
                    );
                    ran_draw = true;
                }
            } else {
                let t_ind = crate::engine::threed::state_updater::draw_diag::sample_start(
                    crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                );
                let in_page = (gpu_va & 0xFFF) + IND_SIZE <= 0x1000;
                let probe = if in_page {
                    self.probe_indirect_page(
                        gpu_va,
                        IND_SIZE,
                        deps.memory_manager,
                        deps.buffer_cache,
                    )
                } else {
                    IndirectPageProbe::Miss
                };
                if matches!(probe, IndirectPageProbe::Clean) {
                    crate::engine::threed::state_updater::draw_diag::sample_end(
                        crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                        t_ind,
                    );
                    if !skip_draw {
                        self.draw(
                            topology,
                            count,
                            instance_count,
                            0,
                            first_vertex,
                            first_instance,
                            false,
                            None,
                            &mut deps,
                        );
                        ran_draw = true;
                    }
                } else {
                    let (contig_pa, known_mod) = match probe {
                        IndirectPageProbe::KnownModified { pa } => (Some(pa), true),
                        IndirectPageProbe::Unknown { pa } => (Some(pa), false),
                        IndirectPageProbe::Miss | IndirectPageProbe::Clean => {
                            let pa_start =
                                self.translate_indirect_cached(deps.memory_manager, gpu_va);
                            let cpa = if pa_start == crate::memory::PTE_UNMAPPED {
                                None
                            } else if in_page {
                                Some(pa_start)
                            } else {
                                let pa_last = self.translate_indirect_cached(
                                    deps.memory_manager,
                                    gpu_va.wrapping_add(IND_SIZE - 1),
                                );
                                (pa_last != crate::memory::PTE_UNMAPPED
                                    && pa_last == pa_start.wrapping_add(IND_SIZE - 1))
                                .then_some(pa_start)
                            };
                            (cpa, false)
                        }
                    };
                    if let Some(address) = contig_pa {
                        if supports_gpu_indirect {
                            let resolved = deps
                                .buffer_cache
                                .resolve_modified_indirect_buffer(address, IND_SIZE);
                            if in_page && !known_mod {
                                if resolved.is_some() {
                                    self.note_indirect_page_modified(
                                        gpu_va,
                                        address,
                                        deps.memory_manager,
                                    );
                                } else {
                                    self.note_indirect_page_clean(
                                        gpu_va,
                                        address,
                                        deps.memory_manager,
                                        deps.buffer_cache,
                                    );
                                }
                            }
                            crate::engine::threed::state_updater::draw_diag::sample_end(
                                crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                                t_ind,
                            );
                            if let Some(resolved) = resolved {
                                let indirect_range =
                                    ryujinx_memory::range::MultiRange::single(address, IND_SIZE);
                                let param_range = ryujinx_memory::range::MultiRange::single(
                                    crate::memory::PTE_UNMAPPED,
                                    0,
                                );
                                self.draw_indirect_resolved(
                                    topology,
                                    &indirect_range,
                                    &param_range,
                                    1,
                                    IND_SIZE as i32,
                                    0,
                                    IndirectDrawType::DRAW_INDIRECT,
                                    Some(resolved),
                                    None,
                                    &mut deps,
                                );
                                ran_draw = true;
                            } else if !skip_draw {
                                self.draw(
                                    topology,
                                    count,
                                    instance_count,
                                    0,
                                    first_vertex,
                                    first_instance,
                                    false,
                                    None,
                                    &mut deps,
                                );
                                ran_draw = true;
                            }
                        } else {
                            let is_mod = deps.buffer_cache.may_range_be_modified(address, IND_SIZE);
                            if in_page && !known_mod {
                                if is_mod {
                                    self.note_indirect_page_modified(
                                        gpu_va,
                                        address,
                                        deps.memory_manager,
                                    );
                                } else {
                                    self.note_indirect_page_clean(
                                        gpu_va,
                                        address,
                                        deps.memory_manager,
                                        deps.buffer_cache,
                                    );
                                }
                            }
                            crate::engine::threed::state_updater::draw_diag::sample_end(
                                crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                                t_ind,
                            );
                            if is_mod {
                                let mut args = crate::engine::mme::macro_hle::MacroArgs::from_slice(
                                    &ind_words, gpu_va,
                                );
                                let shared = fc.mme2_shared_mut();
                                crate::engine::mme::macro_hle::execute_with_mme2_args(
                                    hle_fn,
                                    FifoWord::new(arg0_va, arg0),
                                    &mut args,
                                    self,
                                    &mut deps,
                                    shared,
                                );
                                ran_mme_fallback = true;
                            } else if !skip_draw {
                                self.draw(
                                    topology,
                                    count,
                                    instance_count,
                                    0,
                                    first_vertex,
                                    first_instance,
                                    false,
                                    None,
                                    &mut deps,
                                );
                                ran_draw = true;
                            }
                        }
                    } else {
                        crate::engine::threed::state_updater::draw_diag::sample_end(
                            crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                            t_ind,
                        );
                        let mut args = crate::engine::mme::macro_hle::MacroArgs::from_slice(
                            &ind_words, gpu_va,
                        );
                        let shared = fc.mme2_shared_mut();
                        crate::engine::mme::macro_hle::execute_with_mme2_args(
                            hle_fn,
                            FifoWord::new(arg0_va, arg0),
                            &mut args,
                            self,
                            &mut deps,
                            shared,
                        );
                        ran_mme_fallback = true;
                    }
                }
            }
            if self.has_deferred_draws() {
                self.perform_deferred_draws(&mut deps);
                ran_draw = true;
            }
            if (ran_draw || ran_mme_fallback)
                && !*pb_gens_dirty
                && self.pb_burst_cache.needs_dirty_after_op(
                    deps.buffer_cache.structure_generation(),
                    deps.texture_cache.generation(),
                    deps.buffer_cache.gpu_mod_generation(),
                    deps.buffer_cache.removal_generation(),
                )
            {
                *pb_gens_dirty = true;
            }
        } else {
            *pb_gens_dirty = true;
        }
        if ran_mme_fallback
            || (ran_draw
                && !active_ubo_mru.is_all_empty()
                && !active_ubo_mru.check_unmodified_after_op(&self.cb_updater))
        {
            active_ubo_mru.clear();
            active_ubo_gens.0 = u64::MAX;
        } else if !active_ubo_mru.is_all_empty()
            && self.cb_updater.active_page_flush_gen() != active_ubo_gens.3
        {
            active_ubo_mru.invalidate_all_pending_slots();
        }
        if sample {
            let sampled_ns = hle_t0.map_or(0, |t| {
                sub0_outlier_diag::scale_and_track_hle(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                )
            });
            sub0_diag::record_inline_hle_fn_weighted(hle_fn, 64, sampled_ns);
            sub0_diag::record_in_sub0_split_weighted(64, sampled_ns);
            fc.record_inline_hle_diag_weighted(macro_index, 64, 4);
        }
    }

    /// Shared fast executor for 2-word split `AmpereDrawMeshTasksIndirect`
    /// (used by both `EntryAction::FusedAmpereDrawMeshTasksIndirect2` and
    /// `PendingSplit::AllArgs { AmpereDrawMeshTasksIndirect, count: 2 }`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn execute_split_ampere_draw_mesh_tasks_indirect_2<D: PacketDeps<R>>(
        &mut self,
        fast_deps: &mut D,
        fc: &mut GPFifoClass,
        macro_index: usize,
        ind_va: u64,
        ind_words: [i32; 2],
        local_dirty: &mut u64,
        pb_gens_dirty: &mut bool,
        active_ubo_mru: &mut ActiveHotUboMru,
        active_ubo_gens: &mut (u64, u64, u64, u64),
        diag: bool,
        hle_sample: &mut u32,
    ) {
        let mut ran_mme_fallback = false;
        let mut ran_draw = false;
        let sample = diag && {
            let n = *hle_sample;
            *hle_sample = n.wrapping_add(1);
            (n & 63) == 0
        };
        let hle_t0 = sample.then(std::time::Instant::now);
        let [count, first] = ind_words;
        if let Some(mut deps) = fast_deps.full() {
            Self::flush_local_dirty(&mut self.state_updater, core::mem::take(local_dirty));
            const IND_SIZE: u64 = 8;
            let gpu_va = ind_va;
            let run_direct = if gpu_va == u64::MAX {
                true
            } else {
                let t_ind = crate::engine::threed::state_updater::draw_diag::sample_start(
                    crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                );
                let in_page = (gpu_va & 0xFFF) + IND_SIZE <= 0x1000;
                let probe = if in_page {
                    self.probe_indirect_page(
                        gpu_va,
                        IND_SIZE,
                        deps.memory_manager,
                        deps.buffer_cache,
                    )
                } else {
                    IndirectPageProbe::Miss
                };
                if matches!(probe, IndirectPageProbe::Clean) {
                    crate::engine::threed::state_updater::draw_diag::sample_end(
                        crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                        t_ind,
                    );
                    true
                } else {
                    let (contig_pa, known_mod) = match probe {
                        IndirectPageProbe::KnownModified { pa } => (Some(pa), true),
                        IndirectPageProbe::Unknown { pa } => (Some(pa), false),
                        IndirectPageProbe::Miss | IndirectPageProbe::Clean => {
                            let pa_start =
                                self.translate_indirect_cached(deps.memory_manager, gpu_va);
                            let cpa = if pa_start == crate::memory::PTE_UNMAPPED {
                                None
                            } else if in_page {
                                Some(pa_start)
                            } else {
                                let pa_last = self.translate_indirect_cached(
                                    deps.memory_manager,
                                    gpu_va.wrapping_add(IND_SIZE - 1),
                                );
                                (pa_last != crate::memory::PTE_UNMAPPED
                                    && pa_last == pa_start.wrapping_add(IND_SIZE - 1))
                                .then_some(pa_start)
                            };
                            (cpa, false)
                        }
                    };
                    if let Some(address) = contig_pa {
                        let is_mod = deps.buffer_cache.may_range_be_modified(address, IND_SIZE);
                        if in_page && !known_mod {
                            if is_mod {
                                self.note_indirect_page_modified(
                                    gpu_va,
                                    address,
                                    deps.memory_manager,
                                );
                            } else {
                                self.note_indirect_page_clean(
                                    gpu_va,
                                    address,
                                    deps.memory_manager,
                                    deps.buffer_cache,
                                );
                            }
                        }
                        crate::engine::threed::state_updater::draw_diag::sample_end(
                            crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                            t_ind,
                        );
                        if !is_mod {
                            true
                        } else if self.is_mesh_shader_enabled() {
                            let commands =
                                ryujinx_memory::range::MultiRange::single(address, IND_SIZE);
                            deps.buffer_cache.create_buffer_from_range(
                                &commands,
                                crate::memory::BufferStage::Indirect,
                            );
                            self.perform_deferred_draws(&mut deps);
                            let param_range = ryujinx_memory::range::MultiRange::single(
                                crate::memory::PTE_UNMAPPED,
                                0,
                            );
                            self.draw_indirect(
                                PrimitiveTopology::Points,
                                &commands,
                                &param_range,
                                1,
                                IND_SIZE as i32,
                                0,
                                IndirectDrawType::DRAW_INDIRECT,
                                None,
                                &mut deps,
                            );
                            ran_draw = true;
                            false
                        } else {
                            let rest = [first];
                            let mut args = crate::engine::mme::macro_hle::MacroArgs::from_slice(
                                &rest,
                                gpu_va.wrapping_add(4),
                            );
                            let shared = fc.mme2_shared_mut();
                            crate::engine::mme::macro_hle::execute_with_mme2_args(
                                MacroHleFunctionName::AmpereDrawMeshTasksIndirect,
                                FifoWord::new(gpu_va, count),
                                &mut args,
                                self,
                                &mut deps,
                                shared,
                            );
                            ran_mme_fallback = true;
                            false
                        }
                    } else {
                        crate::engine::threed::state_updater::draw_diag::sample_end(
                            crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                            t_ind,
                        );
                        let rest = [first];
                        let mut args = crate::engine::mme::macro_hle::MacroArgs::from_slice(
                            &rest,
                            gpu_va.wrapping_add(4),
                        );
                        let shared = fc.mme2_shared_mut();
                        crate::engine::mme::macro_hle::execute_with_mme2_args(
                            MacroHleFunctionName::AmpereDrawMeshTasksIndirect,
                            FifoWord::new(gpu_va, count),
                            &mut args,
                            self,
                            &mut deps,
                            shared,
                        );
                        ran_mme_fallback = true;
                        false
                    }
                }
            };
            if run_direct {
                self.write_full_deps(0x1618, 0, None, &mut deps);
                self.write_plain_fast(0x0D74, first);
                self.write_plain_fast(0x0D78, count);
                self.write_full_deps(0x1614, 0, None, &mut deps);
                ran_draw = true;
            }
            if self.has_deferred_draws() {
                self.perform_deferred_draws(&mut deps);
                ran_draw = true;
            }
            if (ran_draw || ran_mme_fallback)
                && !*pb_gens_dirty
                && self.pb_burst_cache.needs_dirty_after_op(
                    deps.buffer_cache.structure_generation(),
                    deps.texture_cache.generation(),
                    deps.buffer_cache.gpu_mod_generation(),
                    deps.buffer_cache.removal_generation(),
                )
            {
                *pb_gens_dirty = true;
            }
        } else {
            *pb_gens_dirty = true;
        }
        if ran_mme_fallback
            || (ran_draw
                && !active_ubo_mru.is_all_empty()
                && !active_ubo_mru.check_unmodified_after_op(&self.cb_updater))
        {
            active_ubo_mru.clear();
            active_ubo_gens.0 = u64::MAX;
        } else if !active_ubo_mru.is_all_empty()
            && self.cb_updater.active_page_flush_gen() != active_ubo_gens.3
        {
            active_ubo_mru.invalidate_all_pending_slots();
        }
        if sample {
            let sampled_ns = hle_t0.map_or(0, |t| {
                sub0_outlier_diag::scale_and_track_hle(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                )
            });
            sub0_diag::record_inline_hle_fn_weighted(
                MacroHleFunctionName::AmpereDrawMeshTasksIndirect,
                64,
                sampled_ns,
            );
            sub0_diag::record_in_sub0_split_weighted(64, sampled_ns);
            fc.record_inline_hle_diag_weighted(macro_index, 64, 1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_packets_with_deps_core<D: PacketDeps<R>>(
        &mut self,
        initial_base_gpu_va: u64,
        initial_words: Option<&[i32]>,
        start_idx: usize,
        fast_deps: &mut D,
        mut fifo_class: Option<&mut GPFifoClass>,
        allow_inline_macros: bool,
        mut ubo_ns: Option<&mut u64>,
        mut feed: Option<&mut dyn FifoEntryFeed>,
    ) -> MultiEntryBurst {
        const MAX_STITCH_REST_WORDS: usize = 32;

        enum EntryAction {
            Break,
            AdvanceEnd,
            AdvanceSplit {
                skip_flush: bool,
                rem: usize,
            },
            FusedDrawElementsIndirect5 {
                macro_index: usize,
                arg0_va: u64,
                arg0: i32,
            },
            FusedDrawArraysIndirect4 {
                hle_fn: MacroHleFunctionName,
                macro_index: usize,
                arg0_va: u64,
                arg0: i32,
            },
            FusedAmpereDrawMeshTasksIndirect2 {
                macro_index: usize,
            },
        }

        enum PendingSplit {
            RestArgs {
                hle_fn: MacroHleFunctionName,
                macro_index: usize,
                arg0_va: u64,
                arg0: i32,
                rem: usize,
            },
            AllArgs {
                hle_fn: MacroHleFunctionName,
                macro_index: usize,
                count: usize,
            },
            PartialArgs {
                hle_fn: MacroHleFunctionName,
                macro_index: usize,
                arg0_va: u64,
                arg0: i32,
                head_len: usize,
                rem: usize,
            },
        }

        std::thread_local! {
            static HLE_SAMPLE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
            static REG_SAMPLE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
            static UBO_SAMPLE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        }

        let diag = sub0_diag::enabled();
        let burst_t0 = diag.then(std::time::Instant::now);
        let mut hle_sample = if diag {
            HLE_SAMPLE.with(std::cell::Cell::get)
        } else {
            0
        };
        let mut reg_sample = if diag {
            REG_SAMPLE.with(std::cell::Cell::get)
        } else {
            0
        };
        let mut ubo_sample = if ubo_ns.is_some() {
            UBO_SAMPLE.with(std::cell::Cell::get)
        } else {
            0
        };
        let mut break_reason = sub0_diag::REASON_END_OF_CB;
        let mut incomp_sub: Option<usize> = None;
        // `SHADOW_RAM_CONTROL_OFFSET` lies below `ENGINE_METHOD_START * 4`, so
        // `shadow_mode` is invariant across register writes and HLE macros (and
        // refreshed after any inline `ShadowRamControl` or non-HLE macro).
        let mut shadow_mode = self.state.shadow_ram_control();
        let mut deferred_draws = self.has_deferred_draws();
        let mut can_inline_macros = allow_inline_macros && !deferred_draws && fifo_class.is_some();
        let mut local_dirty = 0u64;
        let mut index = start_idx;
        let mut advanced_entries = 0usize;
        let mut any_consumed = false;
        let mut released = false;
        let mut pending_split: Option<PendingSplit> = None;
        let mut split_head_buf = [0i32; MAX_STITCH_REST_WORDS];
        let mut pb_gens_dirty = true;
        let mut active_ubo_mru = ActiveHotUboMru::EMPTY;
        let mut active_ubo_gens = (u64::MAX, u64::MAX, u64::MAX, u64::MAX);

        loop {
            let (base_gpu_va, words): (u64, &[i32]) = if let Some(init) = initial_words {
                (initial_base_gpu_va, init)
            } else {
                feed.as_deref()
                    .expect("feed required when initial_words is None")
                    .current_words()
            };

            let entry_start_idx = index;
            if let Some(split) = pending_split.take() {
                if let PendingSplit::RestArgs {
                    hle_fn: MacroHleFunctionName::DrawElementsIndirect,
                    macro_index,
                    arg0_va,
                    arg0,
                    rem: 5,
                } = split
                {
                    let fc = fifo_class
                        .as_deref_mut()
                        .expect("fifo_class present for split macro");
                    let ind_words = [words[0], words[1], words[2], words[3], words[4]];
                    self.execute_split_draw_elements_indirect_5(
                        fast_deps,
                        fc,
                        macro_index,
                        arg0_va,
                        arg0,
                        base_gpu_va,
                        ind_words,
                        &mut local_dirty,
                        &mut pb_gens_dirty,
                        &mut active_ubo_mru,
                        &mut active_ubo_gens,
                        diag,
                        &mut hle_sample,
                    );
                    deferred_draws = self.has_deferred_draws();
                    can_inline_macros =
                        allow_inline_macros && !deferred_draws && fifo_class.is_some();
                    index = 5;
                    any_consumed = true;
                } else if let PendingSplit::RestArgs {
                    hle_fn:
                        hle_fn @ (MacroHleFunctionName::DrawArraysIndirect
                        | MacroHleFunctionName::AmpereDrawArraysIndirect),
                    macro_index,
                    arg0_va,
                    arg0,
                    rem: 4,
                } = split
                {
                    let fc = fifo_class
                        .as_deref_mut()
                        .expect("fifo_class present for split macro");
                    let ind_words = [words[0], words[1], words[2], words[3]];
                    self.execute_split_draw_arrays_indirect_4(
                        fast_deps,
                        fc,
                        hle_fn,
                        macro_index,
                        arg0_va,
                        arg0,
                        base_gpu_va,
                        ind_words,
                        &mut local_dirty,
                        &mut pb_gens_dirty,
                        &mut active_ubo_mru,
                        &mut active_ubo_gens,
                        diag,
                        &mut hle_sample,
                    );
                    deferred_draws = self.has_deferred_draws();
                    can_inline_macros =
                        allow_inline_macros && !deferred_draws && fifo_class.is_some();
                    index = 4;
                    any_consumed = true;
                } else if let PendingSplit::AllArgs {
                    hle_fn: MacroHleFunctionName::AmpereDrawMeshTasksIndirect,
                    macro_index,
                    count: 2,
                } = split
                {
                    let fc = fifo_class
                        .as_deref_mut()
                        .expect("fifo_class present for split macro");
                    let ind_words = [words[0], words[1]];
                    self.execute_split_ampere_draw_mesh_tasks_indirect_2(
                        fast_deps,
                        fc,
                        macro_index,
                        base_gpu_va,
                        ind_words,
                        &mut local_dirty,
                        &mut pb_gens_dirty,
                        &mut active_ubo_mru,
                        &mut active_ubo_gens,
                        diag,
                        &mut hle_sample,
                    );
                    deferred_draws = self.has_deferred_draws();
                    can_inline_macros =
                        allow_inline_macros && !deferred_draws && fifo_class.is_some();
                    index = 2;
                    any_consumed = true;
                } else {
                    let (hle_fn, macro_index, arg0_va, arg0, rest_va, rest_args, next_idx) =
                        match split {
                            PendingSplit::RestArgs {
                                hle_fn,
                                macro_index,
                                arg0_va,
                                arg0,
                                rem,
                            } => (
                                hle_fn,
                                macro_index,
                                arg0_va,
                                arg0,
                                base_gpu_va,
                                &words[..rem],
                                rem,
                            ),
                            PendingSplit::AllArgs {
                                hle_fn,
                                macro_index,
                                count,
                            } => (
                                hle_fn,
                                macro_index,
                                base_gpu_va,
                                words[0],
                                base_gpu_va.wrapping_add(4),
                                &words[1..count],
                                count,
                            ),
                            PendingSplit::PartialArgs {
                                hle_fn,
                                macro_index,
                                arg0_va,
                                arg0,
                                head_len,
                                rem,
                            } => {
                                split_head_buf[head_len..head_len + rem]
                                    .copy_from_slice(&words[..rem]);
                                (
                                    hle_fn,
                                    macro_index,
                                    arg0_va,
                                    arg0,
                                    u64::MAX,
                                    &split_head_buf[..head_len + rem],
                                    rem,
                                )
                            }
                        };
                    let fc = fifo_class
                        .as_deref_mut()
                        .expect("fifo_class present for split macro");
                    let sample = diag && {
                        let n = hle_sample;
                        hle_sample = n.wrapping_add(1);
                        (n & 63) == 0
                    };
                    let hle_t0 = sample.then(std::time::Instant::now);
                    let mut args =
                        crate::engine::mme::macro_hle::MacroArgs::from_slice(rest_args, rest_va);
                    let shared = fc.mme2_shared_mut();
                    // Short-circuit indirect draws and compute-only HLEs directly
                    // to `fast_deps.full()` + `execute_with_mme2_args`, skipping the
                    // monomorphized inline attempt.
                    let handled = !matches!(
                        hle_fn,
                        MacroHleFunctionName::DrawElementsIndirect
                            | MacroHleFunctionName::DrawArraysIndirect
                            | MacroHleFunctionName::AmpereDrawArraysIndirect
                            | MacroHleFunctionName::AmpereDrawMeshTasksIndirect
                            | MacroHleFunctionName::MultiDrawElementsIndirectCount
                            | MacroHleFunctionName::AmpereMultiDrawElementsIndirectCount
                            | MacroHleFunctionName::MultiDrawArraysIndirectCount
                            | MacroHleFunctionName::AmpereMultiDrawMeshTasksIndirectCount
                            | MacroHleFunctionName::AmpereDispatchInlineQmd
                            | MacroHleFunctionName::AmpereComputeUploadInlineUbo
                            | MacroHleFunctionName::AmpereComputePatchAndScheduleQmd
                    ) && crate::engine::mme::macro_hle::try_execute_inline_sub0_hle(
                        hle_fn,
                        FifoWord::new(arg0_va, arg0),
                        &mut args,
                        self,
                        shared,
                        fast_deps,
                        shadow_mode,
                        &mut local_dirty,
                    );
                    if handled {
                        if !is_readonly_state_hle(hle_fn) {
                            if !active_ubo_mru.is_all_empty() {
                                if active_ubo_mru.check_unmodified_after_op(&self.cb_updater) {
                                    active_ubo_mru.invalidate_all_pending_slots();
                                } else {
                                    active_ubo_gens.0 = u64::MAX;
                                }
                            }
                            if !pb_gens_dirty
                                && (!self.pb_burst_cache.validated
                                    || fast_deps.fast_cache_gens().is_none_or(|(_, bc, tg)| {
                                        self.pb_burst_cache.needs_dirty_after_op(
                                            bc.structure_generation(),
                                            tg,
                                            bc.gpu_mod_generation(),
                                            bc.removal_generation(),
                                        )
                                    }))
                            {
                                pb_gens_dirty = true;
                            }
                        }
                    } else {
                        active_ubo_mru.clear();
                        active_ubo_gens.0 = u64::MAX;
                        if let Some(mut deps) = fast_deps.full() {
                            Self::flush_local_dirty(
                                &mut self.state_updater,
                                core::mem::take(&mut local_dirty),
                            );
                            crate::engine::mme::macro_hle::execute_with_mme2_args(
                                hle_fn,
                                FifoWord::new(arg0_va, arg0),
                                &mut args,
                                self,
                                &mut deps,
                                shared,
                            );
                            if self.has_deferred_draws() {
                                self.perform_deferred_draws(&mut deps);
                            }
                            if !pb_gens_dirty
                                && self.pb_burst_cache.needs_dirty_after_op(
                                    deps.buffer_cache.structure_generation(),
                                    deps.texture_cache.generation(),
                                    deps.buffer_cache.gpu_mod_generation(),
                                    deps.buffer_cache.removal_generation(),
                                )
                            {
                                pb_gens_dirty = true;
                            }
                        } else {
                            pb_gens_dirty = true;
                        }
                    }
                    if sample {
                        let sampled_ns = hle_t0.map_or(0, |t| {
                            sub0_outlier_diag::scale_and_track_hle(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            )
                        });
                        sub0_diag::record_inline_hle_fn_weighted(hle_fn, 64, sampled_ns);
                        sub0_diag::record_in_sub0_split_weighted(64, sampled_ns);
                        fc.record_inline_hle_diag_weighted(macro_index, 64, rest_args.len());
                    }
                    deferred_draws = self.has_deferred_draws();
                    can_inline_macros =
                        allow_inline_macros && !deferred_draws && fifo_class.is_some();
                    index = next_idx;
                    any_consumed = true;
                }
            }

            let mut entry_action = EntryAction::Break;
            while let Some(&header) = words.get(index) {
                debug_assert_eq!(deferred_draws, self.has_deferred_draws());
                debug_assert_eq!(
                    can_inline_macros,
                    allow_inline_macros && !deferred_draws && fifo_class.is_some()
                );
                let header = CompressedMethod {
                    method: header as u32,
                };
                if header.method_subchannel() != 0 {
                    break_reason = sub0_diag::REASON_NON_SUB0;
                    break;
                }
                let method = header.method_address() as usize;
                // Fast-path inline macro calls (`method >= ENGINE_METHOD_END`)
                // ahead of `burst_method_end` and register-class decode so the
                // hottest Ampere HLE stream runs with minimal branch overhead.
                if method >= ENGINE_METHOD_END {
                    if (method & 1) != 0 {
                        break_reason = sub0_diag::REASON_ODD_MACRO;
                        break;
                    }
                    if !can_inline_macros {
                        break_reason = if allow_inline_macros && !deferred_draws {
                            sub0_diag::REASON_NON_INLINE_MACRO
                        } else {
                            sub0_diag::REASON_DEFERRED_OR_SKIP
                        };
                        break;
                    }
                    let fc = fifo_class
                        .as_deref_mut()
                        .expect("can_inline_macros implies fifo_class");
                    let macro_index = (method >> 1) & MACRO_INDEX_MASK;
                    if let Some(hle_fn) = fc.try_peek_fast_sub0_hle(macro_index) {
                        let Some((arg0, rest_args, advance)) =
                            decode_inline_macro_packet_fast(header, words, index)
                        else {
                            // Stitch a split fast-sub0 HLE macro across Entry N ->
                            // Entry N+1 directly inside this continuous subchannel-0
                            // burst:
                            //  - Case A (`index + 2 == words.len()`): `[OneInc, arg0]`
                            //    followed by `rem = count - 1` args in Entry N+1 (the
                            //    exact NVN2 `DrawElementsIndirect` layout!). Use
                            //    `hle_fn.skip_flush()` directly — `peek_macro_skip_flush`
                            //    only fires for `is_first_argument_indirect()`, which
                            //    missed `DrawElementsIndirect` and `DrawArraysIndirect`!
                            //  - Case B (`index + 1 == words.len()`): header-only at
                            //    end of Entry N, all `count` args in Entry N+1 (e.g.
                            //    `AmpereDrawMeshTasksIndirect`).
                            //  - Case C (`index + 2 < words.len()`): non-indirect
                            //    `OneInc` macro with partial args in Entry N and tail
                            //    in Entry N+1 (`count - 1 <= MAX_STITCH_REST_WORDS`).
                            if feed.is_none() {
                                incomp_sub = Some(sub0_diag::INCOMP_NO_FEED);
                                break_reason = sub0_diag::REASON_INCOMPLETE_PKT;
                                break;
                            }
                            let count = header.method_count() as usize;
                            if header.sec_op() == SecOp::OneInc
                                && index + 2 == words.len()
                                && count > 1
                            {
                                if hle_fn == MacroHleFunctionName::DrawElementsIndirect
                                    && count == 6
                                {
                                    let arg0_va =
                                        base_gpu_va.wrapping_add(((index + 1) as u64) * 4);
                                    let arg0 = words[index + 1];
                                    entry_action = EntryAction::FusedDrawElementsIndirect5 {
                                        macro_index,
                                        arg0_va,
                                        arg0,
                                    };
                                    break;
                                }
                                if matches!(
                                    hle_fn,
                                    MacroHleFunctionName::DrawArraysIndirect
                                        | MacroHleFunctionName::AmpereDrawArraysIndirect
                                ) && count == 5
                                {
                                    let arg0_va =
                                        base_gpu_va.wrapping_add(((index + 1) as u64) * 4);
                                    let arg0 = words[index + 1];
                                    entry_action = EntryAction::FusedDrawArraysIndirect4 {
                                        hle_fn,
                                        macro_index,
                                        arg0_va,
                                        arg0,
                                    };
                                    break;
                                }
                                let rem = count - 1;
                                let skip_flush = match hle_fn.skip_flush() {
                                    MacroStartResult::None => Some(false),
                                    MacroStartResult::SkipFlush(1) => Some(true),
                                    MacroStartResult::SkipFlush(_) => None,
                                };
                                if let Some(skip_flush) = skip_flush {
                                    let arg0_va =
                                        base_gpu_va.wrapping_add(((index + 1) as u64) * 4);
                                    let arg0 = words[index + 1];
                                    pending_split = Some(PendingSplit::RestArgs {
                                        hle_fn,
                                        macro_index,
                                        arg0_va,
                                        arg0,
                                        rem,
                                    });
                                    entry_action = EntryAction::AdvanceSplit { skip_flush, rem };
                                    break;
                                }
                                incomp_sub = Some(sub0_diag::INCOMP_SKIP_GT1);
                            } else if index + 1 == words.len() {
                                let valid_count = match header.sec_op() {
                                    SecOp::OneInc => count >= 1,
                                    SecOp::NonIncMethod => count == 1,
                                    SecOp::IncMethod => count == 1 || count == 2,
                                    _ => false,
                                };
                                if valid_count {
                                    if hle_fn == MacroHleFunctionName::AmpereDrawMeshTasksIndirect
                                        && count == 2
                                    {
                                        entry_action =
                                            EntryAction::FusedAmpereDrawMeshTasksIndirect2 {
                                                macro_index,
                                            };
                                        break;
                                    }
                                    let skip_flush = match hle_fn.skip_flush() {
                                        MacroStartResult::None => Some(false),
                                        MacroStartResult::SkipFlush(1) => {
                                            Some(hle_fn.is_first_argument_indirect())
                                        }
                                        MacroStartResult::SkipFlush(_) => None,
                                    };
                                    if let Some(skip_flush) = skip_flush {
                                        pending_split = Some(PendingSplit::AllArgs {
                                            hle_fn,
                                            macro_index,
                                            count,
                                        });
                                        entry_action = EntryAction::AdvanceSplit {
                                            skip_flush,
                                            rem: count,
                                        };
                                        break;
                                    }
                                    incomp_sub = Some(sub0_diag::INCOMP_SKIP_GT1);
                                } else {
                                    incomp_sub = Some(sub0_diag::INCOMP_NON_ONEINC);
                                }
                            } else if header.sec_op() == SecOp::OneInc && index + 2 < words.len() {
                                let have_rest = words.len() - (index + 2);
                                let total_rest = count.saturating_sub(1);
                                if total_rest > have_rest {
                                    if matches!(hle_fn.skip_flush(), MacroStartResult::None) {
                                        if total_rest <= MAX_STITCH_REST_WORDS {
                                            let rem = total_rest - have_rest;
                                            let arg0_va =
                                                base_gpu_va.wrapping_add(((index + 1) as u64) * 4);
                                            let arg0 = words[index + 1];
                                            split_head_buf[..have_rest]
                                                .copy_from_slice(&words[index + 2..]);
                                            pending_split = Some(PendingSplit::PartialArgs {
                                                hle_fn,
                                                macro_index,
                                                arg0_va,
                                                arg0,
                                                head_len: have_rest,
                                                rem,
                                            });
                                            entry_action = EntryAction::AdvanceSplit {
                                                skip_flush: false,
                                                rem,
                                            };
                                            break;
                                        }
                                        incomp_sub = Some(sub0_diag::INCOMP_WRONG_LEN);
                                    } else {
                                        incomp_sub = Some(sub0_diag::INCOMP_SKIP_GT1);
                                    }
                                } else {
                                    incomp_sub = Some(sub0_diag::INCOMP_WRONG_LEN);
                                }
                            } else {
                                incomp_sub = Some(sub0_diag::INCOMP_NON_ONEINC);
                            }
                            break_reason = sub0_diag::REASON_INCOMPLETE_PKT;
                            break;
                        };
                        let sample = diag && {
                            let n = hle_sample;
                            hle_sample = n.wrapping_add(1);
                            (n & 63) == 0
                        };
                        let hle_t0 = sample.then(std::time::Instant::now);
                        // Inline fast arms for the ultra-hot, tiny Ampere HLEs
                        // (`AmpereUpdateUniformBufferState` ~72M, `AmpereBindUniformBuffer`
                        // ~41M, `AmpereUnbindShaderProgram` ~27M, `AmpereSetVertexAttribs`
                        // ~8.6M, `AmpereBindShaderProgram` cache hit ~7M, `NoOp`,
                        // `AmpereWriteDram1/2`) to avoid non-inlined 8-arg calls and
                        // `MacroArgs` construction on every packet.
                        let handled = match hle_fn {
                            MacroHleFunctionName::AmpereUpdateUniformBufferState => {
                                let shared = fc.mme2_shared();
                                let size = shared.dram_read(0x543) as i32;
                                let addr = shared.dram_read(0x53c_u32.wrapping_add(arg0 as u32));
                                let addr_hi = (addr >> 24) as i32;
                                let addr_lo = (addr << 8) as i32;
                                if shadow_mode == SetMmeShadowRamControlMode::MethodReplay {
                                    self.update_uniform_buffer_state(size, addr >> 24, addr << 8);
                                } else {
                                    let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
                                    // SAFETY: `UNIFORM_BUFFER_STATE_METHOD + 2 < ENGINE_METHOD_END <= REGISTER_COUNT`,
                                    // above `SHADOW_TRACKED_START_METHOD`.
                                    unsafe {
                                        *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
                                        *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) = addr_hi;
                                        *regs_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) = addr_lo;
                                        if shadow_mode
                                            != SetMmeShadowRamControlMode::MethodPassthrough
                                        {
                                            *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD) = size;
                                            *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 1) =
                                                addr_hi;
                                            *shadow_ptr.add(UNIFORM_BUFFER_STATE_METHOD + 2) =
                                                addr_lo;
                                        }
                                    }
                                }
                                if sample {
                                    record_inline_hle_sample(
                                        hle_fn,
                                        hle_t0,
                                        fc,
                                        macro_index,
                                        rest_args.len(),
                                    );
                                }
                                index += advance;
                                self.try_follow_ubo_update_run(
                                    fast_deps,
                                    fc,
                                    can_inline_macros,
                                    shadow_mode,
                                    words,
                                    &mut index,
                                    diag,
                                    &mut reg_sample,
                                    &mut ubo_sample,
                                    ubo_ns.as_deref_mut(),
                                    &mut active_ubo_mru,
                                    &mut active_ubo_gens,
                                );
                                continue;
                            }
                            MacroHleFunctionName::AmpereBindUniformBuffer
                                if rest_args.len() >= 3 =>
                            {
                                let (next_idx, pkts) = self.consume_ampere_ubo_bind_run(
                                    fast_deps,
                                    fc,
                                    shadow_mode,
                                    words,
                                    index,
                                    macro_index,
                                );
                                if sample {
                                    let sampled_ns = hle_t0.map_or(0, |t| {
                                        sub0_outlier_diag::scale_and_track_hle(
                                            u64::try_from(t.elapsed().as_nanos())
                                                .unwrap_or(u64::MAX),
                                        )
                                    });
                                    let weighted = pkts.saturating_mul(64);
                                    sub0_diag::record_inline_hle_fn_weighted(
                                        hle_fn, weighted, sampled_ns,
                                    );
                                    fc.record_inline_hle_diag_weighted(macro_index, weighted, 3);
                                }
                                index = next_idx;
                                continue;
                            }
                            MacroHleFunctionName::AmpereUpdateUniformBufferStateCbu => {
                                let addr = fc.mme2_shared().dram_read(0x537);
                                self.update_uniform_buffer_state_full_with_mode(
                                    0x900,
                                    addr >> 24,
                                    addr << 8,
                                    ((arg0 as u32) << 2) as i32,
                                    shadow_mode,
                                );
                                if sample {
                                    record_inline_hle_sample(
                                        hle_fn,
                                        hle_t0,
                                        fc,
                                        macro_index,
                                        rest_args.len(),
                                    );
                                }
                                index += advance;
                                self.try_follow_ubo_update_run(
                                    fast_deps,
                                    fc,
                                    can_inline_macros,
                                    shadow_mode,
                                    words,
                                    &mut index,
                                    diag,
                                    &mut reg_sample,
                                    &mut ubo_sample,
                                    ubo_ns.as_deref_mut(),
                                    &mut active_ubo_mru,
                                    &mut active_ubo_gens,
                                );
                                continue;
                            }
                            MacroHleFunctionName::AmpereBindShaderProgram
                                if rest_args.len() >= 4
                                    && shadow_mode != SetMmeShadowRamControlMode::MethodReplay =>
                            {
                                const _: () = assert!(
                                    offset_of!(ThreedClassState, shader_state) == 0x2000
                                        && core::mem::size_of::<ShaderState>() == 64
                                );
                                let r0_arg = arg0 as u32;
                                let r2_base = r0_arg.wrapping_mul(4);
                                let r5_slot = r2_base.wrapping_add(0x500);
                                let [a1, a2, a3, a4] =
                                    [rest_args[0], rest_args[1], rest_args[2], rest_args[3]];
                                let r8_id = a1 as u32;
                                let shared = fc.mme2_shared_mut();
                                if r8_id == shared.dram_read(r5_slot) {
                                    true
                                } else {
                                    let enable_mask = shared.dram_read(0x52c);
                                    let stage_bit = 1_u32 << (r0_arg & 31);
                                    let r7_prog = a2 as u32;
                                    let r6_cb = a3 as u32;
                                    let r5_meta = a4 as u32;
                                    shared.dram_write(r5_slot, r8_id);
                                    shared.dram_write(r2_base.wrapping_add(0x501), r7_prog);
                                    shared.dram_write(r2_base.wrapping_add(0x502), r6_cb);
                                    shared.dram_write(r2_base.wrapping_add(0x503), r5_meta);
                                    if (enable_mask & stage_bit) != 0 {
                                        let hw_stage = ((r5_meta >> 24) & 7) as usize;
                                        let cb_stage = ((r5_meta >> 28) & 7) as usize;
                                        let prog_m = 0x805 | (hw_stage << 4);
                                        let sph_m = 0x803 | (hw_stage << 4);
                                        let ctrl_m = 0x800 | (hw_stage << 4);
                                        let v_hi = (r7_prog >> 24) as i32;
                                        let v_lo = (r7_prog << 8) as i32;
                                        let v_meta = ((r5_meta >> 9) & 0x7F) as i32;
                                        let v_sph = (r5_meta & 0x1FF) as i32;
                                        let v_ctrl = 1 | ((hw_stage as i32) << 4);
                                        if hw_stage < 6 {
                                            let (regs_ptr, shadow_ptr, _) =
                                                self.state.window_pointers();
                                            let track_shadow = shadow_mode
                                                != SetMmeShadowRamControlMode::MethodPassthrough;
                                            let mut changed = false;
                                            // SAFETY: `hw_stage < 6` so all five methods
                                            // lie inside `0x800..0x860` (`shader_state`),
                                            // strictly inside `SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END`.
                                            unsafe {
                                                let mut w = |m: usize, v: i32| {
                                                    if track_shadow {
                                                        *shadow_ptr.add(m) = v;
                                                    }
                                                    let s = &mut *regs_ptr.add(m);
                                                    if *s != v {
                                                        *s = v;
                                                        changed = true;
                                                    }
                                                };
                                                w(prog_m, v_hi);
                                                w(prog_m + 1, v_lo);
                                                w(prog_m + 2, v_meta);
                                                w(sph_m, v_sph);
                                                w(ctrl_m, v_ctrl);
                                            }
                                            if changed {
                                                let g = (self.plain_group_table[ctrl_m] >> 8) as u8;
                                                local_dirty |=
                                                    u64::from(g != 0) << (g.wrapping_sub(1) & 63);
                                            }
                                        } else {
                                            Self::write_plain_one_direct(
                                                &mut self.state,
                                                &mut self.state_updater,
                                                &mut local_dirty,
                                                shadow_mode,
                                                prog_m,
                                                v_hi,
                                            );
                                            Self::write_plain_one_direct(
                                                &mut self.state,
                                                &mut self.state_updater,
                                                &mut local_dirty,
                                                shadow_mode,
                                                prog_m + 1,
                                                v_lo,
                                            );
                                            Self::write_plain_one_direct(
                                                &mut self.state,
                                                &mut self.state_updater,
                                                &mut local_dirty,
                                                shadow_mode,
                                                prog_m + 2,
                                                v_meta,
                                            );
                                            Self::write_plain_one_direct(
                                                &mut self.state,
                                                &mut self.state_updater,
                                                &mut local_dirty,
                                                shadow_mode,
                                                sph_m,
                                                v_sph,
                                            );
                                            Self::write_plain_one_direct(
                                                &mut self.state,
                                                &mut self.state_updater,
                                                &mut local_dirty,
                                                shadow_mode,
                                                ctrl_m,
                                                v_ctrl,
                                            );
                                        }
                                        let (mm, bm, bc, _) = fast_deps.get();
                                        self.select_and_bind_uniform_buffer_enabled_with_mode(
                                            cb_stage,
                                            1,
                                            0x11,
                                            0x0001_0000,
                                            r6_cb >> 24,
                                            r6_cb << 8,
                                            shadow_mode,
                                            mm,
                                            bm,
                                            bc,
                                        );
                                    }
                                    true
                                }
                            }
                            MacroHleFunctionName::AmpereBindShaderProgram
                                if !rest_args.is_empty()
                                    && rest_args[0] as u32
                                        == fc.mme2_shared().dram_read(
                                            (arg0 as u32).wrapping_mul(4).wrapping_add(0x500),
                                        ) =>
                            {
                                true
                            }
                            MacroHleFunctionName::AmpereUnbindShaderProgram => {
                                let r3 = arg0 as u32;
                                let r1 = r3 & 0xF;
                                let shared = fc.mme2_shared_mut();
                                let enable_mask = shared.dram_read(0x52c);
                                shared.dram_write(r1.wrapping_mul(4).wrapping_add(0x500), 0);
                                if (enable_mask & (1_u32 << r1)) != 0 {
                                    let stage = ((r3 >> 4) & 7) as usize;
                                    let method = 0x800 | (stage << 4);
                                    let val = (stage << 4) as i32;
                                    if shadow_mode == SetMmeShadowRamControlMode::MethodReplay {
                                        Self::write_plain_one_direct(
                                            &mut self.state,
                                            &mut self.state_updater,
                                            &mut local_dirty,
                                            shadow_mode,
                                            method,
                                            val,
                                        );
                                    } else {
                                        let (regs_ptr, shadow_ptr, _) =
                                            self.state.window_pointers();
                                        // SAFETY: `method = 0x800 | (stage << 4)` (`stage <= 7`)
                                        // is in `0x800..=0x870 < ENGINE_METHOD_END <= REGISTER_COUNT`,
                                        // above `SHADOW_TRACKED_START_METHOD`.
                                        unsafe {
                                            if shadow_mode
                                                != SetMmeShadowRamControlMode::MethodPassthrough
                                            {
                                                *shadow_ptr.add(method) = val;
                                            }
                                            let slot = &mut *regs_ptr.add(method);
                                            if *slot != val {
                                                *slot = val;
                                                let (groups_ptr, _) =
                                                    self.state_updater.window_pointers();
                                                let g = *groups_ptr.add(method);
                                                local_dirty |=
                                                    u64::from(g != 0) << (g.wrapping_sub(1) & 63);
                                            }
                                        }
                                    }
                                }
                                true
                            }
                            MacroHleFunctionName::AmpereSetVertexAttribs
                                if shadow_mode != SetMmeShadowRamControlMode::MethodReplay
                                    && (arg0 as u32) <= 16
                                    && fc.mme2_shared().dram_read(0x54c) <= 16
                                    && rest_args.len() >= ((arg0 as u32) as usize) * 2 =>
                            {
                                const _: () = assert!(
                                    offset_of!(ThreedClassState, vertex_attrib_state) == 0x1160
                                );
                                const VERTEX_ATTRIB_START_METHOD: usize = 0x1160 / 4;
                                const VERTEX_ATTRIB_DIRTY_BIT: u64 = 1u64 << 1;
                                const DISABLED_ATTRIB: i32 = 0x3A40_0040;
                                let r2 = arg0 as u32;
                                let shared = fc.mme2_shared_mut();
                                let prev = shared.dram_read(0x54c);
                                shared.dram_write(0x54c, r2);
                                let n_active = (r2 as usize) * 2;
                                let total = (r2.max(prev) as usize) * 2;
                                if total != 0 {
                                    let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
                                    let track_shadow = shadow_mode
                                        != SetMmeShadowRamControlMode::MethodPassthrough;
                                    let mut changed_mask = 0u32;
                                    // SAFETY: `VERTEX_ATTRIB_START_METHOD + total <= 0x458 + 32
                                    // < ENGINE_METHOD_END <= REGISTER_COUNT`, above
                                    // `SHADOW_TRACKED_START_METHOD`.
                                    unsafe {
                                        let regs_base = regs_ptr.add(VERTEX_ATTRIB_START_METHOD);
                                        let shadow_base =
                                            shadow_ptr.add(VERTEX_ATTRIB_START_METHOD);
                                        for (i, &val) in rest_args[..n_active].iter().enumerate() {
                                            if track_shadow {
                                                *shadow_base.add(i) = val;
                                            }
                                            let slot = &mut *regs_base.add(i);
                                            if *slot != val {
                                                *slot = val;
                                                changed_mask |= 1u32 << i;
                                            }
                                        }
                                        for i in n_active..total {
                                            if track_shadow {
                                                *shadow_base.add(i) = DISABLED_ATTRIB;
                                            }
                                            let slot = &mut *regs_base.add(i);
                                            if *slot != DISABLED_ATTRIB {
                                                *slot = DISABLED_ATTRIB;
                                                changed_mask |= 1u32 << i;
                                            }
                                        }
                                    }
                                    if changed_mask != 0 {
                                        local_dirty |= VERTEX_ATTRIB_DIRTY_BIT;
                                        self.state_updater.mark_va_dirty_mask(changed_mask);
                                    }
                                }
                                true
                            }
                            MacroHleFunctionName::NoOp => true,
                            MacroHleFunctionName::AmpereWriteDram1 if !rest_args.is_empty() => {
                                fc.mme2_shared_mut()
                                    .dram_write(arg0 as u32, rest_args[0] as u32);
                                true
                            }
                            MacroHleFunctionName::AmpereWriteDram2 if rest_args.len() >= 2 => {
                                let base = arg0 as u32;
                                let shared = fc.mme2_shared_mut();
                                shared.dram_write(base, rest_args[0] as u32);
                                shared.dram_write(base.wrapping_add(1), rest_args[1] as u32);
                                true
                            }
                            _ => {
                                let (arg0_va, rest_va) =
                                    inline_macro_packet_vas(header.sec_op(), base_gpu_va, index);
                                let mut args = crate::engine::mme::macro_hle::MacroArgs::from_slice(
                                    rest_args, rest_va,
                                );
                                let shared = fc.mme2_shared_mut();
                                let is_indirect_hle = matches!(
                                    hle_fn,
                                    MacroHleFunctionName::DrawElementsIndirect
                                        | MacroHleFunctionName::DrawArraysIndirect
                                        | MacroHleFunctionName::AmpereDrawArraysIndirect
                                        | MacroHleFunctionName::AmpereDrawMeshTasksIndirect
                                        | MacroHleFunctionName::MultiDrawElementsIndirectCount
                                        | MacroHleFunctionName::AmpereMultiDrawElementsIndirectCount
                                        | MacroHleFunctionName::MultiDrawArraysIndirectCount
                                        | MacroHleFunctionName::AmpereMultiDrawMeshTasksIndirectCount
                                );
                                let ok = crate::engine::mme::macro_hle::try_execute_inline_sub0_hle(
                                    hle_fn,
                                    FifoWord::new(arg0_va, arg0),
                                    &mut args,
                                    self,
                                    shared,
                                    fast_deps,
                                    shadow_mode,
                                    &mut local_dirty,
                                );
                                if !ok || is_indirect_hle {
                                    active_ubo_mru.clear();
                                    active_ubo_gens.0 = u64::MAX;
                                } else if !is_readonly_state_hle(hle_fn)
                                    && !active_ubo_mru.is_all_empty()
                                {
                                    if active_ubo_mru.check_unmodified_after_op(&self.cb_updater) {
                                        active_ubo_mru.invalidate_all_pending_slots();
                                    } else {
                                        active_ubo_gens.0 = u64::MAX;
                                    }
                                }
                                let skip_pb_dirty =
                                    pb_gens_dirty || (ok && is_readonly_state_hle(hle_fn));
                                if !skip_pb_dirty
                                    && (!self.pb_burst_cache.validated
                                        || fast_deps.fast_cache_gens().is_none_or(|(_, bc, tg)| {
                                            self.pb_burst_cache.needs_dirty_after_op(
                                                bc.structure_generation(),
                                                tg,
                                                bc.gpu_mod_generation(),
                                                bc.removal_generation(),
                                            )
                                        }))
                                {
                                    pb_gens_dirty = true;
                                }
                                deferred_draws = self.has_deferred_draws();
                                can_inline_macros = allow_inline_macros && !deferred_draws;
                                ok
                            }
                        };
                        if handled {
                            if sample {
                                record_inline_hle_sample(
                                    hle_fn,
                                    hle_t0,
                                    fc,
                                    macro_index,
                                    rest_args.len(),
                                );
                            }
                            index += advance;
                            continue;
                        }
                    } else if fc.is_inline_non_hle_sub0(macro_index) {
                        let Some((arg0_va, arg0, rest_va, rest_args, advance)) =
                            decode_inline_macro_packet_va(header, base_gpu_va, words, index)
                        else {
                            incomp_sub = Some(sub0_diag::INCOMP_NON_HLE);
                            break_reason = sub0_diag::REASON_INCOMPLETE_PKT;
                            break;
                        };
                        Self::flush_local_dirty(
                            &mut self.state_updater,
                            core::mem::take(&mut local_dirty),
                        );
                        let mme_t0 = diag.then(std::time::Instant::now);
                        active_ubo_mru.clear();
                        active_ubo_gens.0 = u64::MAX;
                        let handled = fast_deps.execute_non_hle_macro(
                            self,
                            fc,
                            macro_index,
                            arg0_va,
                            arg0,
                            rest_va,
                            rest_args,
                        );
                        if handled {
                            shadow_mode = self.state.shadow_ram_control();
                            if self.has_deferred_draws() {
                                if let Some(mut deps) = fast_deps.full() {
                                    self.perform_deferred_draws(&mut deps);
                                }
                            }
                            if !pb_gens_dirty
                                && (!self.pb_burst_cache.validated
                                    || fast_deps.fast_cache_gens().is_none_or(|(_, bc, tg)| {
                                        self.pb_burst_cache.needs_dirty_after_op(
                                            bc.structure_generation(),
                                            tg,
                                            bc.gpu_mod_generation(),
                                            bc.removal_generation(),
                                        )
                                    }))
                            {
                                pb_gens_dirty = true;
                            }
                            if let Some(t) = mme_t0 {
                                let elapsed =
                                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
                                sub0_diag::record_inline_non_hle(elapsed);
                            }
                            deferred_draws = self.has_deferred_draws();
                            can_inline_macros = allow_inline_macros && !deferred_draws;
                            index += advance;
                            if blocked_acquire_ready() {
                                released = true;
                                break_reason = sub0_diag::REASON_SEM_YIELD;
                                break;
                            }
                            continue;
                        }
                    } else if fc.is_macro_hle(macro_index) && !fc.is_macro_pending(macro_index) {
                        let complete =
                            decode_inline_macro_packet_va(header, base_gpu_va, words, index);
                        if let Some((arg0_va, arg0, rest_va, rest_args, advance)) = complete {
                            let caps = Capabilities::default();
                            if matches!(
                                fc.peek_macro_skip_flush(macro_index, &caps, true),
                                MacroStartResult::None
                            ) {
                                let _ =
                                    fc.mme_start_with_va(macro_index, &caps, true, arg0_va, arg0);
                                let sample = diag && {
                                    let n = hle_sample;
                                    hle_sample = n.wrapping_add(1);
                                    (n & 63) == 0
                                };
                                let hle_t0 = sample.then(std::time::Instant::now);
                                let mut ran = false;
                                let mut matched_fn = MacroHleFunctionName::None;
                                active_ubo_mru.clear();
                                active_ubo_gens.0 = u64::MAX;
                                let _ = fc.execute_pending_hle_slice_with_mme2(
                                            macro_index,
                                            rest_va,
                                            rest_args,
                                            |hle_fn, a0, a0_va, args, shared| {
                                                matched_fn = hle_fn;
                                                ran = crate::engine::mme::macro_hle::try_execute_inline_sub0_hle(
                                                    hle_fn,
                                                    FifoWord::new(a0_va, a0),
                                                    args,
                                                    self,
                                                    shared,
                                                    fast_deps,
                                                    shadow_mode,
                                                    &mut local_dirty,
                                                );
                                                if ran {
                                                    return;
                                                }
                                                let Some(mut deps) = fast_deps.full() else {
                                                    return;
                                                };
                                                Self::flush_local_dirty(
                                                    &mut self.state_updater,
                                                    core::mem::take(&mut local_dirty),
                                                );
                                                crate::engine::mme::macro_hle::execute_with_mme2_args(
                                                    hle_fn,
                                                    FifoWord::new(a0_va, a0),
                                                    args,
                                                    self,
                                                    &mut deps,
                                                    shared,
                                                );
                                                if self.has_deferred_draws() {
                                                    self.perform_deferred_draws(&mut deps);
                                                }
                                                ran = true;
                                            },
                                        );
                                if ran {
                                    if !pb_gens_dirty
                                        && (!self.pb_burst_cache.validated
                                            || fast_deps.fast_cache_gens().is_none_or(
                                                |(_, bc, tg)| {
                                                    self.pb_burst_cache.needs_dirty_after_op(
                                                        bc.structure_generation(),
                                                        tg,
                                                        bc.gpu_mod_generation(),
                                                        bc.removal_generation(),
                                                    )
                                                },
                                            ))
                                    {
                                        pb_gens_dirty = true;
                                    }
                                    deferred_draws = self.has_deferred_draws();
                                    can_inline_macros = allow_inline_macros && !deferred_draws;
                                    if sample {
                                        let (snap_tbl, _) = fc.fast_sub0_hle_snapshot();
                                        let sampled_fn =
                                            if matches!(matched_fn, MacroHleFunctionName::None) {
                                                snap_tbl[macro_index]
                                            } else {
                                                matched_fn
                                            };
                                        let sampled_ns = hle_t0.map_or(0, |t| {
                                            sub0_outlier_diag::scale_and_track_hle(
                                                u64::try_from(t.elapsed().as_nanos())
                                                    .unwrap_or(u64::MAX),
                                            )
                                        });
                                        sub0_diag::record_inline_hle_fn_weighted(
                                            sampled_fn, 64, sampled_ns,
                                        );
                                    }
                                    index += advance;
                                    continue;
                                }
                            }
                        }
                    }
                    break_reason = sub0_diag::REASON_NON_INLINE_MACRO;
                    break;
                }

                // Enter `consume_ubo_update_run` or `consume_plain_run` directly
                // on packet #1 in non-Replay modes ahead of `burst_method_end`
                // (`SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END` is always inside
                // the engine burst window).
                if shadow_mode != SetMmeShadowRamControlMode::MethodReplay
                    && (method >= SHADOW_TRACKED_START_METHOD
                        || (header.sec_op() == SecOp::ImmdDataMethod
                            && method >= ENGINE_METHOD_START))
                {
                    let is_ubo_run_start = (UNIFORM_BUFFER_UPDATE_DATA_METHOD
                        ..UNIFORM_BUFFER_UPDATE_DATA_END_METHOD)
                        .contains(&method)
                        || (method == UNIFORM_BUFFER_STATE_METHOD + 3
                            && matches!(header.sec_op(), SecOp::OneInc | SecOp::IncMethod)
                            && header.method_count() >= 2)
                        || (method == UNIFORM_BUFFER_STATE_METHOD
                            && header.sec_op() == SecOp::IncMethod
                            && header.method_count() >= 5);
                    if is_ubo_run_start {
                        let run_reg_t0 = (diag && {
                            let n = reg_sample;
                            reg_sample = n.wrapping_add(1);
                            n.trailing_zeros() >= 6
                        })
                        .then(std::time::Instant::now);
                        let run_ubo_t0 = (ubo_ns.is_some() && {
                            let n = ubo_sample;
                            ubo_sample = n.wrapping_add(1);
                            n.trailing_zeros() >= 6
                        })
                        .then(std::time::Instant::now);
                        let stats = self.consume_ubo_update_run(
                            fast_deps,
                            fifo_class.as_deref_mut(),
                            can_inline_macros,
                            shadow_mode,
                            words,
                            index,
                            &mut active_ubo_mru,
                            &mut active_ubo_gens,
                        );
                        if let Some(t) = run_reg_t0 {
                            record_ubo_run_reg_sample(&stats, index, t);
                        }
                        if stats.next_index > index {
                            index = stats.next_index;
                            if let (Some(t), Some(acc)) = (
                                run_ubo_t0.filter(|_| stats.ubo_pkts != 0),
                                ubo_ns.as_deref_mut(),
                            ) {
                                *acc = acc.saturating_add(scale_sub0_sampled_ns(
                                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                ));
                            }
                            continue;
                        }
                    } else if (self.plain_group_table[method] as u8) != 0 {
                        let run_t0 = (diag && {
                            let n = reg_sample;
                            reg_sample = n.wrapping_add(1);
                            n.trailing_zeros() >= 6
                        })
                        .then(std::time::Instant::now);
                        let mut va_dirty = 0u32;
                        let (next_idx, pkts) = Self::consume_plain_run_va(
                            &mut self.state,
                            self.plain_group_table,
                            &mut local_dirty,
                            &mut va_dirty,
                            shadow_mode,
                            words,
                            index,
                        );
                        if va_dirty != 0 {
                            self.state_updater.mark_va_dirty_mask(va_dirty);
                        }
                        if pkts != 0 {
                            index = next_idx;
                            if let Some(t) = run_t0 {
                                sub0_diag::record_reg_bucket_weighted(
                                    sub0_diag::REG_PLAIN,
                                    pkts.saturating_mul(64),
                                    sub0_outlier_diag::scale_and_track_reg(
                                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                    ),
                                );
                            }
                            continue;
                        }
                    }
                }

                let Some(method_end) = burst_method_end(method) else {
                    // Zero-word NOP padding (`0x0000_0000` -> `SecOp::Grp0UseTert`,
                    // subchannel 0, method 0): `GPFifoProcessor` treats all non-DMA
                    // `SecOp`s (`Grp0UseTert`/`Grp2UseTert`/`Reserved6`/`EndPbSegment`)
                    // as 1-word no-ops. Skip entire contiguous zero-word runs inline.
                    if header.method == 0 {
                        index += 1;
                        while index < words.len() && words[index] == 0 {
                            index += 1;
                        }
                        continue;
                    }
                    // Non-DMA `SecOp`s and zero-count DMA headers (`count == 0`) are
                    // 1-word no-ops in `GPFifoProcessor` (`dma_state.method_count = 0`).
                    if !matches!(
                        header.sec_op(),
                        SecOp::ImmdDataMethod
                            | SecOp::IncMethod
                            | SecOp::NonIncMethod
                            | SecOp::OneInc
                    ) || (header.sec_op() != SecOp::ImmdDataMethod && header.method_count() == 0)
                    {
                        index += 1;
                        continue;
                    }
                    // `method < ENGINE_METHOD_START` (GPFIFO class methods outside
                    // `0x56..=0x5a`): handle side-effect-free FIFO writes,
                    // `SET_MME_SHADOW_RAM_CONTROL`, `WFI`/`WAIT_FOR_IDLE`, and
                    // `SET_OBJECT` (once Ampere mode is already active, or for
                    // non-Ampere class IDs) inline when `fifo_class` is available.
                    if let Some(fc) = fifo_class.as_deref_mut() {
                        let is_ampere = fc.is_ampere();
                        if header.sec_op() == SecOp::ImmdDataMethod {
                            let kind = GPFifoClass::inline_fifo_kind(method, is_ampere);
                            if kind != InlineFifoKind::Break {
                                let reg_t0 = (diag && {
                                    let n = reg_sample;
                                    reg_sample = n.wrapping_add(1);
                                    (n & 63) == 0
                                })
                                .then(std::time::Instant::now);
                                let val = header.immd_data();
                                match kind {
                                    InlineFifoKind::PlainState => {
                                        fc.write_plain_register((method * 4) as i32, val);
                                    }
                                    InlineFifoKind::ShadowRamControl => {
                                        fc.write_plain_register((method * 4) as i32, val);
                                        self.set_shadow_ram_control(val);
                                        shadow_mode = self.state.shadow_ram_control();
                                    }
                                    InlineFifoKind::WaitForIdle => {
                                        active_ubo_mru.clear();
                                        active_ubo_gens.0 = u64::MAX;
                                        if deferred_draws {
                                            let Some(mut deps) = fast_deps.full() else {
                                                break_reason = sub0_diag::REASON_OTHER;
                                                break;
                                            };
                                            Self::flush_local_dirty(
                                                &mut self.state_updater,
                                                core::mem::take(&mut local_dirty),
                                            );
                                            self.perform_deferred_draws(&mut deps);
                                            if !pb_gens_dirty
                                                && self.pb_burst_cache.needs_dirty_after_op(
                                                    deps.buffer_cache.structure_generation(),
                                                    deps.texture_cache.generation(),
                                                    deps.buffer_cache.gpu_mod_generation(),
                                                    deps.buffer_cache.removal_generation(),
                                                )
                                            {
                                                pb_gens_dirty = true;
                                            }
                                            deferred_draws = self.has_deferred_draws();
                                            can_inline_macros =
                                                allow_inline_macros && !deferred_draws;
                                        }
                                        fc.write_plain_register((method * 4) as i32, val);
                                        fc.set_sync_pending();
                                        self.context.note_guest_barrier(GuestBarrier::WaitForIdle);
                                        let pipeline = self.context.renderer().pipeline();
                                        pipeline.barrier();
                                        pipeline.invalidate_shader_data_cache();
                                    }
                                    InlineFifoKind::Break => unreachable!(),
                                }
                                if let Some(t) = reg_t0 {
                                    let ns = sub0_outlier_diag::scale_and_track_reg(
                                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                    );
                                    sub0_diag::record_reg_bucket_weighted(
                                        sub0_diag::REG_SIDE_EFF,
                                        64,
                                        ns,
                                    );
                                    sub0_diag::record_side_eff_site(method, 0, 0xFE, 64, ns);
                                }
                                index += 1;
                                continue;
                            }
                            if method == 0
                                && (is_ampere
                                    || !GPFifoClass::is_ampere_class_id(header.immd_data()))
                            {
                                fc.write_plain_register(0, header.immd_data());
                                index += 1;
                                continue;
                            }
                        } else {
                            let count = header.method_count() as usize;
                            let span = match header.sec_op() {
                                SecOp::IncMethod => count,
                                SecOp::NonIncMethod => count.min(1),
                                SecOp::OneInc => count.min(2),
                                _ => usize::MAX,
                            };
                            if method == 0 && count == 1 && span == 1 {
                                if let Some(&val) = words.get(index + 1) {
                                    if is_ampere || !GPFifoClass::is_ampere_class_id(val) {
                                        fc.write_plain_register(0, val);
                                        index += 2;
                                        continue;
                                    }
                                }
                            }
                            if span != usize::MAX && method + span <= ENGINE_METHOD_START {
                                let mut all_inline = true;
                                let mut all_plain = true;
                                let mut has_wfi = false;
                                for m in method..method + span {
                                    match GPFifoClass::inline_fifo_kind(m, is_ampere) {
                                        InlineFifoKind::PlainState => {}
                                        InlineFifoKind::ShadowRamControl => {
                                            all_plain = false;
                                        }
                                        InlineFifoKind::WaitForIdle => {
                                            all_plain = false;
                                            has_wfi = true;
                                        }
                                        InlineFifoKind::Break => {
                                            all_inline = false;
                                            break;
                                        }
                                    }
                                }
                                if all_inline {
                                    let Some(data) = words.get(index + 1..index + 1 + count) else {
                                        incomp_sub = Some(sub0_diag::INCOMP_REG_PKT);
                                        break_reason = sub0_diag::REASON_INCOMPLETE_PKT;
                                        break;
                                    };
                                    let reg_t0 = (diag && {
                                        let n = reg_sample;
                                        reg_sample = n.wrapping_add(1);
                                        (n & 63) == 0
                                    })
                                    .then(std::time::Instant::now);
                                    if all_plain {
                                        match header.sec_op() {
                                            SecOp::IncMethod => {
                                                for (i, &val) in data.iter().enumerate() {
                                                    fc.write_plain_register(
                                                        ((method + i) * 4) as i32,
                                                        val,
                                                    );
                                                }
                                            }
                                            SecOp::NonIncMethod => {
                                                if let Some(&last) = data.last() {
                                                    fc.write_plain_register(
                                                        (method * 4) as i32,
                                                        last,
                                                    );
                                                }
                                            }
                                            SecOp::OneInc => {
                                                if let Some((&first, rest)) = data.split_first() {
                                                    fc.write_plain_register(
                                                        (method * 4) as i32,
                                                        first,
                                                    );
                                                    if let Some(&last) = rest.last() {
                                                        fc.write_plain_register(
                                                            ((method + 1) * 4) as i32,
                                                            last,
                                                        );
                                                    }
                                                }
                                            }
                                            _ => unreachable!(),
                                        }
                                        if let Some(t) = reg_t0 {
                                            let ns = sub0_outlier_diag::scale_and_track_reg(
                                                u64::try_from(t.elapsed().as_nanos())
                                                    .unwrap_or(u64::MAX),
                                            );
                                            sub0_diag::record_reg_bucket_weighted(
                                                sub0_diag::REG_SIDE_EFF,
                                                64,
                                                ns,
                                            );
                                            sub0_diag::record_side_eff_site(
                                                method, span, 0xFE, 64, ns,
                                            );
                                        }
                                        index += 1 + count;
                                        continue;
                                    }
                                    if has_wfi && deferred_draws {
                                        let Some(mut deps) = fast_deps.full() else {
                                            break_reason = sub0_diag::REASON_OTHER;
                                            break;
                                        };
                                        Self::flush_local_dirty(
                                            &mut self.state_updater,
                                            core::mem::take(&mut local_dirty),
                                        );
                                        self.perform_deferred_draws(&mut deps);
                                        if !pb_gens_dirty
                                            && self.pb_burst_cache.needs_dirty_after_op(
                                                deps.buffer_cache.structure_generation(),
                                                deps.texture_cache.generation(),
                                                deps.buffer_cache.gpu_mod_generation(),
                                                deps.buffer_cache.removal_generation(),
                                            )
                                        {
                                            pb_gens_dirty = true;
                                        }
                                        deferred_draws = self.has_deferred_draws();
                                        can_inline_macros = allow_inline_macros && !deferred_draws;
                                    }
                                    for (i, &val) in data.iter().enumerate() {
                                        let reg = method + i.min(span - 1);
                                        match GPFifoClass::inline_fifo_kind(reg, is_ampere) {
                                            InlineFifoKind::PlainState => {
                                                fc.write_plain_register((reg * 4) as i32, val);
                                            }
                                            InlineFifoKind::ShadowRamControl => {
                                                fc.write_plain_register((reg * 4) as i32, val);
                                                self.set_shadow_ram_control(val);
                                                shadow_mode = self.state.shadow_ram_control();
                                            }
                                            InlineFifoKind::WaitForIdle => {
                                                active_ubo_mru.clear();
                                                active_ubo_gens.0 = u64::MAX;
                                                fc.write_plain_register((reg * 4) as i32, val);
                                                fc.set_sync_pending();
                                                self.context
                                                    .note_guest_barrier(GuestBarrier::WaitForIdle);
                                                let pipeline = self.context.renderer().pipeline();
                                                pipeline.barrier();
                                                pipeline.invalidate_shader_data_cache();
                                            }
                                            InlineFifoKind::Break => unreachable!(),
                                        }
                                    }
                                    if let Some(t) = reg_t0 {
                                        let ns = sub0_outlier_diag::scale_and_track_reg(
                                            u64::try_from(t.elapsed().as_nanos())
                                                .unwrap_or(u64::MAX),
                                        );
                                        sub0_diag::record_reg_bucket_weighted(
                                            sub0_diag::REG_SIDE_EFF,
                                            64,
                                            ns,
                                        );
                                        sub0_diag::record_side_eff_site(method, span, 0xFE, 64, ns);
                                    }
                                    index += 1 + count;
                                    continue;
                                }
                            }
                        }
                    }
                    if diag {
                        sub0_diag::record_lt_engine_method(method);
                    }
                    break_reason = sub0_diag::REASON_LT_ENGINE;
                    break;
                };

                if header.sec_op() == SecOp::ImmdDataMethod {
                    let value = header.immd_data();
                    let reg_t0 = (diag && {
                        let n = reg_sample;
                        reg_sample = n.wrapping_add(1);
                        (n & 63) == 0
                    })
                    .then(std::time::Instant::now);
                    let reg_bucket = match REGISTER_CLASS[method] {
                        CLASS_PLAIN => {
                            Self::write_plain_one_direct(
                                &mut self.state,
                                &mut self.state_updater,
                                &mut local_dirty,
                                shadow_mode,
                                method,
                                value,
                            );
                            sub0_diag::REG_PLAIN
                        }
                        CLASS_SIDE_EFFECT => {
                            Self::write_plain_one_direct(
                                &mut self.state,
                                &mut self.state_updater,
                                &mut local_dirty,
                                shadow_mode,
                                method,
                                value,
                            );
                            self.run_side_effect(method * 4);
                            sub0_diag::REG_SIDE_EFF
                        }
                        CLASS_UBO_BIND => {
                            let stage = (method - UNIFORM_BUFFER_BIND_VERTEX_METHOD) >> 3;
                            let argument =
                                if shadow_mode == SetMmeShadowRamControlMode::MethodReplay {
                                    let byte_off = (method * 4) as i32;
                                    self.state.write(byte_off, value);
                                    self.state.read(byte_off)
                                } else {
                                    self.write_tracked_reg_no_replay(method, value, shadow_mode);
                                    value
                                };
                            let ub = self.uniform_buffer_state();
                            let (mm, bm, bc, _) = fast_deps.get();
                            if (argument & 1) == 0 {
                                self.cb_updater.bind_stage(stage, argument, ub, mm, bm, bc);
                            } else {
                                self.cb_updater.bind_stage_enabled_direct(
                                    stage,
                                    ((argument >> 4) & 0x1f) as usize,
                                    ub.address.pack(),
                                    u64::from(ub.size as u32),
                                    mm,
                                    bm,
                                    bc,
                                );
                            }
                            sub0_diag::REG_UBO_BIND
                        }
                        CLASS_UBO_UPDATE => {
                            let t0 = (ubo_ns.is_some() && {
                                let n = ubo_sample;
                                ubo_sample = n.wrapping_add(1);
                                (n & 63) == 0
                            })
                            .then(std::time::Instant::now);
                            active_ubo_mru.clear();
                            active_ubo_gens.0 = u64::MAX;
                            pb_gens_dirty = true;
                            if shadow_mode == SetMmeShadowRamControlMode::MethodReplay {
                                let byte_off = (method * 4) as i32;
                                self.state.write(byte_off, value);
                                let argument = self.state.read(byte_off);
                                let (mm, _, bc, _) = fast_deps.get();
                                self.constant_buffer_update(argument, mm, bc);
                            } else {
                                let word = [value];
                                self.constant_buffer_update_packet_no_replay(
                                    SecOp::ImmdDataMethod,
                                    method,
                                    &word,
                                    shadow_mode,
                                    fast_deps,
                                );
                            }
                            if let (Some(t), Some(acc)) = (t0, ubo_ns.as_deref_mut()) {
                                *acc = acc.saturating_add(scale_sub0_sampled_ns(
                                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                ));
                            }
                            sub0_diag::REG_UBO_UPD
                        }
                        CLASS_ROOT_TABLE => {
                            let handled = self.try_write_fast_with_deps(
                                (method * 4) as i32,
                                value,
                                fast_deps,
                            );
                            debug_assert!(handled);
                            sub0_diag::REG_ROOT_TBL
                        }
                        class @ (CLASS_DRAW | CLASS_REPORT) => {
                            if class == CLASS_REPORT {
                                if fast_deps.report_deps().is_none() {
                                    break_reason = sub0_diag::REASON_OTHER;
                                    break;
                                }
                                if method == SEMAPHORE_CONTROL_METHOD {
                                    let byte_off = (SEMAPHORE_CONTROL_METHOD * 4) as i32;
                                    let argument = if shadow_mode
                                        == SetMmeShadowRamControlMode::MethodReplay
                                    {
                                        self.state.write(byte_off, value);
                                        self.state.read(byte_off)
                                    } else {
                                        self.write_tracked_reg_no_replay(
                                            SEMAPHORE_CONTROL_METHOD,
                                            value,
                                            shadow_mode,
                                        );
                                        value
                                    };
                                    let address = self.state.field::<GpuVa>(offset_of!(
                                        ThreedClassState,
                                        semaphore_address
                                    ));
                                    let payload = self.state.field::<i32>(offset_of!(
                                        ThreedClassState,
                                        semaphore_payload
                                    ));
                                    let gpu_va = address.pack();
                                    let op = (argument & 3) as u32;
                                    let report_type = ((argument >> 23) & 0x1f) as u32;
                                    if self.flush_ubo_for_report(fast_deps, gpu_va, op, report_type)
                                    {
                                        active_ubo_mru.clear();
                                        active_ubo_gens.0 = u64::MAX;
                                    }
                                    let zero_draw_mask = self.report_counter_fast_mask();
                                    if let Some((mm, gw, rt_scale)) = fast_deps.report_deps() {
                                        semaphore_updater::report_with_cache_and_zero_draw(
                                            &self.context,
                                            mm,
                                            gw,
                                            &mut self.report_page_cache,
                                            argument,
                                            address,
                                            payload,
                                            rt_scale,
                                            zero_draw_mask,
                                        );
                                    }
                                    self.note_report_op_if_counter(gpu_va, op, report_type);
                                } else {
                                    // `AMPERE_REPORT_SEMAPHORE_EXECUTE` (`0x5a`) lies below
                                    // `SHADOW_TRACKED_START_METHOD` (`0x80`), so writes always
                                    // bypass shadow RAM even in `MethodReplay` mode.
                                    let (regs_ptr, _, _) = self.state.window_pointers();
                                    // SAFETY: `method == AMPERE_REPORT_SEMAPHORE_EXECUTE / 4 < REGISTER_COUNT`.
                                    unsafe {
                                        *regs_ptr.add(method) = value;
                                    }
                                    let payload_lo = self
                                        .state
                                        .field::<u32>(AMPERE_REPORT_SEMAPHORE_PAYLOAD_LOWER);
                                    let payload_hi = self
                                        .state
                                        .field::<u32>(AMPERE_REPORT_SEMAPHORE_PAYLOAD_UPPER);
                                    let addr_lo = self
                                        .state
                                        .field::<u32>(AMPERE_REPORT_SEMAPHORE_ADDRESS_LOWER);
                                    let addr_hi = self
                                        .state
                                        .field::<u32>(AMPERE_REPORT_SEMAPHORE_ADDRESS_UPPER)
                                        & 0x1_FFFF;
                                    let gpu_va = (u64::from(addr_hi) << 32) | u64::from(addr_lo);
                                    let exec = value as u32;
                                    let op = exec & 3;
                                    let report_type = (exec >> 7) & 0x1f;
                                    if self.flush_ubo_for_report(fast_deps, gpu_va, op, report_type)
                                    {
                                        active_ubo_mru.clear();
                                        active_ubo_gens.0 = u64::MAX;
                                    }
                                    let zero_draw_mask = self.report_counter_fast_mask();
                                    if let Some((mm, gw, rt_scale)) = fast_deps.report_deps() {
                                        semaphore_updater::report_ampere_with_cache_and_zero_draw(
                                            &self.context,
                                            mm,
                                            gw,
                                            &mut self.report_page_cache,
                                            value,
                                            gpu_va,
                                            payload_lo,
                                            payload_hi,
                                            rt_scale,
                                            false,
                                            zero_draw_mask,
                                        );
                                    }
                                    self.note_report_op_if_counter(gpu_va, op, report_type);
                                }
                            } else {
                                active_ubo_mru.clear();
                                active_ubo_gens.0 = u64::MAX;
                                let Some(mut deps) = fast_deps.full() else {
                                    break_reason = sub0_diag::REASON_OTHER;
                                    break;
                                };
                                if shadow_mode != SetMmeShadowRamControlMode::MethodReplay
                                    && method == DRAW_BEGIN_METHOD
                                {
                                    self.write_tracked_reg_no_replay(
                                        DRAW_BEGIN_METHOD,
                                        value,
                                        shadow_mode,
                                    );
                                    if deferred_draws {
                                        self.note_draw_for_counters();
                                        Self::flush_local_dirty(
                                            &mut self.state_updater,
                                            core::mem::take(&mut local_dirty),
                                        );
                                    }
                                    let (mut engine, dm) =
                                        self.engine_parts(fifo_class.as_deref_mut());
                                    dm.draw_begin(&mut engine, &mut deps, value);
                                    if deferred_draws {
                                        self.maybe_sync_readback_after_draw();
                                    }
                                } else if shadow_mode != SetMmeShadowRamControlMode::MethodReplay
                                    && method == DRAW_END_METHOD
                                {
                                    self.write_tracked_reg_no_replay(
                                        DRAW_END_METHOD,
                                        value,
                                        shadow_mode,
                                    );
                                    self.note_draw_for_counters();
                                    Self::flush_local_dirty(
                                        &mut self.state_updater,
                                        core::mem::take(&mut local_dirty),
                                    );
                                    let (mut engine, dm) =
                                        self.engine_parts(fifo_class.as_deref_mut());
                                    dm.draw_end(&mut engine, &mut deps, value);
                                    self.maybe_sync_readback_after_draw();
                                } else {
                                    Self::flush_local_dirty(
                                        &mut self.state_updater,
                                        core::mem::take(&mut local_dirty),
                                    );
                                    self.write_full_deps(
                                        (method * 4) as i32,
                                        value,
                                        fifo_class.as_deref_mut(),
                                        &mut deps,
                                    );
                                }
                                if !pb_gens_dirty
                                    && self.pb_burst_cache.needs_dirty_after_op(
                                        deps.buffer_cache.structure_generation(),
                                        deps.texture_cache.generation(),
                                        deps.buffer_cache.gpu_mod_generation(),
                                        deps.buffer_cache.removal_generation(),
                                    )
                                {
                                    pb_gens_dirty = true;
                                }
                                deferred_draws = self.has_deferred_draws();
                                can_inline_macros =
                                    allow_inline_macros && !deferred_draws && fifo_class.is_some();
                            }
                            if let Some(t) = reg_t0 {
                                let ns = sub0_outlier_diag::scale_and_track_reg(
                                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                );
                                if class == CLASS_REPORT {
                                    sub0_diag::record_reg_bucket_weighted(
                                        sub0_diag::REG_REPORT,
                                        64,
                                        ns,
                                    );
                                } else {
                                    sub0_diag::record_reg_bucket_weighted(
                                        sub0_diag::REG_FULL_DEPS,
                                        64,
                                        ns,
                                    );
                                    sub0_diag::record_full_deps_site(method, 0, class, 64, ns);
                                }
                            }
                            if class == CLASS_REPORT && blocked_acquire_ready() {
                                if self.cb_updater.has_pending_dirty() {
                                    let (mm, _, bc, _) = fast_deps.get();
                                    self.cb_updater.flush_ubo_dirty(mm, bc);
                                }
                                index += 1;
                                released = true;
                                break_reason = sub0_diag::REASON_SEM_YIELD;
                                break;
                            }
                            index += 1;
                            continue;
                        }
                        _ => {
                            break_reason = sub0_diag::REASON_NEEDS_DEPS;
                            break;
                        }
                    };
                    if let Some(t) = reg_t0 {
                        let ns = sub0_outlier_diag::scale_and_track_reg(
                            u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                        );
                        sub0_diag::record_reg_bucket_weighted(reg_bucket, 64, ns);
                        if reg_bucket == sub0_diag::REG_SIDE_EFF {
                            sub0_diag::record_side_eff_site(method, 0, 0xFD, 64, ns);
                        }
                    }
                    index += 1;
                    continue;
                }

                let count = header.method_count() as usize;
                // Number of distinct registers the packet touches.
                let span = match header.sec_op() {
                    SecOp::IncMethod => count,
                    SecOp::NonIncMethod => count.min(1),
                    SecOp::OneInc => count.min(2),
                    _ => {
                        break_reason = sub0_diag::REASON_OTHER;
                        break;
                    }
                };
                if method + span > method_end {
                    break_reason = sub0_diag::REASON_OTHER;
                    break;
                }
                let Some(data) = words.get(index + 1..index + 1 + count) else {
                    incomp_sub = Some(sub0_diag::INCOMP_REG_PKT);
                    break_reason = sub0_diag::REASON_INCOMPLETE_PKT;
                    break;
                };
                let class = if span == 1 {
                    REGISTER_CLASS[method]
                } else if span == 2 {
                    REGISTER_CLASS[method] | REGISTER_CLASS[method + 1]
                } else if span == 3 {
                    REGISTER_CLASS[method] | REGISTER_CLASS[method + 1] | REGISTER_CLASS[method + 2]
                } else if span == 4 {
                    REGISTER_CLASS[method]
                        | REGISTER_CLASS[method + 1]
                        | REGISTER_CLASS[method + 2]
                        | REGISTER_CLASS[method + 3]
                } else {
                    REGISTER_CLASS[method..method + span]
                        .iter()
                        .fold(CLASS_PLAIN, |all, &class| all | class)
                };
                if class & CLASS_NEEDS_DEPS != 0 {
                    break_reason = sub0_diag::REASON_NEEDS_DEPS;
                    break;
                }

                let reg_t0 = (diag && {
                    let n = reg_sample;
                    reg_sample = n.wrapping_add(1);
                    (n & 63) == 0
                })
                .then(std::time::Instant::now);
                let reg_bucket = if class == CLASS_PLAIN {
                    if data.len() == 1 {
                        Self::write_plain_one_direct(
                            &mut self.state,
                            &mut self.state_updater,
                            &mut local_dirty,
                            shadow_mode,
                            method,
                            data[0],
                        );
                    } else {
                        match header.sec_op() {
                            SecOp::IncMethod => {
                                Self::write_plain_inc_direct(
                                    &mut self.state,
                                    &mut self.state_updater,
                                    &mut local_dirty,
                                    shadow_mode,
                                    method,
                                    data,
                                );
                            }
                            SecOp::NonIncMethod => {
                                Self::write_plain_non_inc_direct(
                                    &mut self.state,
                                    &mut self.state_updater,
                                    &mut local_dirty,
                                    shadow_mode,
                                    method,
                                    data,
                                );
                            }
                            SecOp::OneInc => {
                                if let Some((&first, rest)) = data.split_first() {
                                    Self::write_plain_one_direct(
                                        &mut self.state,
                                        &mut self.state_updater,
                                        &mut local_dirty,
                                        shadow_mode,
                                        method,
                                        first,
                                    );
                                    Self::write_plain_non_inc_direct(
                                        &mut self.state,
                                        &mut self.state_updater,
                                        &mut local_dirty,
                                        shadow_mode,
                                        method + 1,
                                        rest,
                                    );
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                    sub0_diag::REG_PLAIN
                } else if class == CLASS_UBO_UPDATE
                    && method < UNIFORM_BUFFER_UPDATE_DATA_END_METHOD
                    && method + span <= UNIFORM_BUFFER_UPDATE_DATA_END_METHOD
                    && (shadow_mode != SetMmeShadowRamControlMode::MethodReplay
                        || method >= UNIFORM_BUFFER_UPDATE_DATA_METHOD)
                {
                    active_ubo_mru.clear();
                    active_ubo_gens.0 = u64::MAX;
                    pb_gens_dirty = true;
                    // `UNIFORM_BUFFER_UPDATE_DATA` (`0x8e4..0x8f4`) burst,
                    // optionally prefixed by plain `UniformBufferState` writes
                    // (`Inc(0x8e0, 4+N)` or `OneInc(0x8e3, 1+N)`): write any
                    // leading header registers directly, then bulk-upload all
                    // trailing UBO data words in one `update_bulk_at`.
                    if method >= UNIFORM_BUFFER_STATE_METHOD
                        && shadow_mode != SetMmeShadowRamControlMode::MethodReplay
                    {
                        let t0 = (ubo_ns.is_some() && {
                            let n = ubo_sample;
                            ubo_sample = n.wrapping_add(1);
                            (n & 63) == 0
                        })
                        .then(std::time::Instant::now);
                        self.constant_buffer_update_packet_no_replay(
                            header.sec_op(),
                            method,
                            data,
                            shadow_mode,
                            fast_deps,
                        );
                        if let (Some(t), Some(acc)) = (t0, ubo_ns.as_deref_mut()) {
                            *acc = acc.saturating_add(scale_sub0_sampled_ns(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            ));
                        }
                    } else {
                        let tail = if method < UNIFORM_BUFFER_UPDATE_DATA_METHOD {
                            let hdr_len =
                                (UNIFORM_BUFFER_UPDATE_DATA_METHOD - method).min(data.len());
                            Self::write_plain_inc_direct(
                                &mut self.state,
                                &mut self.state_updater,
                                &mut local_dirty,
                                shadow_mode,
                                method,
                                &data[..hdr_len],
                            );
                            &data[hdr_len..]
                        } else {
                            data
                        };
                        if !tail.is_empty() {
                            let (mm, _, bc, _) = fast_deps.get();
                            let t0 = (ubo_ns.is_some() && {
                                let n = ubo_sample;
                                ubo_sample = n.wrapping_add(1);
                                (n & 63) == 0
                            })
                            .then(std::time::Instant::now);
                            self.constant_buffer_update_bulk_with_mode(tail, shadow_mode, mm, bc);
                            if let (Some(t), Some(acc)) = (t0, ubo_ns.as_deref_mut()) {
                                *acc = acc.saturating_add(scale_sub0_sampled_ns(
                                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                ));
                            }
                        }
                    }
                    sub0_diag::REG_UBO_UPD
                } else if class & CLASS_FULL_DEPS != 0 {
                    let report_fast = if class == CLASS_REPORT
                        && header.sec_op() == SecOp::IncMethod
                        && method == SEMAPHORE_ADDRESS_METHOD
                        && data.len() == 4
                        && shadow_mode != SetMmeShadowRamControlMode::MethodReplay
                    {
                        if fast_deps.report_deps().is_none() {
                            break_reason = sub0_diag::REASON_OTHER;
                            break;
                        }
                        // Fast path for `Inc(0x6c0, 4)` (`semaphore_address`,
                        // `semaphore_payload`, `semaphore_control`): bypasses
                        // `fast_deps.full()` (zero shared-cache lock unless a
                        // release/syncpt actually needs UBO flush).
                        let (regs_ptr, shadow_ptr, _) = self.state.window_pointers();
                        let track_shadow =
                            shadow_mode != SetMmeShadowRamControlMode::MethodPassthrough;
                        // SAFETY: `SEMAPHORE_ADDRESS_METHOD..+4` is compile-time
                        // verified inside `SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END`.
                        unsafe {
                            *regs_ptr.add(SEMAPHORE_ADDRESS_METHOD) = data[0];
                            *regs_ptr.add(SEMAPHORE_ADDRESS_METHOD + 1) = data[1];
                            *regs_ptr.add(SEMAPHORE_ADDRESS_METHOD + 2) = data[2];
                            *regs_ptr.add(SEMAPHORE_ADDRESS_METHOD + 3) = data[3];
                            if track_shadow {
                                *shadow_ptr.add(SEMAPHORE_ADDRESS_METHOD) = data[0];
                                *shadow_ptr.add(SEMAPHORE_ADDRESS_METHOD + 1) = data[1];
                                *shadow_ptr.add(SEMAPHORE_ADDRESS_METHOD + 2) = data[2];
                                *shadow_ptr.add(SEMAPHORE_ADDRESS_METHOD + 3) = data[3];
                            }
                        }
                        let address = GpuVa {
                            high: data[0] as u32,
                            low: data[1] as u32,
                        };
                        let gpu_va = address.pack();
                        let op = (data[3] & 3) as u32;
                        let report_type = ((data[3] >> 23) & 0x1f) as u32;
                        if self.flush_ubo_for_report(fast_deps, gpu_va, op, report_type) {
                            active_ubo_mru.clear();
                            active_ubo_gens.0 = u64::MAX;
                        }
                        let zero_draw_mask = self.report_counter_fast_mask();
                        if let Some((mm, gw, rt_scale)) = fast_deps.report_deps() {
                            semaphore_updater::report_with_cache_and_zero_draw(
                                &self.context,
                                mm,
                                gw,
                                &mut self.report_page_cache,
                                data[3],
                                address,
                                data[2],
                                rt_scale,
                                zero_draw_mask,
                            );
                        }
                        self.note_report_op_if_counter(gpu_va, op, report_type);
                        true
                    } else if class == CLASS_REPORT
                        && header.sec_op() == SecOp::IncMethod
                        && method == AMPERE_REPORT_SEMAPHORE_START
                        && data.len() == 5
                    {
                        if fast_deps.report_deps().is_none() {
                            break_reason = sub0_diag::REASON_OTHER;
                            break;
                        }
                        // Fast path for `Inc(0x56, 5)` (Ampere report semaphore
                        // payload/address/execute, below `SHADOW_TRACKED_START_METHOD`).
                        let (regs_ptr, _, _) = self.state.window_pointers();
                        // SAFETY: `AMPERE_REPORT_SEMAPHORE_START..+5` is compile-time
                        // verified below `SHADOW_TRACKED_START_METHOD <= REGISTER_COUNT`.
                        unsafe {
                            *regs_ptr.add(AMPERE_REPORT_SEMAPHORE_START) = data[0];
                            *regs_ptr.add(AMPERE_REPORT_SEMAPHORE_START + 1) = data[1];
                            *regs_ptr.add(AMPERE_REPORT_SEMAPHORE_START + 2) = data[2];
                            *regs_ptr.add(AMPERE_REPORT_SEMAPHORE_START + 3) = data[3];
                            *regs_ptr.add(AMPERE_REPORT_SEMAPHORE_START + 4) = data[4];
                        }
                        let payload_lo = data[0] as u32;
                        let payload_hi = data[1] as u32;
                        let addr_lo = data[2] as u32;
                        let addr_hi = (data[3] as u32) & 0x1_FFFF;
                        let gpu_va = (u64::from(addr_hi) << 32) | u64::from(addr_lo);
                        let exec = data[4] as u32;
                        let op = exec & 3;
                        let report_type = (exec >> 7) & 0x1f;
                        if self.flush_ubo_for_report(fast_deps, gpu_va, op, report_type) {
                            active_ubo_mru.clear();
                            active_ubo_gens.0 = u64::MAX;
                        }
                        let zero_draw_mask = self.report_counter_fast_mask();
                        if let Some((mm, gw, rt_scale)) = fast_deps.report_deps() {
                            semaphore_updater::report_ampere_with_cache_and_zero_draw(
                                &self.context,
                                mm,
                                gw,
                                &mut self.report_page_cache,
                                data[4],
                                gpu_va,
                                payload_lo,
                                payload_hi,
                                rt_scale,
                                false,
                                zero_draw_mask,
                            );
                        }
                        self.note_report_op_if_counter(gpu_va, op, report_type);
                        true
                    } else {
                        active_ubo_mru.clear();
                        active_ubo_gens.0 = u64::MAX;
                        let Some(mut deps) = fast_deps.full() else {
                            break_reason = sub0_diag::REASON_OTHER;
                            break;
                        };
                        for (i, &value) in data.iter().enumerate() {
                            let register = method + i.min(span - 1);
                            let reg_class = REGISTER_CLASS[register];
                            if reg_class == CLASS_PLAIN {
                                Self::write_plain_one_direct(
                                    &mut self.state,
                                    &mut self.state_updater,
                                    &mut local_dirty,
                                    shadow_mode,
                                    register,
                                    value,
                                );
                            } else if reg_class & CLASS_FULL_DEPS == 0 {
                                let handled = self.try_write_fast_with_deps(
                                    register as i32 * 4,
                                    value,
                                    &mut deps,
                                );
                                debug_assert!(handled, "only the others need full deps");
                            } else {
                                // Draws update all state that is dirty; reports
                                // must flush coalesced inline UBO dirty spans
                                // before `advance_sequence`.
                                if reg_class == CLASS_REPORT {
                                    if self.cb_updater.has_pending_dirty() {
                                        self.cb_updater.flush_ubo_dirty(
                                            deps.memory_manager,
                                            deps.buffer_cache,
                                        );
                                    }
                                } else {
                                    Self::flush_local_dirty(
                                        &mut self.state_updater,
                                        core::mem::take(&mut local_dirty),
                                    );
                                }
                                self.write_full_deps(
                                    register as i32 * 4,
                                    value,
                                    fifo_class.as_deref_mut(),
                                    &mut deps,
                                );
                            }
                        }
                        if !pb_gens_dirty
                            && self.pb_burst_cache.needs_dirty_after_op(
                                deps.buffer_cache.structure_generation(),
                                deps.texture_cache.generation(),
                                deps.buffer_cache.gpu_mod_generation(),
                                deps.buffer_cache.removal_generation(),
                            )
                        {
                            pb_gens_dirty = true;
                        }
                        deferred_draws = self.has_deferred_draws();
                        can_inline_macros =
                            allow_inline_macros && !deferred_draws && fifo_class.is_some();
                        false
                    };
                    if let Some(t) = reg_t0 {
                        let ns = sub0_outlier_diag::scale_and_track_reg(
                            u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                        );
                        if report_fast {
                            sub0_diag::record_reg_bucket_weighted(sub0_diag::REG_REPORT, 64, ns);
                        } else {
                            sub0_diag::record_reg_bucket_weighted(sub0_diag::REG_FULL_DEPS, 64, ns);
                            sub0_diag::record_full_deps_site(method, span, class, 64, ns);
                        }
                    }
                    if class & CLASS_REPORT != 0 && blocked_acquire_ready() {
                        if self.cb_updater.has_pending_dirty() {
                            let (mm, _, bc, _) = fast_deps.get();
                            self.cb_updater.flush_ubo_dirty(mm, bc);
                        }
                        index += 1 + count;
                        released = true;
                        break_reason = sub0_diag::REASON_SEM_YIELD;
                        break;
                    }
                    index += 1 + count;
                    continue;
                } else if class == CLASS_UBO_BIND && span == 1 {
                    // Single-stage UBO bind packet (`Inc(1)` or `NonInc(N)`): acquire
                    // deps and read `UniformBufferState` once for the entire packet.
                    let byte_off = (method * 4) as i32;
                    let stage = (method - UNIFORM_BUFFER_BIND_VERTEX_METHOD) >> 3;
                    let ub = self.uniform_buffer_state();
                    let ub_addr = ub.address.pack();
                    let ub_size = u64::from(ub.size as u32);
                    let (mm, bm, bc, _) = fast_deps.get();
                    if shadow_mode == SetMmeShadowRamControlMode::MethodReplay {
                        self.state.write(byte_off, data[0]);
                        let replayed = self.state.read(byte_off);
                        for _ in data {
                            if (replayed & 1) == 0 {
                                self.cb_updater.bind_stage(stage, replayed, ub, mm, bm, bc);
                            } else {
                                self.cb_updater.bind_stage_enabled_direct(
                                    stage,
                                    ((replayed >> 4) & 0x1f) as usize,
                                    ub_addr,
                                    ub_size,
                                    mm,
                                    bm,
                                    bc,
                                );
                            }
                        }
                    } else {
                        if let Some(&last) = data.last() {
                            self.write_tracked_reg_no_replay(method, last, shadow_mode);
                        }
                        for &value in data {
                            if (value & 1) == 0 {
                                self.cb_updater.bind_stage(stage, value, ub, mm, bm, bc);
                            } else {
                                self.cb_updater.bind_stage_enabled_direct(
                                    stage,
                                    ((value >> 4) & 0x1f) as usize,
                                    ub_addr,
                                    ub_size,
                                    mm,
                                    bm,
                                    bc,
                                );
                            }
                        }
                    }
                    sub0_diag::REG_UBO_BIND
                } else if class == CLASS_UBO_BIND {
                    // Multi-register packet spanning plain setup registers and
                    // one or more `UNIFORM_BUFFER_BIND_*` triggers.
                    let (mm, bm, bc, _) = fast_deps.get();
                    for (i, &value) in data.iter().enumerate() {
                        let reg = method + i.min(span - 1);
                        if REGISTER_CLASS[reg] == CLASS_PLAIN {
                            Self::write_plain_one_direct(
                                &mut self.state,
                                &mut self.state_updater,
                                &mut local_dirty,
                                shadow_mode,
                                reg,
                                value,
                            );
                        } else {
                            let stage = (reg - UNIFORM_BUFFER_BIND_VERTEX_METHOD) >> 3;
                            let argument =
                                if shadow_mode == SetMmeShadowRamControlMode::MethodReplay {
                                    let byte_off = (reg * 4) as i32;
                                    self.state.write(byte_off, value);
                                    self.state.read(byte_off)
                                } else {
                                    self.write_tracked_reg_no_replay(reg, value, shadow_mode);
                                    value
                                };
                            let ub = self.uniform_buffer_state();
                            if (argument & 1) == 0 {
                                self.cb_updater.bind_stage(stage, argument, ub, mm, bm, bc);
                            } else {
                                self.cb_updater.bind_stage_enabled_direct(
                                    stage,
                                    ((argument >> 4) & 0x1f) as usize,
                                    ub.address.pack(),
                                    u64::from(ub.size as u32),
                                    mm,
                                    bm,
                                    bc,
                                );
                            }
                        }
                    }
                    sub0_diag::REG_UBO_BIND
                } else if class == CLASS_ROOT_TABLE
                    && method >= AMPERE_SET_ROOT_TABLE_SELECTOR_METHOD
                    && method + span <= AMPERE_LOAD_ROOT_TABLE_METHOD + 1
                {
                    // Ampere root-table selector/load burst (`OneInc(0x141, 1+N)` or
                    // `NonInc(0x142, N)`): acquire deps once, load all words at once,
                    // and update register state once with the final word.
                    let (_, _, _, sbu) = fast_deps.get();
                    let load_words: &[i32] = if method == AMPERE_SET_ROOT_TABLE_SELECTOR_METHOD {
                        let sel_off = AMPERE_SET_ROOT_TABLE_SELECTOR as i32;
                        if header.sec_op() == SecOp::NonIncMethod {
                            if shadow_mode == SetMmeShadowRamControlMode::MethodReplay {
                                if let Some(&last) = data.last() {
                                    self.state.write(sel_off, last);
                                }
                                let replayed = self.state.read(sel_off);
                                for _ in data {
                                    sbu.set_root_table_selector(replayed as u32);
                                }
                            } else {
                                if let Some(&last) = data.last() {
                                    self.write_tracked_reg_no_replay(
                                        AMPERE_SET_ROOT_TABLE_SELECTOR_METHOD,
                                        last,
                                        shadow_mode,
                                    );
                                }
                                for &v in data {
                                    sbu.set_root_table_selector(v as u32);
                                }
                            }
                            &[]
                        } else if let Some((&sel, rest)) = data.split_first() {
                            let sel_arg = if shadow_mode == SetMmeShadowRamControlMode::MethodReplay
                            {
                                self.state.write(sel_off, sel);
                                self.state.read(sel_off)
                            } else {
                                self.write_tracked_reg_no_replay(
                                    AMPERE_SET_ROOT_TABLE_SELECTOR_METHOD,
                                    sel,
                                    shadow_mode,
                                );
                                sel
                            };
                            sbu.set_root_table_selector(sel_arg as u32);
                            rest
                        } else {
                            &[]
                        }
                    } else {
                        data
                    };
                    if let Some(&last) = load_words.last() {
                        if shadow_mode == SetMmeShadowRamControlMode::MethodReplay {
                            self.state.write(AMPERE_LOAD_ROOT_TABLE as i32, last);
                        } else {
                            self.write_tracked_reg_no_replay(
                                AMPERE_LOAD_ROOT_TABLE_METHOD,
                                last,
                                shadow_mode,
                            );
                        }
                        sbu.load_root_table_words(as_unsigned(load_words));
                    }
                    sub0_diag::REG_ROOT_TBL
                } else if class == CLASS_SIDE_EFFECT && data.len() == 1 {
                    Self::write_plain_one_direct(
                        &mut self.state,
                        &mut self.state_updater,
                        &mut local_dirty,
                        shadow_mode,
                        method,
                        data[0],
                    );
                    self.run_side_effect(method * 4);
                    sub0_diag::REG_SIDE_EFF
                } else if class == CLASS_SIDE_EFFECT
                    && header.sec_op() == SecOp::IncMethod
                    && method >= INDEX_BUFFER_STATE_METHOD
                    && method + span == INDEX_BUFFER_COUNT_METHOD + 1
                {
                    // `index_buffer_state` + `index_buffer_count` burst: all
                    // preceding registers are compile-time verified `CLASS_PLAIN`.
                    Self::write_plain_inc_direct(
                        &mut self.state,
                        &mut self.state_updater,
                        &mut local_dirty,
                        shadow_mode,
                        method,
                        data,
                    );
                    self.draw_state.draw_indexed = true;
                    sub0_diag::REG_SIDE_EFF
                } else if class == CLASS_SIDE_EFFECT
                    && span == 1
                    && shadow_mode != SetMmeShadowRamControlMode::MethodReplay
                    && matches!(method * 4, VB_ELEMENT_U8 | VB_ELEMENT_U16 | VB_ELEMENT_U32)
                {
                    // Inline index stream (`NonInc(VB_ELEMENT_U8/16/32, N)`): store
                    // final word once and push all words directly to `IbStreamer`.
                    if let Some(&last) = data.last() {
                        self.state.write((method * 4) as i32, last);
                        let renderer = self.context.renderer();
                        match method * 4 {
                            VB_ELEMENT_U8 => {
                                for &w in data {
                                    self.draw_state.ib_streamer.vb_element_u8(renderer, w);
                                }
                            }
                            VB_ELEMENT_U16 => {
                                for &w in data {
                                    self.draw_state.ib_streamer.vb_element_u16(renderer, w);
                                }
                            }
                            VB_ELEMENT_U32 => {
                                for &w in data {
                                    self.draw_state.ib_streamer.vb_element_u32(renderer, w);
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                    sub0_diag::REG_SIDE_EFF
                } else {
                    for (i, &value) in data.iter().enumerate() {
                        let register = method + i.min(span - 1);
                        let reg_class = REGISTER_CLASS[register];
                        if reg_class == CLASS_PLAIN {
                            Self::write_plain_one_direct(
                                &mut self.state,
                                &mut self.state_updater,
                                &mut local_dirty,
                                shadow_mode,
                                register,
                                value,
                            );
                        } else if reg_class == CLASS_SIDE_EFFECT {
                            Self::write_plain_one_direct(
                                &mut self.state,
                                &mut self.state_updater,
                                &mut local_dirty,
                                shadow_mode,
                                register,
                                value,
                            );
                            self.run_side_effect(register * 4);
                        } else {
                            let handled = self.try_write_fast_with_deps(
                                register as i32 * 4,
                                value,
                                fast_deps,
                            );
                            debug_assert!(handled, "burst was classified as not needing full deps");
                        }
                    }
                    sub0_diag::REG_SIDE_EFF
                };
                if let Some(t) = reg_t0 {
                    let ns = sub0_outlier_diag::scale_and_track_reg(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                    sub0_diag::record_reg_bucket_weighted(reg_bucket, 64, ns);
                    if reg_bucket == sub0_diag::REG_SIDE_EFF {
                        sub0_diag::record_side_eff_site(method, span, class, 64, ns);
                    }
                }
                index += 1 + count;
            }

            if index > entry_start_idx {
                any_consumed = true;
            }
            if matches!(entry_action, EntryAction::Break)
                && !released
                && index == words.len()
                && feed.is_some()
            {
                entry_action = EntryAction::AdvanceEnd;
            }

            // `words` borrow of `feed` ends here before mutably advancing `feed`.
            match entry_action {
                EntryAction::FusedDrawElementsIndirect5 {
                    macro_index,
                    arg0_va,
                    arg0,
                } => {
                    let Some(feed_ref) = feed.as_deref_mut() else {
                        incomp_sub = Some(sub0_diag::INCOMP_NO_FEED);
                        break_reason = sub0_diag::REASON_INCOMPLETE_PKT;
                        break;
                    };
                    if self.cb_updater.has_staged_data() {
                        pb_gens_dirty = true;
                        if let Some(deps) = fast_deps.full() {
                            let tex_cache = &*deps.texture_cache;
                            let tex_gen = tex_cache.generation();
                            let mut has_tex_overlap =
                                |p: u64| tex_cache.has_overlap_range(p, 0x1000);
                            self.cb_updater.flush_ubo_dirty_with_tex(
                                deps.memory_manager,
                                deps.buffer_cache,
                                Some((tex_gen, &mut has_tex_overlap)),
                            );
                        } else {
                            let (mm, _, bc, _) = fast_deps.get();
                            self.flush_ubo_dirty(mm, bc);
                        }
                    }
                    let mut ind_words = [0i32; 5];
                    if let Some(ind_va) = feed_ref.peek_and_pop_split_words_small(5, &mut ind_words)
                    {
                        advanced_entries += 1;
                        any_consumed = true;
                        index = 0;
                        let fc = fifo_class
                            .as_deref_mut()
                            .expect("fifo_class present for fused split DrawElementsIndirect");
                        self.execute_split_draw_elements_indirect_5(
                            fast_deps,
                            fc,
                            macro_index,
                            arg0_va,
                            arg0,
                            ind_va,
                            ind_words,
                            &mut local_dirty,
                            &mut pb_gens_dirty,
                            &mut active_ubo_mru,
                            &mut active_ubo_gens,
                            diag,
                            &mut hle_sample,
                        );
                        deferred_draws = self.has_deferred_draws();
                        can_inline_macros =
                            allow_inline_macros && !deferred_draws && fifo_class.is_some();
                        entry_action = EntryAction::AdvanceEnd;
                    } else {
                        pending_split = Some(PendingSplit::RestArgs {
                            hle_fn: MacroHleFunctionName::DrawElementsIndirect,
                            macro_index,
                            arg0_va,
                            arg0,
                            rem: 5,
                        });
                        entry_action = EntryAction::AdvanceSplit {
                            skip_flush: true,
                            rem: 5,
                        };
                    }
                }
                EntryAction::FusedDrawArraysIndirect4 {
                    hle_fn,
                    macro_index,
                    arg0_va,
                    arg0,
                } => {
                    let Some(feed_ref) = feed.as_deref_mut() else {
                        incomp_sub = Some(sub0_diag::INCOMP_NO_FEED);
                        break_reason = sub0_diag::REASON_INCOMPLETE_PKT;
                        break;
                    };
                    if self.cb_updater.has_staged_data() {
                        pb_gens_dirty = true;
                        if let Some(deps) = fast_deps.full() {
                            let tex_cache = &*deps.texture_cache;
                            let tex_gen = tex_cache.generation();
                            let mut has_tex_overlap =
                                |p: u64| tex_cache.has_overlap_range(p, 0x1000);
                            self.cb_updater.flush_ubo_dirty_with_tex(
                                deps.memory_manager,
                                deps.buffer_cache,
                                Some((tex_gen, &mut has_tex_overlap)),
                            );
                        } else {
                            let (mm, _, bc, _) = fast_deps.get();
                            self.flush_ubo_dirty(mm, bc);
                        }
                    }
                    let mut ind_words = [0i32; 5];
                    if let Some(ind_va) = feed_ref.peek_and_pop_split_words_small(4, &mut ind_words)
                    {
                        advanced_entries += 1;
                        any_consumed = true;
                        index = 0;
                        let fc = fifo_class
                            .as_deref_mut()
                            .expect("fifo_class present for fused split DrawArraysIndirect");
                        self.execute_split_draw_arrays_indirect_4(
                            fast_deps,
                            fc,
                            hle_fn,
                            macro_index,
                            arg0_va,
                            arg0,
                            ind_va,
                            [ind_words[0], ind_words[1], ind_words[2], ind_words[3]],
                            &mut local_dirty,
                            &mut pb_gens_dirty,
                            &mut active_ubo_mru,
                            &mut active_ubo_gens,
                            diag,
                            &mut hle_sample,
                        );
                        deferred_draws = self.has_deferred_draws();
                        can_inline_macros =
                            allow_inline_macros && !deferred_draws && fifo_class.is_some();
                        entry_action = EntryAction::AdvanceEnd;
                    } else {
                        pending_split = Some(PendingSplit::RestArgs {
                            hle_fn,
                            macro_index,
                            arg0_va,
                            arg0,
                            rem: 4,
                        });
                        entry_action = EntryAction::AdvanceSplit {
                            skip_flush: true,
                            rem: 4,
                        };
                    }
                }
                EntryAction::FusedAmpereDrawMeshTasksIndirect2 { macro_index } => {
                    let Some(feed_ref) = feed.as_deref_mut() else {
                        incomp_sub = Some(sub0_diag::INCOMP_NO_FEED);
                        break_reason = sub0_diag::REASON_INCOMPLETE_PKT;
                        break;
                    };
                    if self.cb_updater.has_staged_data() {
                        pb_gens_dirty = true;
                        if let Some(deps) = fast_deps.full() {
                            let tex_cache = &*deps.texture_cache;
                            let tex_gen = tex_cache.generation();
                            let mut has_tex_overlap =
                                |p: u64| tex_cache.has_overlap_range(p, 0x1000);
                            self.cb_updater.flush_ubo_dirty_with_tex(
                                deps.memory_manager,
                                deps.buffer_cache,
                                Some((tex_gen, &mut has_tex_overlap)),
                            );
                        } else {
                            let (mm, _, bc, _) = fast_deps.get();
                            self.flush_ubo_dirty(mm, bc);
                        }
                    }
                    let mut ind_words = [0i32; 5];
                    if let Some(ind_va) = feed_ref.peek_and_pop_split_words_small(2, &mut ind_words)
                    {
                        advanced_entries += 1;
                        any_consumed = true;
                        index = 0;
                        let fc = fifo_class.as_deref_mut().expect(
                            "fifo_class present for fused split AmpereDrawMeshTasksIndirect",
                        );
                        self.execute_split_ampere_draw_mesh_tasks_indirect_2(
                            fast_deps,
                            fc,
                            macro_index,
                            ind_va,
                            [ind_words[0], ind_words[1]],
                            &mut local_dirty,
                            &mut pb_gens_dirty,
                            &mut active_ubo_mru,
                            &mut active_ubo_gens,
                            diag,
                            &mut hle_sample,
                        );
                        deferred_draws = self.has_deferred_draws();
                        can_inline_macros =
                            allow_inline_macros && !deferred_draws && fifo_class.is_some();
                        entry_action = EntryAction::AdvanceEnd;
                    } else {
                        pending_split = Some(PendingSplit::AllArgs {
                            hle_fn: MacroHleFunctionName::AmpereDrawMeshTasksIndirect,
                            macro_index,
                            count: 2,
                        });
                        entry_action = EntryAction::AdvanceSplit {
                            skip_flush: true,
                            rem: 2,
                        };
                    }
                }
                _ => {}
            }

            match entry_action {
                EntryAction::Break
                | EntryAction::FusedDrawElementsIndirect5 { .. }
                | EntryAction::FusedDrawArraysIndirect4 { .. }
                | EntryAction::FusedAmpereDrawMeshTasksIndirect2 { .. } => break,
                EntryAction::AdvanceEnd => {
                    let Some(feed_ref) = feed.as_deref_mut() else {
                        break;
                    };
                    let adv_t0 = (diag && {
                        let n = reg_sample;
                        reg_sample = n.wrapping_add(1);
                        (n & 63) == 0
                    })
                    .then(std::time::Instant::now);
                    let fast_pages =
                        self.resolve_pb_pages_for_advance(&mut pb_gens_dirty, fast_deps);
                    let ok = match feed_ref.try_advance_sub0_step_same_page(false, 0, &fast_pages) {
                        Sub0AdvanceStep::Stop => false,
                        Sub0AdvanceStep::Advanced => true,
                        Sub0AdvanceStep::AdvancedSamePage(page_idx) => {
                            let is_strict = self.pb_burst_cache.promote_hit(page_idx);
                            if diag {
                                sub0_diag::record_pb_clean(true);
                                pb_clean_diag::record_hit(is_strict);
                            }
                            true
                        }
                        Sub0AdvanceStep::NeedsCleanCheck {
                            entry_address,
                            entry_count,
                        } => {
                            let mut multi_hosts = [0usize; MAX_PB_CLEAN_MULTI_PAGES];
                            match self.is_pb_range_clean_pa(
                                entry_address,
                                (entry_count as usize) * 4,
                                fast_deps,
                                diag,
                                &mut multi_hosts,
                            ) {
                                Some(PbCleanHit::Single {
                                    pa,
                                    host,
                                    whole_page,
                                }) => {
                                    let is_whole = whole_page.is_some();
                                    if let Some(entry) = whole_page {
                                        if !self
                                            .pb_burst_cache
                                            .record_in_place(entry, !pb_gens_dirty)
                                        {
                                            pb_gens_dirty = true;
                                        }
                                    }
                                    feed_ref.commit_advance_sub0_lazy(pa, host, is_whole);
                                    true
                                }
                                Some(PbCleanHit::TwoPage {
                                    pa0,
                                    host0,
                                    pa1,
                                    host1,
                                    page1_whole,
                                }) => {
                                    if let Some(entry) = page1_whole {
                                        if !self
                                            .pb_burst_cache
                                            .record_in_place(entry, !pb_gens_dirty)
                                        {
                                            pb_gens_dirty = true;
                                        }
                                    }
                                    feed_ref
                                        .commit_advance_sub0_lazy_two_page(pa0, host0, pa1, host1);
                                    true
                                }
                                Some(PbCleanHit::MultiPage {
                                    page_count,
                                    contiguous,
                                    last_page_whole,
                                }) => {
                                    if let Some(entry) = last_page_whole {
                                        if !self
                                            .pb_burst_cache
                                            .record_in_place(entry, !pb_gens_dirty)
                                        {
                                            pb_gens_dirty = true;
                                        }
                                    }
                                    feed_ref.commit_advance_sub0_lazy_multi_page(
                                        &multi_hosts[..usize::from(page_count)],
                                        contiguous,
                                    );
                                    true
                                }
                                Some(PbCleanHit::ContiguousSpan {
                                    host_base,
                                    flushed_staged,
                                }) => {
                                    if flushed_staged {
                                        pb_gens_dirty = true;
                                    }
                                    feed_ref.commit_advance_sub0_lazy_contiguous_span(host_base);
                                    true
                                }
                                Some(PbCleanHit::Uncached) => {
                                    self.pb_burst_cache.validated = false;
                                    pb_gens_dirty = true;
                                    feed_ref.commit_advance_sub0_lazy(
                                        crate::memory::PTE_UNMAPPED,
                                        0,
                                        false,
                                    );
                                    true
                                }
                                None => false,
                            }
                        }
                    };
                    if let Some(t) = adv_t0 {
                        sub0_diag::record_reg_bucket_weighted(
                            sub0_diag::REG_ADVANCE,
                            64,
                            sub0_outlier_diag::scale_and_track_reg(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            ),
                        );
                    }
                    if ok {
                        advanced_entries += 1;
                        index = 0;
                        continue;
                    }
                    break_reason = sub0_diag::REASON_END_OF_CB;
                    break;
                }
                EntryAction::AdvanceSplit { skip_flush, rem } => {
                    let Some(feed_ref) = feed.as_deref_mut() else {
                        incomp_sub = Some(sub0_diag::INCOMP_NO_FEED);
                        break_reason = sub0_diag::REASON_INCOMPLETE_PKT;
                        break;
                    };
                    let adv_t0 = (diag && {
                        let n = reg_sample;
                        reg_sample = n.wrapping_add(1);
                        (n & 63) == 0
                    })
                    .then(std::time::Instant::now);
                    if skip_flush && self.cb_updater.has_staged_data() {
                        pb_gens_dirty = true;
                        if let Some(deps) = fast_deps.full() {
                            let tex_cache = &*deps.texture_cache;
                            let tex_gen = tex_cache.generation();
                            let mut has_tex_overlap =
                                |p: u64| tex_cache.has_overlap_range(p, 0x1000);
                            self.cb_updater.flush_ubo_dirty_with_tex(
                                deps.memory_manager,
                                deps.buffer_cache,
                                Some((tex_gen, &mut has_tex_overlap)),
                            );
                        } else {
                            let (mm, _, bc, _) = fast_deps.get();
                            self.flush_ubo_dirty(mm, bc);
                        }
                    }
                    const EMPTY_PB_PAGES: [(u64, usize); BURST_PB_CLEAN_PAGES] =
                        [(u64::MAX, 0); BURST_PB_CLEAN_PAGES];
                    let fast_pages;
                    let pages_ref = if skip_flush {
                        &EMPTY_PB_PAGES
                    } else {
                        fast_pages =
                            self.resolve_pb_pages_for_advance(&mut pb_gens_dirty, fast_deps);
                        &fast_pages
                    };
                    let ok = match feed_ref
                        .try_advance_sub0_step_same_page(skip_flush, rem, pages_ref)
                    {
                        Sub0AdvanceStep::Stop => false,
                        Sub0AdvanceStep::Advanced => true,
                        Sub0AdvanceStep::AdvancedSamePage(page_idx) => {
                            let is_strict = self.pb_burst_cache.promote_hit(page_idx);
                            if diag {
                                sub0_diag::record_pb_clean(true);
                                pb_clean_diag::record_hit(is_strict);
                            }
                            true
                        }
                        Sub0AdvanceStep::NeedsCleanCheck {
                            entry_address,
                            entry_count,
                        } => {
                            let mut multi_hosts = [0usize; MAX_PB_CLEAN_MULTI_PAGES];
                            match self.is_pb_range_clean_pa(
                                entry_address,
                                (entry_count as usize) * 4,
                                fast_deps,
                                diag,
                                &mut multi_hosts,
                            ) {
                                Some(PbCleanHit::Single {
                                    pa,
                                    host,
                                    whole_page,
                                }) => {
                                    let is_whole = whole_page.is_some();
                                    if let Some(entry) = whole_page {
                                        if !self
                                            .pb_burst_cache
                                            .record_in_place(entry, !pb_gens_dirty)
                                        {
                                            pb_gens_dirty = true;
                                        }
                                    }
                                    feed_ref.commit_advance_sub0_lazy(pa, host, is_whole);
                                    true
                                }
                                Some(PbCleanHit::TwoPage {
                                    pa0,
                                    host0,
                                    pa1,
                                    host1,
                                    page1_whole,
                                }) => {
                                    if let Some(entry) = page1_whole {
                                        if !self
                                            .pb_burst_cache
                                            .record_in_place(entry, !pb_gens_dirty)
                                        {
                                            pb_gens_dirty = true;
                                        }
                                    }
                                    feed_ref
                                        .commit_advance_sub0_lazy_two_page(pa0, host0, pa1, host1);
                                    true
                                }
                                Some(PbCleanHit::MultiPage {
                                    page_count,
                                    contiguous,
                                    last_page_whole,
                                }) => {
                                    if let Some(entry) = last_page_whole {
                                        if !self
                                            .pb_burst_cache
                                            .record_in_place(entry, !pb_gens_dirty)
                                        {
                                            pb_gens_dirty = true;
                                        }
                                    }
                                    feed_ref.commit_advance_sub0_lazy_multi_page(
                                        &multi_hosts[..usize::from(page_count)],
                                        contiguous,
                                    );
                                    true
                                }
                                Some(PbCleanHit::ContiguousSpan {
                                    host_base,
                                    flushed_staged,
                                }) => {
                                    if flushed_staged {
                                        pb_gens_dirty = true;
                                    }
                                    feed_ref.commit_advance_sub0_lazy_contiguous_span(host_base);
                                    true
                                }
                                Some(PbCleanHit::Uncached) => {
                                    self.pb_burst_cache.validated = false;
                                    pb_gens_dirty = true;
                                    feed_ref.commit_advance_sub0_lazy(
                                        crate::memory::PTE_UNMAPPED,
                                        0,
                                        false,
                                    );
                                    true
                                }
                                None => false,
                            }
                        }
                    };
                    if let Some(t) = adv_t0 {
                        sub0_diag::record_reg_bucket_weighted(
                            sub0_diag::REG_ADVANCE,
                            64,
                            sub0_outlier_diag::scale_and_track_reg(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            ),
                        );
                    }
                    if ok {
                        advanced_entries += 1;
                        index = 0;
                        continue;
                    }
                    incomp_sub = Some(sub0_diag::INCOMP_ADV_FAIL);
                    break_reason = sub0_diag::REASON_INCOMPLETE_PKT;
                    break;
                }
            }
        }

        Self::flush_local_dirty(&mut self.state_updater, local_dirty);
        if diag {
            HLE_SAMPLE.with(|c| c.set(hle_sample));
            REG_SAMPLE.with(|c| c.set(reg_sample));
        }
        if ubo_ns.is_some() {
            UBO_SAMPLE.with(|c| c.set(ubo_sample));
        }
        if let Some(t0) = burst_t0 {
            if any_consumed {
                sub0_diag::record_break(break_reason);
                if let Some(sub) = incomp_sub {
                    sub0_diag::record_incomp_reason(sub);
                }
                let total_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                sub0_diag::record_sub0_total_ns(total_ns);
            }
        }
        MultiEntryBurst {
            consumed: index,
            released,
            advanced_entries,
        }
    }

    /// Writes data to the class registers and runs the register's side
    /// effect. Mirrors C# `ThreedClass.Write`: the value is stored through
    /// the shadow-RAM-aware redundancy check (writes below offset `0x200`
    /// always bypass shadow tracking -- see
    /// [`DeviceStateWithShadow::write_with_redundancy_check`]), a changed
    /// value marks the register dirty on the state updater, then the C#
    /// `RwCallback` table is dispatched with the *stored* value (in
    /// `MethodReplay` shadow mode the callback observes the replayed shadow
    /// value, exactly as in C#).
    ///
    /// Divergence note (ordering): C# invokes the write callback inside the
    /// store and calls `SetDirty` after; here the dirty mark comes first.
    /// The only callback-bearing register that is also group-tracked is
    /// `IndexBufferCount`, whose callback (`SetIndexBufferCount`) neither
    /// draws nor reads dirtiness, so the orders are observationally
    /// equivalent.
    ///
    /// `fifo_class` is the channel's GPFIFO class, threaded in for the draw
    /// paths' `UpdateState` (C# `_fifoClass.CreatePendingSyncs()`). It is
    /// `None` only during MME macro execution, where `GPFifoClass::call_mme`
    /// holds the exclusive borrow: a pending `WaitForIdle` sync is then
    /// created by the next non-macro `UpdateState` instead (C# creates it
    /// inside the macro's draw).
    pub fn write(
        &mut self,
        offset: i32,
        data: i32,
        fifo_class: Option<&mut GPFifoClass>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        if self.try_write_fast(offset, data) {
            return;
        }
        self.write_full_deps(offset, data, fifo_class, deps);
    }

    /// Writes a register that is already known to require external dependencies
    /// (skipping a redundant [`try_write_fast`](Self::try_write_fast) check).
    pub fn write_full_deps(
        &mut self,
        offset: i32,
        data: i32,
        fifo_class: Option<&mut GPFifoClass>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        if self.state.write_with_redundancy_check(offset, data) {
            self.state_updater.set_dirty(offset);
        }

        let Ok(offset) = usize::try_from(offset) else {
            return;
        };

        // The stored value is what the C# RwCallback receives (the shadow
        // replay value in MethodReplay mode).
        let argument = self.state.read(i32::try_from(offset).unwrap_or(i32::MAX));

        /// Dispatches a draw-manager callback: splits `self` into the
        /// engine-owned borrows ([`EngineContext`]) and the draw manager.
        macro_rules! draw_call {
            ($method:ident $(, $extra:expr)*) => {{
                let Self {
                    state,
                    draw_state,
                    spec,
                    blend_manager,
                    state_updater,
                    cb_updater,
                    draw_manager,
                    ..
                } = self;
                let mut engine = EngineContext {
                    state,
                    draw_state,
                    spec,
                    blend_manager: &*blend_manager,
                    state_updater,
                    fifo_class,
                    cb_updater,
                };
                draw_manager.$method(&mut engine, deps, argument $(, $extra)*);
            }};
        }

        match offset {
            AMPERE_REPORT_SEMAPHORE_EXECUTE => self.report_ampere_semaphore(argument, deps),
            AMPERE_SET_ROOT_TABLE_SELECTOR => {
                deps.support_buffer_updater
                    .set_root_table_selector(argument as u32);
            }
            AMPERE_LOAD_ROOT_TABLE => {
                // `0x0508` is a streaming push-constant FIFO port; pass raw
                // `data` directly so `MethodReplay` shadow RAM cannot replay a
                // stale single word across multi-word root-table uploads.
                deps.support_buffer_updater
                    .load_root_table_word(data as u32);
            }
            // The single-register inline-data path pushes exactly one word
            // (mirrors C# `LoadInlineData(int)` -> `_i2mClass.LoadInlineData`).
            LOAD_INLINE_DATA => self.i2m.load_inline_data_with_caches(
                &[argument],
                deps.buffer_cache,
                deps.texture_cache,
            ),
            SYNCPOINT_ACTION => {
                self.context.note_guest_barrier(GuestBarrier::Sync);
                semaphore_updater::increment_syncpoint_with_cache(
                    &self.context,
                    deps.memory_manager,
                    &self.guest_writes,
                    (argument as u32) & 0xFFFF,
                    Some(&mut self.report_page_cache),
                );
            }
            DRAW_TEXTURE_SRC_Y => {
                self.note_draw_for_counters();
                draw_call!(draw_texture);
                self.maybe_sync_readback_after_draw();
            }
            DRAW_VERTEX_ARRAY_FIRST => {
                self.note_draw_for_counters();
                draw_call!(draw_vertex_array_begin_end_instance_first);
                self.maybe_sync_readback_after_draw();
            }
            DRAW_VERTEX_ARRAY_SUBSEQUENT => {
                self.note_draw_for_counters();
                draw_call!(draw_vertex_array_begin_end_instance_subsequent);
                self.maybe_sync_readback_after_draw();
            }
            DRAW_END => {
                self.note_draw_for_counters();
                draw_call!(draw_end);
                self.maybe_sync_readback_after_draw();
            }
            DRAW_BEGIN => {
                let had_deferred = self.has_deferred_draws();
                if had_deferred {
                    self.note_draw_for_counters();
                }
                draw_call!(draw_begin);
                if had_deferred {
                    self.maybe_sync_readback_after_draw();
                }
            }
            DRAW_INDEX_BUFFER_32_FIRST => {
                self.note_draw_for_counters();
                draw_call!(draw_index_buffer_32_begin_end_instance_first);
                self.maybe_sync_readback_after_draw();
            }
            DRAW_INDEX_BUFFER_16_FIRST => {
                self.note_draw_for_counters();
                draw_call!(draw_index_buffer_16_begin_end_instance_first);
                self.maybe_sync_readback_after_draw();
            }
            DRAW_INDEX_BUFFER_8_FIRST => {
                self.note_draw_for_counters();
                draw_call!(draw_index_buffer_8_begin_end_instance_first);
                self.maybe_sync_readback_after_draw();
            }
            DRAW_INDEX_BUFFER_32_SUBSEQUENT => {
                self.note_draw_for_counters();
                draw_call!(draw_index_buffer_32_begin_end_instance_subsequent);
                self.maybe_sync_readback_after_draw();
            }
            DRAW_INDEX_BUFFER_16_SUBSEQUENT => {
                self.note_draw_for_counters();
                draw_call!(draw_index_buffer_16_begin_end_instance_subsequent);
                self.maybe_sync_readback_after_draw();
            }
            DRAW_INDEX_BUFFER_8_SUBSEQUENT => {
                self.note_draw_for_counters();
                draw_call!(draw_index_buffer_8_begin_end_instance_subsequent);
                self.maybe_sync_readback_after_draw();
            }
            CLEAR => draw_call!(clear, 1),
            SEMAPHORE_CONTROL => self.report_semaphore(argument, deps),
            UNIFORM_BUFFER_UPDATE_DATA..UNIFORM_BUFFER_UPDATE_DATA_END => {
                let StateUpdaterDeps {
                    memory_manager,
                    buffer_cache,
                    ..
                } = &mut *deps;
                self.constant_buffer_update(argument, memory_manager, buffer_cache);
            }
            UNIFORM_BUFFER_BIND_VERTEX
            | UNIFORM_BUFFER_BIND_TESS_CONTROL
            | UNIFORM_BUFFER_BIND_TESS_EVALUATION
            | UNIFORM_BUFFER_BIND_GEOMETRY
            | UNIFORM_BUFFER_BIND_FRAGMENT => {
                let StateUpdaterDeps {
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                    ..
                } = &mut *deps;
                self.dispatch_ubo_bind(
                    offset,
                    argument,
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                );
            }
            _ => {}
        }
    }

    // -----------------------------------------------------------------------
    // Engine-level operations (C# public ThreedClass methods)
    // -----------------------------------------------------------------------

    /// Splits `self` into the engine-owned borrows and the draw manager.
    fn engine_parts<'s>(
        &'s mut self,
        fifo_class: Option<&'s mut GPFifoClass>,
    ) -> (EngineContext<'s, R>, &'s mut DrawManager<R>) {
        let Self {
            state,
            draw_state,
            spec,
            blend_manager,
            state_updater,
            cb_updater,
            draw_manager,
            ..
        } = self;
        (
            EngineContext {
                state,
                draw_state,
                spec,
                blend_manager: &*blend_manager,
                state_updater,
                fifo_class,
                cb_updater,
            },
            draw_manager,
        )
    }

    /// Updates current host state for all registers modified since the last
    /// call. Mirrors C# `ThreedClass.UpdateState()` (pending `WaitForIdle`
    /// syncs + UBO flush + state updater run).
    pub fn update_state(
        &mut self,
        fifo_class: Option<&mut GPFifoClass>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let (mut engine, _) = self.engine_parts(fifo_class);
        engine.update_state(deps);
    }

    /// Updates host state for the state groups selected by `mask`. Mirrors C#
    /// `ThreedClass.UpdateState(ulong mask)`.
    pub fn update_state_mask(&mut self, mask: u64, deps: &mut StateUpdaterDeps<'_, R>) {
        self.state_updater.update_mask(
            mask,
            &self.state,
            &mut self.draw_state,
            &mut self.spec,
            &self.blend_manager,
            deps,
        );
    }

    /// Updates render targets (color and depth-stencil buffers) based on
    /// current render target state. Mirrors C#
    /// `ThreedClass.UpdateRenderTargetState` (C# `singleUse: -1` is `None`).
    pub fn update_render_target_state(
        &mut self,
        deps: &mut StateUpdaterDeps<'_, R>,
        update_flags: RenderTargetUpdateFlags,
        single_use: Option<usize>,
    ) {
        self.state_updater.update_render_target_state(
            &self.state,
            &mut self.spec,
            &self.blend_manager,
            deps,
            update_flags,
            single_use,
        );
    }

    /// Updates scissor based on current render target state. Mirrors C#
    /// `ThreedClass.UpdateScissorState`.
    pub fn update_scissor_state(&mut self, deps: &mut StateUpdaterDeps<'_, R>) {
        self.state_updater.update_scissor_state(&self.state, deps);
    }

    /// Marks the entire state as dirty, forcing a full host state update
    /// before the next draw. Mirrors C# `ThreedClass.ForceStateDirty()`.
    pub fn force_state_dirty(&mut self) {
        self.draw_manager.force_state_dirty();
        self.state_updater.set_all_dirty();
    }

    /// Marks the register at `offset` dirty, forcing the associated state to
    /// update on the next draw. Mirrors C#
    /// `ThreedClass.ForceStateDirty(int offset)`.
    pub fn force_state_dirty_offset(&mut self, offset: i32) {
        self.state_updater.set_dirty(offset);
    }

    /// Marks the register group `group_index` dirty. Mirrors C#
    /// `ThreedClass.ForceStateDirtyByIndex`.
    pub fn force_state_dirty_by_index(&mut self, group_index: usize) {
        self.state_updater.force_dirty(group_index);
    }

    /// Forces the shaders to be rebound on the next draw. Mirrors C#
    /// `ThreedClass.ForceShaderUpdate`.
    pub fn force_shader_update(&mut self) {
        self.state_updater.force_shader_update();
    }

    /// Notes that a compute dispatch bound its own program, so that the next
    /// draw binds the graphics program again.
    pub const fn notify_compute_dispatch(&mut self) {
        self.state_updater.notify_compute_dispatch();
    }

    /// Whether any deferred instanced draw is pending.
    #[must_use]
    pub const fn has_deferred_draws(&self) -> bool {
        self.draw_manager.has_deferred_draws()
    }

    /// Performs any deferred draws. Mirrors C#
    /// `ThreedClass.PerformDeferredDraws`. The C# path never reaches the FIFO
    /// class (a deferred `DrawImpl` does not call `UpdateState`), so no
    /// `fifo_class` is threaded here.
    pub fn perform_deferred_draws(&mut self, deps: &mut StateUpdaterDeps<'_, R>) {
        let had_deferred = self.has_deferred_draws();
        if had_deferred {
            self.note_draw_for_counters();
        }
        let (mut engine, draw_manager) = self.engine_parts(None);
        draw_manager.perform_deferred_draws(&mut engine, deps);
        if had_deferred {
            self.maybe_sync_readback_after_draw();
        }
    }

    /// Performs an indexed or non-indexed draw. Mirrors C#
    /// `ThreedClass.Draw` (the MME/HLE entry point).
    ///
    /// `#[allow(clippy::too_many_arguments)]`: bit-exact port of the C#
    /// seven-parameter signature (plus the fifo/deps bundles).
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        topology: PrimitiveTopology,
        count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
        indexed: bool,
        fifo_class: Option<&mut GPFifoClass>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        self.note_draw_for_counters();
        let (mut engine, draw_manager) = self.engine_parts(fifo_class);
        draw_manager.draw(
            &mut engine,
            deps,
            topology,
            count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
            indexed,
        );
        self.maybe_sync_readback_after_draw();
    }

    /// Performs an indirect draw, with parameters from a GPU buffer. Mirrors
    /// C# `ThreedClass.DrawIndirect`.
    ///
    /// `#[allow(clippy::too_many_arguments)]`: bit-exact port of the C#
    /// seven-parameter signature (plus the fifo/deps bundles).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indirect(
        &mut self,
        topology: PrimitiveTopology,
        indirect_buffer_range: &MultiRange,
        parameter_buffer_range: &MultiRange,
        max_draw_count: i32,
        stride: i32,
        index_count: i32,
        draw_type: IndirectDrawType,
        fifo_class: Option<&mut GPFifoClass>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        self.draw_indirect_resolved(
            topology,
            indirect_buffer_range,
            parameter_buffer_range,
            max_draw_count,
            stride,
            index_count,
            draw_type,
            None,
            fifo_class,
            deps,
        );
    }

    /// Like [`Self::draw_indirect`], accepting an optional pre-resolved host
    /// indirect [`BufferRange`] tagged with `BufferCache::removal_generation()`
    /// so single-buffer indirect draws skip redundant cache lookups.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indirect_resolved(
        &mut self,
        topology: PrimitiveTopology,
        indirect_buffer_range: &MultiRange,
        parameter_buffer_range: &MultiRange,
        max_draw_count: i32,
        stride: i32,
        index_count: i32,
        draw_type: IndirectDrawType,
        pre_resolved: Option<(BufferRange, u64)>,
        fifo_class: Option<&mut GPFifoClass>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        self.note_draw_for_counters();
        let (mut engine, draw_manager) = self.engine_parts(fifo_class);
        draw_manager.draw_indirect_with_resolved(
            &mut engine,
            deps,
            topology,
            indirect_buffer_range,
            parameter_buffer_range,
            max_draw_count,
            stride,
            index_count,
            draw_type,
            pre_resolved,
        );
        self.maybe_sync_readback_after_draw();
    }

    /// Whether draws run a mesh shader, according to the registers. Unlike what
    /// [`Self::draw_state`] has, this does not lag behind until the next draw.
    #[must_use]
    pub fn is_mesh_shader_enabled(&self) -> bool {
        /// The stage of the only shader without a task shader, and of that otherwise.
        const FIRST_SHADER: usize =
            offset_of!(ThreedClassState, shader_state) + size_of::<ShaderState>();

        if !self.is_ampere()
            || self
                .state
                .field::<u32>(offset_of!(ThreedClassState, mesh_control))
                & 1
                == 0
        {
            return false;
        }
        let address_at = |offset: usize| self.state.field::<GpuVa>(offset).pack();
        let base = address_at(offset_of!(ThreedClassState, shader_base_address));
        let offset = self
            .state
            .field::<u32>(FIRST_SHADER + offset_of!(ShaderState, offset));
        address_at(FIRST_SHADER + offset_of!(ShaderState, program_address)) != 0
            || base.wrapping_add(u64::from(offset)) != 0
    }

    /// Performs mesh draws that follow each other without any state changes. `draws` has
    /// the first task and the number of tasks of each.
    ///
    /// Only for when [`Self::is_mesh_shader_enabled`].
    pub fn draw_mesh_tasks_batch(
        &mut self,
        draws: &[(i32, i32)],
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        if !draws.is_empty() {
            self.note_draw_for_counters();
        }
        let (mut engine, draw_manager) = self.engine_parts(None);
        draw_manager.draw_mesh_tasks_batch(&mut engine, deps, draws);
        if !draws.is_empty() {
            self.maybe_sync_readback_after_draw();
        }
    }

    /// Clears the current color and depth-stencil buffers. Mirrors C#
    /// `ThreedClass.Clear(argument, layerCount)`.
    pub fn clear(
        &mut self,
        argument: i32,
        layer_count: i32,
        fifo_class: Option<&mut GPFifoClass>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let (mut engine, draw_manager) = self.engine_parts(fifo_class);
        draw_manager.clear(&mut engine, deps, argument, layer_count);
    }

    /// Releases host resources owned by the draw manager. Mirrors C#
    /// `ThreedClass.Dispose` (which disposes `_drawManager`).
    pub fn dispose(&mut self) {
        self.draw_manager.dispose(self.context.renderer());
    }

    // -----------------------------------------------------------------------
    // Macro HLE fast-path state helpers (mirrors C# ThreedClass.cs:267-434)
    // -----------------------------------------------------------------------

    /// Updates all 8 per-RT blend-enable flags (honoring MME shadow RAM) and
    /// marks the blend state dirty if any changed.
    pub fn update_blend_enable(&mut self, enables: [u32; 8]) {
        let words = enables.map(|v| v as i32);
        let mut changed = false;
        self.state
            .write_increasing(BLEND_ENABLE_BASE as i32, &words, |_| {
                changed = true;
            });
        if changed {
            self.state_updater
                .force_dirty(crate::engine::threed::state_updater::BLEND_STATE_INDEX);
        }
    }

    /// Updates all 8 per-RT color masks (honoring MME shadow RAM) and marks the
    /// color-mask state dirty if any changed.
    pub fn update_color_masks(&mut self, masks: [u32; 8]) {
        let base = offset_of!(ThreedClassState, rt_color_mask) as i32;
        let words = masks.map(|v| v as i32);
        let mut changed = false;
        self.state.write_increasing(base, &words, |_| {
            changed = true;
        });
        if changed {
            self.state_updater
                .force_dirty(crate::engine::threed::state_updater::RT_COLOR_MASK_INDEX);
        }
    }

    /// Updates the index buffer address and element type (honoring MME shadow
    /// RAM) and marks the index buffer state dirty if any changed.
    pub fn update_index_buffer(&mut self, addr_high: u32, addr_low: u32, index_type: u32) {
        use crate::engine::threed::state_gal_structs::IndexBufferState;
        let base = offset_of!(ThreedClassState, index_buffer_state);
        let high_off =
            i32::try_from(base + offset_of!(IndexBufferState, address) + offset_of!(GpuVa, high))
                .expect("offset fits i32");
        let low_off =
            i32::try_from(base + offset_of!(IndexBufferState, address) + offset_of!(GpuVa, low))
                .expect("offset fits i32");
        let type_off = i32::try_from(base + offset_of!(IndexBufferState, index_type))
            .expect("offset fits i32");

        let mut changed = false;
        changed |= self
            .state
            .write_with_redundancy_check(high_off, addr_high as i32);
        changed |= self
            .state
            .write_with_redundancy_check(low_off, addr_low as i32);
        changed |= self
            .state
            .write_with_redundancy_check(type_off, index_type as i32);

        if changed {
            self.state_updater.set_dirty(low_off);
        }
    }

    /// Updates the uniform buffer selector size and address (honoring MME shadow RAM).
    #[inline]
    pub fn update_uniform_buffer_state(&mut self, size: i32, addr_high: u32, addr_low: u32) {
        const _: () = assert!(
            offset_of!(UniformBufferState, size) == 0
                && offset_of!(UniformBufferState, address) + offset_of!(GpuVa, high) == 4
                && offset_of!(UniformBufferState, address) + offset_of!(GpuVa, low) == 8
                && offset_of!(UniformBufferState, offset) == 12
        );
        self.state.write_increasing(
            Self::UNIFORM_BUFFER_STATE_OFFSET as i32,
            &[size, addr_high as i32, addr_low as i32],
            |_| {},
        );
    }

    /// Updates the uniform buffer selector size, address, and write offset
    /// (honoring MME shadow RAM).
    #[inline]
    pub fn update_uniform_buffer_state_full(
        &mut self,
        size: i32,
        addr_high: u32,
        addr_low: u32,
        offset: i32,
    ) {
        self.state.write_increasing(
            Self::UNIFORM_BUFFER_STATE_OFFSET as i32,
            &[size, addr_high as i32, addr_low as i32, offset],
            |_| {},
        );
    }

    /// Updates the program offset of shader stage `index` (honoring MME shadow
    /// RAM) and marks shader state dirty if changed.
    pub fn set_shader_offset(&mut self, index: usize, offset: u32) {
        use crate::engine::threed::state_structs::ShaderState;
        if index >= 6 {
            return;
        }
        let base = offset_of!(ThreedClassState, shader_state)
            + index * core::mem::size_of::<ShaderState>()
            + offset_of!(ShaderState, offset);
        let off = i32::try_from(base).expect("shader offset fits i32");
        if self.state.write_with_redundancy_check(off, offset as i32) {
            self.state_updater
                .force_dirty(crate::engine::threed::state_updater::SHADER_STATE_INDEX);
        }
    }

    // -----------------------------------------------------------------------
    // Constant buffers
    // -----------------------------------------------------------------------

    /// Byte offset of the `UniformBufferState` register block.
    const UNIFORM_BUFFER_STATE_OFFSET: usize =
        core::mem::offset_of!(ThreedClassState, uniform_buffer_state);

    /// Reads the current `UniformBufferState` from the register file.
    fn uniform_buffer_state(&self) -> UniformBufferState {
        self.state
            .field::<UniformBufferState>(Self::UNIFORM_BUFFER_STATE_OFFSET)
    }

    /// Writes the new `UniformBufferState.Offset` back to the register file,
    /// advanced by the `written` byte count (mirrors C# `Offset += size`).
    fn advance_uniform_buffer_offset(&mut self, old_offset: i32, written: i32) {
        let offset_reg =
            Self::UNIFORM_BUFFER_STATE_OFFSET + core::mem::offset_of!(UniformBufferState, offset);
        self.state.write(
            i32::try_from(offset_reg).expect("uniform buffer offset register fits i32"),
            old_offset.wrapping_add(written),
        );
    }

    /// Whether inline uniform-buffer data is buffered awaiting flush.
    #[must_use]
    pub const fn has_pending_ubo_dirty(&self) -> bool {
        self.cb_updater.has_pending_dirty()
    }

    /// Flushes any queued inline uniform-buffer data to memory.
    ///
    /// Mirrors C# `ThreedClass.FlushUboDirty` -> `ConstantBufferUpdater`.
    /// Called by the GPFIFO processor at the end of every command-buffer
    /// batch.
    pub fn flush_ubo_dirty(
        &mut self,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.cb_updater
            .flush_ubo_dirty(memory_manager, buffer_cache);
    }

    /// Appends one inline uniform-buffer data word and advances the write
    /// offset (mirrors C# `ThreedClass.ConstantBufferUpdate(int)`).
    pub fn constant_buffer_update(
        &mut self,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        let written = self
            .cb_updater
            .update(argument, &ub, memory_manager, buffer_cache);
        self.advance_uniform_buffer_offset(ub.offset, written);
    }

    /// Appends a block of inline uniform-buffer data words and advances the
    /// write offset (mirrors C# `ThreedClass.ConstantBufferUpdate(span)`, the
    /// GPFIFO fast constant-buffer-update path).
    pub fn constant_buffer_update_bulk(
        &mut self,
        data: &[i32],
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        let written = self
            .cb_updater
            .update_bulk(data, &ub, memory_manager, buffer_cache);
        self.advance_uniform_buffer_offset(ub.offset, written);
    }

    /// Binds a uniform buffer for the vertex shader stage
    /// (C# `ThreedClass.ConstantBufferBindVertex`).
    pub fn constant_buffer_bind_vertex(
        &mut self,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        self.cb_updater
            .bind_vertex(argument, ub, memory_manager, buffer_manager, buffer_cache);
    }

    /// Binds a uniform buffer for the tessellation-control shader stage
    /// (C# `ThreedClass.ConstantBufferBindTessControl`).
    pub fn constant_buffer_bind_tess_control(
        &mut self,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        self.cb_updater.bind_tess_control(
            argument,
            ub,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the tessellation-evaluation shader stage
    /// (C# `ThreedClass.ConstantBufferBindTessEvaluation`).
    pub fn constant_buffer_bind_tess_evaluation(
        &mut self,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        self.cb_updater.bind_tess_evaluation(
            argument,
            ub,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the geometry shader stage
    /// (C# `ThreedClass.ConstantBufferBindGeometry`).
    pub fn constant_buffer_bind_geometry(
        &mut self,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        self.cb_updater
            .bind_geometry(argument, ub, memory_manager, buffer_manager, buffer_cache);
    }

    /// Binds a uniform buffer for the fragment shader stage
    /// (C# `ThreedClass.ConstantBufferBindFragment`).
    pub fn constant_buffer_bind_fragment(
        &mut self,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        self.cb_updater
            .bind_fragment(argument, ub, memory_manager, buffer_manager, buffer_cache);
    }

    // -----------------------------------------------------------------------
    // Misc engine side effects
    // -----------------------------------------------------------------------

    /// Sets the MME shadow-RAM control mode for the sub-channels.
    ///
    /// Mirrors C# `ThreedClass.SetShadowRamControl`: writes the
    /// `SetMmeShadowRamControl` register directly (its offset is below
    /// `0x200`, so the write is always a passthrough store, matching the C#
    /// direct field assignment).
    pub fn set_shadow_ram_control(&mut self, control: i32) {
        self.state.write(
            i32::try_from(core::mem::offset_of!(
                ThreedClassState,
                set_mme_shadow_ram_control
            ))
            .expect("shadow ram control register fits i32"),
            control,
        );
    }

    /// High-level emulation of Falcon microcode function number "4": the
    /// firmware handshake stores 1 into MME shadow scratch 0, which NVN's
    /// init macros spin-read until set (mirrors C# `ThreedClass.SetFalcon04`;
    /// the store bypasses shadow-RAM tracking exactly like C#'s direct
    /// `_state.State.SetMmeShadowScratch[0] = 1`).
    fn set_falcon04(&mut self) {
        *self.state.field_mut::<u32>(core::mem::offset_of!(
            ThreedClassState,
            set_mme_shadow_scratch
        )) = 1;
    }

    /// Enables or disables Ampere (`0xC797`) register behavior (64-bit shader
    /// program addresses at `0x2014`/`0x2018`, etc.).
    pub fn set_ampere_mode(&mut self, enabled: bool) {
        self.state_updater.set_ampere_mode(enabled);
    }

    /// Whether this 3D engine instance is operating in Ampere (`0xC797`) mode.
    #[must_use]
    pub const fn is_ampere(&self) -> bool {
        self.state_updater.is_ampere()
    }

    /// Executes an Ampere `NVC797_REPORT_SEMAPHORE_EXECUTE` (`0x0168`) write.
    fn report_ampere_semaphore(&mut self, argument: i32, deps: &mut StateUpdaterDeps<'_, R>) {
        let payload_lo = self
            .state
            .field::<u32>(AMPERE_REPORT_SEMAPHORE_PAYLOAD_LOWER);
        let payload_hi = self
            .state
            .field::<u32>(AMPERE_REPORT_SEMAPHORE_PAYLOAD_UPPER);
        let addr_lo = self
            .state
            .field::<u32>(AMPERE_REPORT_SEMAPHORE_ADDRESS_LOWER);
        let addr_hi = self
            .state
            .field::<u32>(AMPERE_REPORT_SEMAPHORE_ADDRESS_UPPER)
            & 0x1_FFFF;
        let gpu_va = (u64::from(addr_hi) << 32) | u64::from(addr_lo);
        let zero_draw_mask = self.report_counter_fast_mask();
        semaphore_updater::report_ampere_with_cache_and_zero_draw(
            &self.context,
            deps.memory_manager,
            deps.guest_writes,
            &mut self.report_page_cache,
            argument,
            gpu_va,
            payload_lo,
            payload_hi,
            deps.texture_manager.render_target_scale(),
            false,
            zero_draw_mask,
        );
        let exec = argument as u32;
        self.note_report_op_if_counter(gpu_va, exec & 3, (exec >> 7) & 0x1f);
    }

    /// Reads the `SemaphoreAddress`/`SemaphorePayload` registers and reports
    /// the fence, the side effect of a `SemaphoreControl` write (mirrors C#
    /// `ThreedClass.Report` -> `SemaphoreUpdater.Report`; the render-target
    /// scale that divides the `SamplesPassed` counter comes from the
    /// channel's texture manager, like C# `_channel.TextureManager`).
    fn report_semaphore(&mut self, argument: i32, deps: &mut StateUpdaterDeps<'_, R>) {
        let address = self
            .state
            .field::<GpuVa>(core::mem::offset_of!(ThreedClassState, semaphore_address));
        let payload = self
            .state
            .field::<i32>(core::mem::offset_of!(ThreedClassState, semaphore_payload));
        let zero_draw_mask = self.report_counter_fast_mask();
        semaphore_updater::report_with_cache_and_zero_draw(
            &self.context,
            deps.memory_manager,
            deps.guest_writes,
            &mut self.report_page_cache,
            argument,
            address,
            payload,
            deps.texture_manager.render_target_scale(),
            zero_draw_mask,
        );
        self.note_report_op_if_counter(
            address.pack(),
            (argument & 3) as u32,
            ((argument >> 23) & 0x1f) as u32,
        );
    }

    /// Launches the inline-to-memory DMA copy, the side effect of a
    /// `LaunchDma` register write (mirrors C# `ThreedClass.LaunchDma`).
    ///
    /// The 3D engine's register file is reinterpreted as the inline-to-memory
    /// register file -- the C# `Unsafe.As<ThreedClassState,
    /// InlineToMemoryClassState>` -- and handed to the embedded engine. The
    /// two register layouts coincide for the I2M block (`LineLengthIn`
    /// through `LoadInlineData`), so reinterpreting at offset 0 reads the
    /// same registers.
    fn launch_dma(&mut self, argument: i32) {
        // Compile-time guard for the reinterpret: the I2M register view must
        // fit entirely within the 3D register file it aliases.
        const _: () = assert!(
            core::mem::size_of::<InlineToMemoryClassState>()
                <= core::mem::size_of::<ThreedClassState>(),
        );
        let i2m_state = self.state.field::<InlineToMemoryClassState>(0);
        self.i2m.launch_dma_from_state(&i2m_state, argument);
    }

    /// Pushes a block of inline data words to the embedded inline-to-memory
    /// engine (mirrors C# `ThreedClass.LoadInlineData(ReadOnlySpan<int>)`,
    /// the GPFIFO fast inline-data path).
    pub fn load_inline_data(&mut self, data: &[i32]) {
        self.i2m.load_inline_data(data);
    }

    /// Pushes a block of inline data words to the embedded inline-to-memory
    /// engine, keeping the GPU buffer and texture caches coherent.
    pub fn load_inline_data_with_caches(
        &mut self,
        data: &[i32],
        buffer_cache: &mut BufferCache,
        texture_cache: &mut crate::image::texture_cache::TextureCache<R>,
    ) {
        self.i2m
            .load_inline_data_with_caches(data, buffer_cache, texture_cache);
    }

    /// Increments a syncpoint, the side effect of a `SyncpointAction` write
    /// (mirrors C# `ThreedClass.IncrementSyncpoint`).
    pub fn increment_syncpoint(&self, argument: i32, memory: &MemoryManager) {
        let syncpoint_id = (argument as u32) & 0xFFFF;
        semaphore_updater::increment_syncpoint(
            &self.context,
            memory,
            &self.guest_writes,
            syncpoint_id,
        );
    }

    /// Makes prior writes visible to the shaders of later draws, the side effect
    /// of a `WaitForIdle` write, and of `InvalidateShaderCaches` and
    /// `InvalidateShaderCachesNoWfi` writes that select the data or constant cache.
    fn invalidate_shader_data_cache(&self) {
        self.context
            .renderer()
            .pipeline()
            .invalidate_shader_data_cache();
    }

    /// Invalidates the sampler-descriptor cache without waiting for idle, the
    /// side effect of an `InvalidateSamplerCacheNoWfi` write (mirrors C#
    /// `ThreedClass.InvalidateSamplerCacheNoWfi`).
    fn invalidate_sampler_cache_no_wfi(&self) {
        self.context.bump_guest_sampler_pool_barrier_gen();
    }

    /// Invalidates the texture-header-descriptor cache without waiting for
    /// idle, the side effect of an `InvalidateTextureHeaderCacheNoWfi` write
    /// (mirrors C# `ThreedClass.InvalidateTextureHeaderCacheNoWfi`).
    fn invalidate_texture_header_cache_no_wfi(&self) {
        self.context.bump_guest_tex_pool_barrier_gen();
    }

    /// Issues a texture barrier -- waits until prior GPU texture writes
    /// finish before new texture operations (mirrors C#
    /// `ThreedClass.TextureBarrier`).
    fn texture_barrier(&self) {
        self.context.renderer().pipeline().texture_barrier();
    }

    /// Issues a per-tile texture barrier, valid when the prior write and
    /// current access share an access pattern; may be faster on tile-based
    /// rasterizers (mirrors C# `ThreedClass.TextureBarrierTiled`).
    fn texture_barrier_tiled(&self) {
        self.context.renderer().pipeline().texture_barrier_tiled();
    }

    /// The current per-draw state (diagnostics/integration).
    #[must_use]
    pub const fn draw_state(&self) -> &DrawState {
        &self.draw_state
    }
}

impl<R: Renderer + 'static> Drop for ThreeDClass<R> {
    fn drop(&mut self) {
        self.cb_updater.flush_diag_local();
        crate::engine::threed::constant_buffer_updater::ubo_diag::dump();
        pb_clean_diag::dump();
        sub0_outlier_diag::dump();
        semaphore_updater::sem_diag::dump();
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ryujinx_common::configuration::DirtyHacks;
    use ryujinx_graphics_gal::PrimitiveTopology;

    use super::*;
    use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
    use crate::engine::test_utils::MockRenderer;
    use crate::engine::threed::state_structs::VertexBufferDrawState;
    use crate::graphics_config::GraphicsConfig;
    use crate::image::sampler_pool_cache::SamplerPoolCache;
    use crate::image::texture_bindings_manager::tests::bind_recording::RecordingRenderer;
    use crate::image::texture_cache::TextureCache;
    use crate::image::texture_manager::TextureManager;
    use crate::image::texture_pool_cache::TexturePoolCache;
    use crate::memory::PteKind;
    use crate::memory::buffer::tests_support::make_test_deps;
    use crate::memory::physical_memory::PhysicalMemory;
    use crate::memory::support_buffer_updater::SupportBufferUpdater;
    use crate::null_renderer::recording::{self, PipelineCall};
    use crate::shader::ShaderCache;

    /// The 3D engine plus every channel resource its register writes need,
    /// owned by the test -- the ownership shape `ChannelProcessorContext`
    /// has in production.
    struct Fx<R: Renderer + 'static>
    where
        R::Program: 'static,
    {
        ctx: Arc<GpuContext<R>>,
        phys: Arc<PhysicalMemory>,
        mm: Arc<MemoryManager>,
        bm: BufferManager,
        bc: BufferCache,
        tm: TextureManager<R>,
        tc: TextureCache<R>,
        tpc: TexturePoolCache<R>,
        spc: SamplerPoolCache<R>,
        sc: ShaderCache<R>,
        sbu: SupportBufferUpdater,
        fifo: GPFifoClass,
        td: ThreeDClass<R>,
        guest_writes: GuestWriteJournal,
    }

    impl<R: Renderer + 'static> Fx<R>
    where
        R::Program: 'static,
    {
        /// Builds the fixture over `ctx` + a fresh guest memory of
        /// `mem_size` bytes; `cache_renderer` seeds the shader cache
        /// (`ShaderCache::new` wants its own shared renderer reference).
        fn with(ctx: Arc<GpuContext<R>>, cache_renderer: Arc<R>, mem_size: usize) -> Self {
            ctx.set_gpu_thread();

            let (buffer_renderer, phys, buffer_ctx) = make_test_deps(mem_size);
            let bc = BufferCache::new(buffer_renderer, Arc::clone(&phys), buffer_ctx);
            let mm = Arc::new(MemoryManager::new(Box::new(Arc::clone(&phys))));

            let device = Arc::new(GPFifoDevice::new());
            let channel = Arc::new(GpuChannel::new(device));
            channel.bind_memory(Arc::clone(&mm));

            let td = ThreeDClass::new(Arc::clone(&ctx), channel);

            Self {
                tm: TextureManager::new(),
                tc: TextureCache::new(Arc::clone(&ctx), Arc::clone(&phys)),
                tpc: TexturePoolCache::new(Arc::clone(&ctx)),
                spc: SamplerPoolCache::new(Arc::clone(&ctx)),
                sc: ShaderCache::new(Arc::clone(&ctx), cache_renderer),
                sbu: SupportBufferUpdater::new(),
                bm: BufferManager::new(),
                guest_writes: GuestWriteJournal::default(),
                fifo: GPFifoClass::new(),
                td,
                ctx,
                phys,
                mm,
                bc,
            }
        }

        /// Writes a 3D-class register through the real `write` path,
        /// building the deps bundle from the fixture's channel resources.
        fn write(&mut self, offset: usize, data: i32) {
            let mut deps = StateUpdaterDeps {
                context: &self.ctx,
                memory_manager: &self.mm,
                physical_memory: &self.phys,
                buffer_manager: &mut self.bm,
                buffer_cache: &mut self.bc,
                texture_manager: &mut self.tm,
                texture_cache: &mut self.tc,
                texture_pool_cache: &mut self.tpc,
                sampler_pool_cache: &mut self.spc,
                shader_cache: &mut self.sc,
                support_buffer_updater: &mut self.sbu,
                guest_writes: &self.guest_writes,
            };
            self.td.write(
                i32::try_from(offset).expect("register offset fits i32"),
                data,
                Some(&mut self.fifo),
                &mut deps,
            );
        }

        fn read(&self, offset: usize) -> i32 {
            self.td
                .read(i32::try_from(offset).expect("register offset fits i32"))
        }
    }

    fn make_fx() -> Fx<MockRenderer> {
        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        Fx::with(ctx, Arc::new(MockRenderer), 0x10000)
    }

    #[test]
    fn render_enable_condition_defaults_to_always_and_reads_zero() {
        let fx = make_fx();
        // The C# read callback (`RwCallback(null, Zero)`) always returns 0,
        // even though the constructor stored `Always` (1).
        assert_eq!(fx.read(RENDER_ENABLE_CONDITION), 0);
        assert_eq!(
            fx.td.state.field::<u32>(RENDER_ENABLE_CONDITION),
            Condition::Always as u32,
        );
    }

    fn packet(sec_op: SecOp, method: usize, count_or_data: i32) -> i32 {
        (((sec_op as u32) << 29) | ((count_or_data as u32) << 16) | method as u32) as i32
    }

    /// `write_packets` must leave the engine exactly as word-by-word dispatch
    /// does: same registers, same dirty groups, same side effects.
    #[test]
    fn write_packets_matches_per_word_writes() {
        let blend_enable = BLEND_ENABLE_BASE / 4;
        let ib = offset_of!(ThreedClassState, index_buffer_state) / 4;
        let vb = offset_of!(ThreedClassState, vertex_buffer_state) / 4;
        // `(packet header, data words, registers the data words land in)`.
        let packets: &[(i32, &[i32], &[usize])] = &[
            // Plain increasing burst.
            (
                packet(SecOp::IncMethod, vb, 4),
                &[0x1010, 1, 0x2000, 5],
                &[vb, vb + 1, vb + 2, vb + 3],
            ),
            // Increasing burst ending in `IndexBufferCount` (side effect).
            (
                packet(SecOp::IncMethod, ib + 5, 2),
                &[3, 36],
                &[ib + 5, ib + 6],
            ),
            // Non-increasing: every word hits the same register.
            (
                packet(SecOp::NonIncMethod, 0x700, 3),
                &[1, 2, 3],
                &[0x700; 3],
            ),
            // One-increment: the first word, then the next register repeatedly.
            (
                packet(SecOp::OneInc, 0x710, 4),
                &[9, 8, 7, 6],
                &[0x710, 0x711, 0x711, 0x711],
            ),
            // Empty packet.
            (packet(SecOp::IncMethod, 0x720, 0), &[], &[]),
        ];

        for mode in 0..4 {
            let mut bulk = make_fx();
            let mut single = make_fx();
            for fx in [&mut bulk, &mut single] {
                fx.td.set_shadow_ram_control(mode);
                // Only the writes under test may leave groups dirty.
                fx.td.state_updater = StateUpdater::new();
            }

            // Immediate write fanning out to all eight blend enables.
            let mut words = vec![packet(SecOp::ImmdDataMethod, BLEND_ENABLE_COMMON / 4, 1)];
            single.write(BLEND_ENABLE_COMMON, 1);
            for &(header, data, registers) in packets {
                words.push(header);
                words.extend_from_slice(data);
                for (&value, &register) in data.iter().zip(registers) {
                    single.write(register * 4, value);
                }
            }

            assert_eq!(bulk.td.write_packets(&words), words.len());

            for register in 0..REGISTER_COUNT {
                assert_eq!(
                    bulk.read(register * 4),
                    single.read(register * 4),
                    "mode={mode} register {register:#x}",
                );
            }
            for group in 0..28 {
                assert_eq!(
                    bulk.td.state_updater.is_group_dirty(group),
                    single.td.state_updater.is_group_dirty(group),
                    "mode={mode} group {group}",
                );
            }
            assert!(bulk.td.draw_state.draw_indexed);
            assert!(single.td.draw_state.draw_indexed);
            if mode != 3 {
                assert_eq!(bulk.read((blend_enable + 7) * 4), 1);
            }
        }
    }

    /// A packet `write_packets` cannot fully apply is left untouched for the
    /// regular dispatch path, and everything in front of it is consumed.
    #[test]
    fn write_packets_stops_in_front_of_packets_it_cannot_apply() {
        let plain = packet(SecOp::ImmdDataMethod, 0x700, 5);
        let blocked: &[(&str, &[i32])] = &[
            (
                "needs deps",
                &[packet(SecOp::ImmdDataMethod, DRAW_END / 4, 0)],
            ),
            (
                "burst running into a register that needs deps",
                &[packet(SecOp::IncMethod, DRAW_END / 4 - 1, 2), 1, 0],
            ),
            (
                "inline constant buffer data",
                &[
                    packet(SecOp::NonIncMethod, UNIFORM_BUFFER_UPDATE_DATA / 4, 1),
                    1,
                ],
            ),
            (
                "uniform buffer bind",
                &[packet(
                    SecOp::ImmdDataMethod,
                    UNIFORM_BUFFER_BIND_VERTEX / 4,
                    0x11,
                )],
            ),
            ("incomplete", &[packet(SecOp::IncMethod, 0x701, 3), 1, 2]),
            ("other subchannel", &[plain | (1 << 13)]),
            ("GPFIFO class", &[packet(SecOp::ImmdDataMethod, 0x44, 0)]),
            ("macro launch", &[packet(SecOp::ImmdDataMethod, 0xe00, 0)]),
            (
                "burst leaving the register range",
                &[packet(SecOp::IncMethod, 0xdff, 2), 1, 2],
            ),
        ];

        for &(what, tail) in blocked {
            let mut fx = make_fx();
            let mut words = vec![plain];
            words.extend_from_slice(tail);

            assert_eq!(fx.td.write_packets(&words), 1, "{what}");
            assert_eq!(fx.read(0x700 * 4), 5, "{what}");
            assert_eq!(fx.read(0x701 * 4), 0, "{what}");
            assert_eq!(fx.read(DRAW_END - 4), 0, "{what}");
            assert_eq!(fx.read(0xdff * 4), 0, "{what}");
        }
    }

    /// Counting [`PacketFastDeps`] test harness: tracks how many times `get()`
    /// was called so tests can assert lazy acquisition on plain-only bursts.
    struct TestFastDeps<'a> {
        mm: &'a MemoryManager,
        bm: &'a mut BufferManager,
        bc: &'a mut BufferCache,
        sbu: &'a mut SupportBufferUpdater,
        gets: usize,
    }

    impl PacketFastDeps for TestFastDeps<'_> {
        fn get(
            &mut self,
        ) -> (
            &MemoryManager,
            &mut BufferManager,
            &mut BufferCache,
            &mut SupportBufferUpdater,
        ) {
            self.gets += 1;
            (self.mm, self.bm, self.bc, self.sbu)
        }
    }

    impl<R: Renderer + 'static> PacketDeps<R> for TestFastDeps<'_> {
        fn full(&mut self) -> Option<StateUpdaterDeps<'_, R>> {
            None
        }
    }

    /// `write_packets_with_deps` must consume plain writes, side effects,
    /// `UNIFORM_BUFFER_BIND_*` across all 5 stages, bulk & straddling
    /// `UNIFORM_BUFFER_UPDATE_DATA`, and Ampere root-table packets in one pass
    /// with identical engine, `BufferManager`, guest memory, and root-table
    /// state across all 4 shadow modes.
    #[test]
    fn write_packets_with_deps_matches_per_word_dispatch_across_all_shadow_modes() {
        let ub = offset_of!(ThreedClassState, uniform_buffer_state) / 4;
        let vb = offset_of!(ThreedClassState, vertex_buffer_state) / 4;
        let ib = offset_of!(ThreedClassState, index_buffer_state) / 4;
        let ubo_data = UNIFORM_BUFFER_UPDATE_DATA / 4;
        let ubo_data_last = UNIFORM_BUFFER_UPDATE_DATA_END / 4 - 1;
        let rt_sel = AMPERE_SET_ROOT_TABLE_SELECTOR / 4;

        for mode in 0..4 {
            let mut bulk = make_fx();
            let mut single = make_fx();
            for fx in [&mut bulk, &mut single] {
                fx.mm.map(0x2000, 0x1000, 0x4000, PteKind::Pitch);
                // Seed shadow RAM with valid values so MethodReplay replays
                // deterministic UBO addresses and bind arguments.
                fx.td
                    .set_shadow_ram_control(SetMmeShadowRamControlMode::MethodTrack as i32);
                fx.write(ub * 4, 0x100);
                fx.write((ub + 1) * 4, 0);
                fx.write((ub + 2) * 4, 0x1000);
                fx.write((ub + 3) * 4, 0);
                fx.write(UNIFORM_BUFFER_BIND_VERTEX, 0x01);
                fx.write(UNIFORM_BUFFER_BIND_FRAGMENT, 0x11);
                fx.write(AMPERE_SET_ROOT_TABLE_SELECTOR, 0x0102);

                fx.td.set_shadow_ram_control(mode);
                fx.td.state_updater = StateUpdater::new();
                fx.bm = BufferManager::new();
                fx.sbu = SupportBufferUpdater::new();
            }

            // 1) Plain-only burst must NEVER query `PacketFastDeps`.
            let plain_words = [
                packet(SecOp::IncMethod, vb, 2),
                0x1010,
                0,
                packet(SecOp::ImmdDataMethod, BLEND_ENABLE_COMMON / 4, 1),
            ];
            {
                let mut fast_deps = TestFastDeps {
                    mm: &bulk.mm,
                    bm: &mut bulk.bm,
                    bc: &mut bulk.bc,
                    sbu: &mut bulk.sbu,
                    gets: 0,
                };
                assert_eq!(
                    bulk.td
                        .write_packets_with_deps(&plain_words, &mut fast_deps, None, None)
                        .consumed,
                    plain_words.len(),
                    "mode={mode}: plain burst consumed"
                );
                assert_eq!(
                    fast_deps.gets, 0,
                    "mode={mode}: plain-only burst must not touch fast_deps"
                );
            }
            single.write(vb * 4, 0x1010);
            single.write((vb + 1) * 4, 0);
            single.write(BLEND_ENABLE_COMMON, 1);

            // 2) Mixed burst: UBO state + bulk UBO update (NonInc + Inc) +
            //    all 5 UBO bind stages (Immd/Inc/NonInc) + straddling
            //    uniform_buffer_state..uniform_buffer_update_data + straddling
            //    OneInc at end of uniform_buffer_update_data + Immd UBO update
            //    + Ampere root table OneInc + IndexBufferCount side effect.
            let mut words = Vec::new();

            // Set UBO selector to VA 0x1000, size 0x200, offset 0.
            words.extend_from_slice(&[packet(SecOp::IncMethod, ub, 4), 0x200, 0, 0x1000, 0]);
            for (i, v) in [0x200, 0, 0x1000, 0].into_iter().enumerate() {
                single.write((ub + i) * 4, v);
            }

            // Pure NonInc bulk UBO update (2 words -> offset 0..8).
            let bulk_u0 = [0x1122_3344_i32, 0x5566_7788_i32];
            words.push(packet(SecOp::NonIncMethod, ubo_data, 2));
            words.extend_from_slice(&bulk_u0);
            {
                let Fx { td, mm, bc, .. } = &mut single;
                td.constant_buffer_update_bulk(&bulk_u0, mm, bc);
            }

            // Pure Inc bulk UBO update across alias words (2 words -> offset 8..16).
            let bulk_u1 = [0xAABB_CCDD_u32 as i32, 0x0102_0304_i32];
            words.push(packet(SecOp::IncMethod, ubo_data + 2, 2));
            words.extend_from_slice(&bulk_u1);
            {
                let Fx { td, mm, bc, .. } = &mut single;
                td.constant_buffer_update_bulk(&bulk_u1, mm, bc);
            }

            // Bind vertex slot 2 (ImmdDataMethod) -- flushes queued UBO data first!
            words.push(packet(
                SecOp::ImmdDataMethod,
                UNIFORM_BUFFER_BIND_VERTEX / 4,
                0x21,
            ));
            single.write(UNIFORM_BUFFER_BIND_VERTEX, 0x21);

            // Switch UBO selector to VA 0x2000, size 0x100, bind TC/TE/GS/FS.
            words.extend_from_slice(&[packet(SecOp::IncMethod, ub, 3), 0x100, 0, 0x2000]);
            for (i, v) in [0x100, 0, 0x2000].into_iter().enumerate() {
                single.write((ub + i) * 4, v);
            }
            words.extend_from_slice(&[
                packet(
                    SecOp::ImmdDataMethod,
                    UNIFORM_BUFFER_BIND_TESS_CONTROL / 4,
                    0x11,
                ),
                packet(SecOp::IncMethod, UNIFORM_BUFFER_BIND_TESS_EVALUATION / 4, 1),
                0x31,
                packet(SecOp::NonIncMethod, UNIFORM_BUFFER_BIND_GEOMETRY / 4, 2),
                0x41,
                0x40, // bind slot 4 then unbind slot 4
                packet(SecOp::NonIncMethod, UNIFORM_BUFFER_BIND_FRAGMENT / 4, 2),
                0x51,
                0x61,
            ]);
            single.write(UNIFORM_BUFFER_BIND_TESS_CONTROL, 0x11);
            single.write(UNIFORM_BUFFER_BIND_TESS_EVALUATION, 0x31);
            single.write(UNIFORM_BUFFER_BIND_GEOMETRY, 0x41);
            single.write(UNIFORM_BUFFER_BIND_GEOMETRY, 0x40);
            single.write(UNIFORM_BUFFER_BIND_FRAGMENT, 0x51);
            single.write(UNIFORM_BUFFER_BIND_FRAGMENT, 0x61);

            // Straddling IncMethod: writes uniform_buffer_state (0x8e0..0x8e4)
            // AND 2 words of uniform_buffer_update_data (0x8e4..0x8e6).
            // Must NOT take the pure bulk arm (CLASS_PLAIN == 0 edge case!).
            let straddle = [
                0x100,
                0,
                0x2000,
                0x10,
                0xDEAD_BEEF_u32 as i32,
                0xCAFE_0001_u32 as i32,
            ];
            words.push(packet(SecOp::IncMethod, ub, straddle.len() as i32));
            words.extend_from_slice(&straddle);
            for (i, &v) in straddle.iter().enumerate() {
                single.write((ub + i) * 4, v);
            }

            // Straddling OneInc at last alias word (0x8f3 -> 0x8f4 plain).
            words.extend_from_slice(&[
                packet(SecOp::OneInc, ubo_data_last, 2),
                0x0BAD_F00D,
                0x1357_2468,
            ]);
            single.write(ubo_data_last * 4, 0x0BAD_F00D);
            single.write((ubo_data_last + 1) * 4, 0x1357_2468);

            // ImmdDataMethod targeting UNIFORM_BUFFER_UPDATE_DATA.
            words.push(packet(SecOp::ImmdDataMethod, ubo_data, 0x77));
            single.write(UNIFORM_BUFFER_UPDATE_DATA, 0x77);

            // Ampere root table OneInc (selector at 0x0504, 2 words at 0x0508).
            words.extend_from_slice(&[
                packet(SecOp::OneInc, rt_sel, 3),
                0x0003,
                0xAAAA_1111_u32 as i32,
                0xBBBB_2222_u32 as i32,
            ]);
            single.write(AMPERE_SET_ROOT_TABLE_SELECTOR, 0x0003);
            single.write(AMPERE_LOAD_ROOT_TABLE, 0xAAAA_1111_u32 as i32);
            single.write(AMPERE_LOAD_ROOT_TABLE, 0xBBBB_2222_u32 as i32);

            // Trailing side-effect burst (`INDEX_BUFFER_COUNT`).
            words.extend_from_slice(&[packet(SecOp::IncMethod, ib + 5, 2), 2, 18]);
            single.write((ib + 5) * 4, 2);
            single.write((ib + 6) * 4, 18);

            let mut ubo_ns = 0u64;
            {
                let mut fast_deps = TestFastDeps {
                    mm: &bulk.mm,
                    bm: &mut bulk.bm,
                    bc: &mut bulk.bc,
                    sbu: &mut bulk.sbu,
                    gets: 0,
                };
                let consumed = bulk
                    .td
                    .write_packets_with_deps(&words, &mut fast_deps, None, Some(&mut ubo_ns))
                    .consumed;
                assert_eq!(
                    consumed,
                    words.len(),
                    "mode={mode}: entire mixed burst consumed in one pass"
                );
                assert!(fast_deps.gets > 0);
            }

            // Flush any pending inline UBO updates on both fixtures.
            {
                let Fx { td, mm, bc, .. } = &mut bulk;
                td.flush_ubo_dirty(mm, bc);
            }
            {
                let Fx { td, mm, bc, .. } = &mut single;
                td.flush_ubo_dirty(mm, bc);
            }

            for register in 0..REGISTER_COUNT {
                assert_eq!(
                    bulk.read(register * 4),
                    single.read(register * 4),
                    "mode={mode} register {register:#x}",
                );
            }
            for group in 0..28 {
                assert_eq!(
                    bulk.td.state_updater.is_group_dirty(group),
                    single.td.state_updater.is_group_dirty(group),
                    "mode={mode} group {group}",
                );
            }
            for stage in 0..5 {
                assert_eq!(
                    bulk.bm.get_graphics_uniform_buffer_use_mask(stage),
                    single.bm.get_graphics_uniform_buffer_use_mask(stage),
                    "mode={mode} stage={stage} UBO use mask mismatch",
                );
                for slot in 0..crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
                    assert_eq!(
                        bulk.bm.get_graphics_uniform_buffer_address(stage, slot),
                        single.bm.get_graphics_uniform_buffer_address(stage, slot),
                        "mode={mode} stage={stage} slot={slot} UBO addr mismatch",
                    );
                }
            }
            assert_eq!(
                bulk.phys.get_span(0x2000, 0x2000, false),
                single.phys.get_span(0x2000, 0x2000, false),
                "mode={mode}: flushed guest UBO memory mismatch",
            );
            assert_eq!(
                bulk.sbu.root_table_snapshot().as_deref(),
                single.sbu.root_table_snapshot().as_deref(),
                "mode={mode}: Ampere root table snapshot mismatch",
            );
            assert_eq!(
                bulk.td.draw_state.draw_indexed,
                single.td.draw_state.draw_indexed
            );
        }
    }

    /// `write_packets_with_deps` must stop in front of full-deps packets
    /// (draws, clears, semaphores, syncpoints, inline I2M data) if these are not
    /// lent, and `can_start_packet_burst` must only allow those that can be.
    #[test]
    fn write_packets_with_deps_stops_before_full_deps_packets() {
        let ub = offset_of!(ThreedClassState, uniform_buffer_state) / 4;
        let setup = [
            packet(SecOp::IncMethod, ub, 3),
            0x100,
            0,
            0x1000,
            packet(SecOp::ImmdDataMethod, UNIFORM_BUFFER_BIND_VERTEX / 4, 0x21),
        ];

        assert!(ThreeDClass::<MockRenderer>::can_start_packet_burst(
            setup[0]
        ));
        assert!(ThreeDClass::<MockRenderer>::can_start_packet_burst(
            setup[4]
        ));
        assert!(ThreeDClass::<MockRenderer>::can_start_packet_burst(packet(
            SecOp::NonIncMethod,
            UNIFORM_BUFFER_UPDATE_DATA / 4,
            2,
        )));
        assert!(ThreeDClass::<MockRenderer>::can_start_packet_burst(packet(
            SecOp::OneInc,
            AMPERE_SET_ROOT_TABLE_SELECTOR / 4,
            2,
        )));

        let blocked: &[(&str, &[i32], bool)] = &[
            (
                "draw_begin",
                &[packet(SecOp::IncMethod, DRAW_BEGIN / 4, 1), 4],
                true,
            ),
            (
                "draw_end",
                &[packet(SecOp::ImmdDataMethod, DRAW_END / 4, 0)],
                true,
            ),
            (
                "clear",
                &[packet(SecOp::IncMethod, CLEAR / 4, 1), 0xf << 2],
                true,
            ),
            (
                "semaphore_control",
                &[packet(SecOp::ImmdDataMethod, SEMAPHORE_CONTROL / 4, 0)],
                true,
            ),
            (
                "ampere_report_semaphore_execute",
                &[packet(
                    SecOp::ImmdDataMethod,
                    AMPERE_REPORT_SEMAPHORE_EXECUTE / 4,
                    0,
                )],
                true,
            ),
            (
                "burst running out of the ampere report semaphore",
                &[
                    packet(SecOp::IncMethod, AMPERE_REPORT_SEMAPHORE_START, 6),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                true,
            ),
            (
                "GPFIFO class",
                &[packet(SecOp::ImmdDataMethod, 0x44, 0)],
                false,
            ),
            (
                "syncpoint_action",
                &[packet(SecOp::ImmdDataMethod, SYNCPOINT_ACTION / 4, 1)],
                false,
            ),
            (
                "load_inline_data",
                &[packet(SecOp::NonIncMethod, LOAD_INLINE_DATA / 4, 1), 0],
                false,
            ),
            (
                "burst running into draw_end",
                &[packet(SecOp::IncMethod, DRAW_END / 4 - 1, 2), 1, 0],
                true,
            ),
            (
                "incomplete UBO bind",
                &[
                    packet(SecOp::IncMethod, UNIFORM_BUFFER_BIND_VERTEX / 4, 2),
                    0x11,
                ],
                true,
            ),
            (
                "other subchannel",
                &[packet(SecOp::ImmdDataMethod, 0x700, 1) | (1 << 13)],
                false,
            ),
            (
                "macro launch",
                &[packet(SecOp::ImmdDataMethod, 0xe00, 0)],
                false,
            ),
        ];

        for &(what, tail, expected_can_start) in blocked {
            assert_eq!(
                ThreeDClass::<MockRenderer>::can_start_packet_burst(tail[0]),
                expected_can_start,
                "{what}: can_start_packet_burst mismatch"
            );
            let mut fx = make_fx();
            fx.mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);
            let mut words = setup.to_vec();
            words.extend_from_slice(tail);

            let consumed = {
                let mut fast_deps = TestFastDeps {
                    mm: &fx.mm,
                    bm: &mut fx.bm,
                    bc: &mut fx.bc,
                    sbu: &mut fx.sbu,
                    gets: 0,
                };
                fx.td
                    .write_packets_with_deps(&words, &mut fast_deps, None, None)
                    .consumed
            };
            assert_eq!(consumed, setup.len(), "{what}");
            assert_ne!(
                fx.bm.get_graphics_uniform_buffer_use_mask(0) & (1 << 2),
                0,
                "{what}: preceding UBO bind applied"
            );
            assert_eq!(fx.read(DRAW_END - 4), 0, "{what}: blocked burst untouched");
        }
    }

    /// The full register-driven draw path: program the vertex counts as a
    /// guest would, then `DrawBegin`/`DrawEnd` -- the draw flows through
    /// dirty tracking + `StateUpdater` and reaches the backend pipeline.
    #[test]
    fn register_driven_draw_reaches_the_backend_pipeline() {
        let mut fx = make_fx();

        let vbds = offset_of!(ThreedClassState, vertex_buffer_draw_state);
        fx.write(vbds + offset_of!(VertexBufferDrawState, first), 1);
        fx.write(vbds + offset_of!(VertexBufferDrawState, count), 3);

        let _ = recording::take();
        fx.write(DRAW_BEGIN, 4); // Triangles
        fx.write(DRAW_END, 0);

        let calls = recording::take();
        assert!(
            calls.contains(&PipelineCall::SetPrimitiveTopology(
                PrimitiveTopology::Triangles
            )),
            "DrawBegin programs the topology: {calls:?}",
        );
        assert!(
            calls.contains(&PipelineCall::Draw {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 1,
                first_instance: 0,
            }),
            "DrawEnd issues the backend draw: {calls:?}",
        );
    }

    /// A register-driven clear: RT + clear-color registers, then the `Clear`
    /// method -- the clear flows through the render-target state updater and
    /// reaches the backend pipeline.
    #[test]
    fn register_driven_clear_reaches_the_backend_pipeline() {
        let mut fx = make_fx();

        let cc = offset_of!(ThreedClassState, clear_colors);
        fx.write(cc, i32::from_ne_bytes(0.25f32.to_ne_bytes()));
        fx.write(cc + 4, i32::from_ne_bytes(0.5f32.to_ne_bytes()));
        fx.write(cc + 8, i32::from_ne_bytes(0.75f32.to_ne_bytes()));
        fx.write(cc + 12, i32::from_ne_bytes(1.0f32.to_ne_bytes()));

        let _ = recording::take();
        fx.write(CLEAR, 0xf << 2); // component mask 0xf, target 0

        let calls = recording::take();
        assert!(
            calls.contains(&PipelineCall::ClearColor {
                index: 0,
                layer: 0,
                layer_count: 1,
                component_mask: 0xf,
                color: ryujinx_graphics_gal::ColorF::new(0.25, 0.5, 0.75, 1.0),
            }),
            "the register-driven clear reaches the pipeline: {calls:?}",
        );
    }

    /// The module-162 GPU completion-fence path, end to end through the 3D
    /// engine's register-write dispatch: the guest programs
    /// `SemaphoreAddress`/`SemaphorePayload`, then a write to
    /// `SemaphoreControl` (op 0 = Release) triggers the report, which writes
    /// the payload the guest spin-waits on into guest memory through the
    /// mapped GPU virtual address.
    #[test]
    fn write_semaphore_control_reports_fence_to_guest_memory() {
        let mut fx = make_fx();

        // Map one page: GPU VA 0x1000 -> physical 0x2000.
        let va = 0x1000u64;
        fx.mm.map(0x2000, va, 0x1000, PteKind::Pitch);

        let addr_off = offset_of!(ThreedClassState, semaphore_address);
        let payload_off = offset_of!(ThreedClassState, semaphore_payload);

        // Program the semaphore registers as the guest would. `SemaphoreAddress`
        // is a `GpuVa` (high then low); VA 0x1000 = high 0, low 0x1000.
        fx.write(addr_off, 0); // GpuVa.high
        fx.write(addr_off + 4, 0x1000); // GpuVa.low
        fx.write(payload_off, 0x1234_5678);

        // The fence has not been written yet -- only the trigger writes it.
        assert_eq!(fx.mm.get_span(va, 4, false), vec![0u8; 4]);

        // SemaphoreControl write, op 0 = Release -> reports the fence.
        fx.write(SEMAPHORE_CONTROL, 0);

        let stored = fx.mm.get_span(va, 4, false);
        assert_eq!(
            i32::from_le_bytes(stored.try_into().expect("4 bytes")),
            0x1234_5678,
            "SemaphoreControl write routes through report and lands the fence in guest memory",
        );
    }

    /// The constant-buffer (inline UBO) data path through the 3D engine's
    /// register dispatch: a `UniformBufferUpdateData` register write queues
    /// the word + advances the write offset, and the deferred
    /// `flush_ubo_dirty` lands the word at the translated physical address.
    #[test]
    fn uniform_buffer_update_data_write_then_flush_writes_ubo_data_to_memory() {
        let mut fx = make_fx();
        // Map the UBO's GPU VA 0x1000 -> physical 0x2000.
        fx.mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);

        // Point UniformBufferState.address at GPU VA 0x1000 (high 0, low
        // 0x1000), written through the register path like the guest would.
        let ub_base = offset_of!(ThreedClassState, uniform_buffer_state);
        let addr_base = ub_base + offset_of!(UniformBufferState, address);
        fx.write(addr_base + offset_of!(GpuVa, high), 0);
        fx.write(addr_base + offset_of!(GpuVa, low), 0x1000);

        // One inline UBO data word, through the register callback.
        fx.write(UNIFORM_BUFFER_UPDATE_DATA, 0x1234_5678);

        // The write offset advanced by 4 bytes (mirrors C# `Offset += size`).
        let offset_reg = ub_base + offset_of!(UniformBufferState, offset);
        assert_eq!(fx.read(offset_reg), 4);

        // Still queued -- nothing in memory until the deferred flush.
        assert_eq!(fx.phys.get_span(0x2000, 4, false), vec![0u8; 4]);

        // Flush lands the queued word at the translated physical address.
        let Fx { td, mm, bc, .. } = &mut fx;
        td.flush_ubo_dirty(mm, bc);
        assert_eq!(
            fx.phys.get_span(0x2000, 4, false),
            0x1234_5678i32.to_ne_bytes().to_vec(),
        );
    }

    #[test]
    fn set_shadow_ram_control_writes_the_register() {
        let mut fx = make_fx();
        fx.td.set_shadow_ram_control(2);
        assert_eq!(
            fx.read(offset_of!(ThreedClassState, set_mme_shadow_ram_control)),
            2
        );
    }

    /// A `UniformBufferBindVertex` register write binds the
    /// `UniformBufferState` UBO into the vertex stage's binding slot in the
    /// buffer manager.
    #[test]
    fn uniform_buffer_bind_vertex_write_binds_the_uniform_buffer() {
        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);

        // Program the UBO: size 0x100, address GPU VA 0x1000.
        let ub_base = offset_of!(ThreedClassState, uniform_buffer_state);
        fx.write(ub_base + offset_of!(UniformBufferState, size), 0x100);
        let addr_base = ub_base + offset_of!(UniformBufferState, address);
        fx.write(addr_base + offset_of!(GpuVa, high), 0);
        fx.write(addr_base + offset_of!(GpuVa, low), 0x1000);

        // Before binding, vertex slot 2 is unmapped.
        assert_eq!(fx.bm.get_graphics_uniform_buffer_use_mask(0) & (1 << 2), 0);

        // argument: enable bit (1) | index 2 (<<4) -> bind at vertex slot 2,
        // through the register callback.
        fx.write(UNIFORM_BUFFER_BIND_VERTEX, 0x21);

        // Vertex shader stage index = 0: slot 2 is now bound to a real buffer
        // (the getter returns the translated buffer-range address, not the VA).
        assert_ne!(fx.bm.get_graphics_uniform_buffer_use_mask(0) & (1 << 2), 0);
        assert_ne!(fx.bm.get_graphics_uniform_buffer_address(0, 2), 0);
    }

    /// The inline-to-memory path through the 3D engine, end to end: the guest
    /// programs the I2M destination/line registers, a `LaunchDma` register
    /// write arms the embedded engine (reinterpreting the 3D register file as
    /// the I2M register file -- the C# `Unsafe.As`), and inline data words
    /// copy into guest memory through the channel-bound memory manager.
    #[test]
    fn launch_dma_then_load_inline_data_copies_to_guest_memory() {
        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);

        // Two-word linear transfer to GPU VA 0x1000.
        fx.write(offset_of!(ThreedClassState, line_length_in), 8);
        fx.write(offset_of!(ThreedClassState, line_count), 1);
        fx.write(offset_of!(ThreedClassState, offset_out), 0x1000);

        // `LaunchDma` (linear bit set) arms the transfer; no data has moved yet.
        fx.write(LAUNCH_DMA, 1);
        assert_eq!(fx.phys.get_span(0x2000, 8, false), vec![0u8; 8]);

        // Push both words via the bulk inline-data path; the second completes
        // the transfer and copies the buffer into guest memory.
        fx.td
            .load_inline_data(&[0xAABB_CCDD_u32 as i32, 0x1122_3344]);

        let stored = fx.phys.get_span(0x2000, 8, false);
        let w0 = i32::from_ne_bytes(stored[0..4].try_into().expect("4 bytes"));
        let w1 = i32::from_ne_bytes(stored[4..8].try_into().expect("4 bytes"));
        assert_eq!(w0, 0xAABB_CCDD_u32 as i32);
        assert_eq!(w1, 0x1122_3344);
    }

    /// A `SyncpointAction` register write increments the addressed syncpoint
    /// -- the second module-162 completion-signal path (the guest waits on
    /// this value). Mirrors C# `ThreedClass.IncrementSyncpoint`.
    #[test]
    fn write_syncpoint_action_increments_the_syncpoint() {
        let mut fx = make_fx();

        let syncpoint_id = 5u32;
        let before = fx.ctx.synchronization().get_syncpoint_value(syncpoint_id);
        let seq_before = fx.ctx.sequence_number();

        // The argument's low 16 bits select the syncpoint id.
        fx.write(SYNCPOINT_ACTION, i32::try_from(syncpoint_id).unwrap());

        assert_eq!(
            fx.ctx.synchronization().get_syncpoint_value(syncpoint_id),
            before + 1,
            "SyncpointAction write bumps the addressed syncpoint",
        );
        assert_eq!(
            fx.ctx.sequence_number(),
            seq_before,
            "IncrementSyncpoint is a GPU->CPU signal and must not advance the GPU sequence",
        );
    }

    /// The cache-invalidate (no-WFI) register writes bump the pool barrier
    /// generation so descriptor pools re-read guest headers without advancing
    /// the GPU sequence number across volatile UBO/VB/IB buffers.
    #[test]
    fn invalidate_cache_no_wfi_writes_bump_pool_barrier_without_advancing_sequence() {
        let mut fx = make_fx();

        let seq0 = fx.ctx.sequence_number();
        let pool0 = fx.ctx.guest_pool_barrier_gen();
        let tex0 = fx.ctx.guest_tex_pool_barrier_gen();
        fx.write(INVALIDATE_SAMPLER_CACHE, 0);
        let seq1 = fx.ctx.sequence_number();
        let pool1 = fx.ctx.guest_pool_barrier_gen();
        let tex1 = fx.ctx.guest_tex_pool_barrier_gen();
        fx.write(INVALIDATE_TEXTURE_HEADER_CACHE, 0);
        let seq2 = fx.ctx.sequence_number();
        let pool2 = fx.ctx.guest_pool_barrier_gen();
        let tex2 = fx.ctx.guest_tex_pool_barrier_gen();

        assert!(
            pool1 > pool0,
            "sampler-cache invalidate bumps guest_pool_barrier_gen"
        );
        assert_eq!(
            tex1, tex0,
            "sampler-cache invalidate must not bump guest_tex_pool_barrier_gen"
        );
        assert_eq!(
            pool2, pool1,
            "texture-header-cache invalidate must not bump guest_pool_barrier_gen"
        );
        assert!(
            tex2 > tex1,
            "texture-header-cache invalidate bumps guest_tex_pool_barrier_gen"
        );
        assert_eq!(
            seq1, seq0,
            "sampler-cache invalidate must not advance GPU sequence"
        );
        assert_eq!(
            seq2, seq0,
            "texture-header-cache invalidate must not advance GPU sequence"
        );
    }

    /// Only what invalidates the cache of raw reads, or waits for the GPU, has shaders see
    /// earlier writes. The writes themselves do not.
    #[test]
    fn shader_cache_invalidations_are_guest_barriers() {
        let mut fx = make_fx();
        fx.mm.map(0x4000, 0x1000, 0x1000, PteKind::Pitch);
        let mut is_barrier = |offset: usize, value: i32| {
            let before = fx.ctx.guest_barrier_generation();
            fx.write(offset, value);
            fx.ctx.guest_barrier_generation() != before
        };

        // Repeated values count as well.
        for _ in 0..2 {
            assert!(is_barrier(INVALIDATE_SHADER_CACHES, 0x1011));
            assert!(is_barrier(THREED_INVALIDATE_SHADER_CACHES_NO_WFI, 0x1011));
            assert!(is_barrier(THREED_INVALIDATE_SHADER_CACHES_NO_WFI, 0x10));
            assert!(is_barrier(INVALIDATE_SHADER_CACHES_NO_WFI, 0x10));
            assert!(is_barrier(INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, 0));
            assert!(is_barrier(INVALIDATE_TEXTURE_DATA_CACHE, 0));
            assert!(is_barrier(SYNCPOINT_ACTION, 1));
        }
        // It waits for the GPU to be idle, whatever it invalidates.
        assert!(is_barrier(INVALIDATE_SHADER_CACHES, 0));

        // Constant buffers and instructions are cached on their own.
        assert!(!is_barrier(THREED_INVALIDATE_SHADER_CACHES_NO_WFI, 0x1001));
        assert!(!is_barrier(THREED_INVALIDATE_SHADER_CACHES_NO_WFI, 0));
        assert!(!is_barrier(INVALIDATE_SAMPLER_CACHE, 0));
        assert!(!is_barrier(INVALIDATE_TEXTURE_HEADER_CACHE, 0));

        let ub = offset_of!(ThreedClassState, uniform_buffer_state);
        assert!(!is_barrier(ub, 0x100));
        assert!(!is_barrier(ub + 4, 0));
        assert!(!is_barrier(ub + 8, 0x4000));
        assert!(!is_barrier(UNIFORM_BUFFER_UPDATE_DATA, 0x1234));
    }

    fn make_recording_fx() -> Fx<RecordingRenderer> {
        let ctx = Arc::new(GpuContext::new(
            RecordingRenderer::new(),
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        Fx::with(ctx, Arc::new(RecordingRenderer::new()), 0x10000)
    }

    /// `WaitForIdle` always invalidates the shader data cache of the host, while
    /// `InvalidateShaderCaches` and `InvalidateShaderCachesNoWfi` only do so for
    /// the data and constant caches.
    #[test]
    fn shader_cache_invalidate_writes_reach_the_pipeline() {
        let mut fx = make_recording_fx();

        fx.write(0x0110, 0);
        assert_eq!(fx.ctx.renderer().take_data_cache_invalidates(), 1);

        for offset in [0x021c, 0x0da4, 0x1698] {
            // The data cache, the constant cache, and all caches.
            for argument in [1 << 4, 1 << 12, 0x1011] {
                fx.write(offset, argument);
                assert_eq!(fx.read(offset), argument);
                assert_eq!(
                    fx.ctx.renderer().take_data_cache_invalidates(),
                    1,
                    "offset={offset:#x} argument={argument:#x}",
                );
            }
            // Nothing, the instruction cache, locks, flushing, and an unused bit.
            for argument in [0, 1, 1 << 1, 1 << 2, 1 << 8] {
                fx.write(offset, argument);
                assert_eq!(
                    fx.ctx.renderer().take_data_cache_invalidates(),
                    0,
                    "offset={offset:#x} argument={argument:#x}",
                );
            }
        }
    }

    /// Packets invalidate the shader data cache once per write, and replayed
    /// writes use the argument in shadow RAM.
    #[test]
    fn shader_cache_invalidate_packets_reach_the_pipeline() {
        let mut fx = make_recording_fx();
        let caches = INVALIDATE_SHADER_CACHES / 4;
        let caches_no_wfi = INVALIDATE_SHADER_CACHES_NO_WFI / 4;
        let words = [
            packet(SecOp::ImmdDataMethod, caches, 1 << 4),
            packet(SecOp::ImmdDataMethod, caches, 1),
            packet(SecOp::NonIncMethod, caches_no_wfi, 2),
            1 << 12,
            1 << 4,
        ];
        assert_eq!(fx.td.write_packets(&words), words.len());
        assert_eq!(fx.ctx.renderer().take_data_cache_invalidates(), 3);

        fx.td
            .set_shadow_ram_control(SetMmeShadowRamControlMode::MethodTrack as i32);
        fx.write(INVALIDATE_SHADER_CACHES, 1 << 4);
        assert_eq!(fx.ctx.renderer().take_data_cache_invalidates(), 1);
        fx.td
            .set_shadow_ram_control(SetMmeShadowRamControlMode::MethodReplay as i32);
        fx.write(INVALIDATE_SHADER_CACHES, 0);
        assert_eq!(fx.ctx.renderer().take_data_cache_invalidates(), 1);
    }

    /// `LoadBlendUcodeStart`/`LoadBlendUcodeInstruction` register writes reach
    /// the advanced blend manager (observable through the microcode hash
    /// lookup rejecting a mismatched state -- the manager holds the words).
    #[test]
    fn blend_ucode_register_writes_reach_the_blend_manager() {
        use crate::engine::threed::blender::advanced_blend_manager::AdvancedBlendUcodeState;
        use crate::engine::threed::state_structs::RgbHalf;

        let mut fx = make_fx();
        fx.write(LOAD_BLEND_UCODE_START, 0);
        fx.write(LOAD_BLEND_UCODE_INSTRUCTION, 0x1234);

        // A one-word ucode that matches no table entry: the lookup runs over
        // the uploaded words and misses.
        let state = AdvancedBlendUcodeState {
            blend_ucode_size: 1,
            blend_ucode_constants: [RgbHalf {
                r: 0,
                g: 0,
                b: 0,
                padding: 0,
            }; 8],
            blend_ucode_enable: 0,
            alpha_op: 0,
            alpha_src_factor: 0,
            alpha_dst_factor: 0,
        };
        assert!(fx.td.blend_manager.try_get_advanced_blend(&state).is_none());
    }

    /// The instanced-draw deferral drains through the engine-level
    /// `perform_deferred_draws` (the C# `GPFifoProcessor` calls it after
    /// macros and on `WaitForIdle`).
    #[test]
    fn perform_deferred_draws_drains_a_pending_instanced_draw() {
        let mut fx = make_fx();

        let vbds = offset_of!(ThreedClassState, vertex_buffer_draw_state);
        fx.write(vbds + offset_of!(VertexBufferDrawState, count), 4);

        // Mark the draw as instanced (as a shader using gl_InstanceID would).
        fx.td.draw_state.vs_uses_instance_id = true;

        let _ = recording::take();
        fx.write(DRAW_BEGIN, 4);
        fx.write(DRAW_END, 0);
        fx.write(DRAW_BEGIN, 4 | (1 << 26)); // subsequent: increment instance
        fx.write(DRAW_END, 0);
        assert!(
            !recording::take()
                .iter()
                .any(|c| matches!(c, PipelineCall::Draw { .. })),
            "instanced draws are deferred",
        );

        {
            let mut deps = StateUpdaterDeps {
                context: &fx.ctx,
                memory_manager: &fx.mm,
                physical_memory: &fx.phys,
                buffer_manager: &mut fx.bm,
                buffer_cache: &mut fx.bc,
                texture_manager: &mut fx.tm,
                texture_cache: &mut fx.tc,
                texture_pool_cache: &mut fx.tpc,
                sampler_pool_cache: &mut fx.spc,
                shader_cache: &mut fx.sc,
                support_buffer_updater: &mut fx.sbu,
                guest_writes: &fx.guest_writes,
            };
            fx.td.perform_deferred_draws(&mut deps);
        }

        assert!(
            recording::take().contains(&PipelineCall::Draw {
                vertex_count: 4,
                instance_count: 2,
                first_vertex: 0,
                first_instance: 0,
            }),
            "the deferred instanced draw is emitted with the accumulated count",
        );
    }

    /// End-to-end on the real Vulkan backend, driven through guest register
    /// writes: the render-target registers create and bind a real
    /// `VulkanTexture` through the texture cache, the `Clear` register runs
    /// the full C# clear sequence (render-target state update, scissor
    /// programming, pipeline clear), and a follow-up host draw through the
    /// register-created framebuffer produces pixels read back from the
    /// register-created texture.
    ///
    /// Honesty note: the old bring-up test drove a hand-built `draw()` API;
    /// this one drives the production register path for everything except
    /// the shader program. Guest Maxwell shader machine code fixtures do not
    /// exist in this repository, so the register-driven shader-cache route
    /// cannot produce a real program yet; the triangle program is bound at
    /// the GAL level instead (also required because this Vulkan render core
    /// applies `clear_render_target_color` as the load-op of the next draw's
    /// render pass -- a clear-only register sequence has no observable pixels).
    #[test]
    fn register_driven_clear_and_draw_render_on_the_real_vulkan_backend() {
        use ryujinx_graphics_gal::types::ResourceLayout;
        use ryujinx_graphics_gal::{
            BackendRenderer, ShaderInfo, ShaderSource, ShaderStage, TargetLanguage, Texture,
        };
        use ryujinx_graphics_vulkan::{TRIANGLE_FRAG_SPV, TRIANGLE_VERT_SPV, VulkanRenderer};

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        // The shader cache holds its own renderer reference; a second
        // instance stands in (its only use is disk-cache loading, which this
        // test never touches).
        let Ok(cache_renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        let ctx = Arc::new(GpuContext::new(
            renderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        let mut fx = Fx::with(Arc::clone(&ctx), Arc::new(cache_renderer), 0x100000);
        // Map the guest GPU VA `0x1000` backing the 64x64 RGBA8 render target
        // (64 * 64 * 4 = 16 KiB, rounded up to 64 KiB for block-linear padding).
        fx.mm.map(0x1000, 0x1000, 0x10000, PteKind::Pitch);

        // -- Program the render target as a guest would: a 64x64 RGBA8
        //    block-linear color target backed by guest memory at 0x1000. --
        use crate::engine::threed::state_gal_structs::RtColorState;
        let rt = offset_of!(ThreedClassState, rt_color_state);
        fx.write(rt + offset_of!(RtColorState, address), 0); // GpuVa.high
        fx.write(rt + offset_of!(RtColorState, address) + 4, 0x1000); // GpuVa.low
        fx.write(rt + offset_of!(RtColorState, width_or_stride), 64);
        fx.write(rt + offset_of!(RtColorState, height), 64);
        fx.write(rt + offset_of!(RtColorState, format), 0xd5); // R8G8B8A8Unorm
        fx.write(rt + offset_of!(RtColorState, memory_layout), 0); // block linear
        fx.write(rt + offset_of!(RtColorState, depth), 1);
        fx.write(rt + offset_of!(RtColorState, layer_size), 64 * 64);

        // One active draw buffer, identity permutation.
        fx.write(offset_of!(ThreedClassState, rt_control), 1);
        // Screen scissor covers the target (x=0,width=64 | y=0,height=64).
        let scissor = offset_of!(ThreedClassState, screen_scissor_state);
        fx.write(scissor, 64 << 16);
        fx.write(scissor + 4, 64 << 16);
        // Rasterization on (the clear path programs rasterizer discard from
        // this register).
        fx.write(offset_of!(ThreedClassState, rasterize_enable), 1);

        // Clear color: opaque blue.
        let cc = offset_of!(ThreedClassState, clear_colors);
        fx.write(cc, i32::from_ne_bytes(0.0f32.to_ne_bytes()));
        fx.write(cc + 4, i32::from_ne_bytes(0.0f32.to_ne_bytes()));
        fx.write(cc + 8, i32::from_ne_bytes(1.0f32.to_ne_bytes()));
        fx.write(cc + 12, i32::from_ne_bytes(1.0f32.to_ne_bytes()));

        // -- The register-driven clear (component mask 0xf, target 0). --
        fx.write(CLEAR, 0xf << 2);

        // The register path created + bound a real Vulkan render target.
        let target = fx
            .tm
            .get_any_render_target()
            .expect("the register-driven clear bound a render target")
            .clone();
        assert_eq!(target.width(), 64);
        assert_eq!(target.height(), 64);
        assert!(
            target.host_texture_present(),
            "a live VulkanTexture backs the register-created render target",
        );

        // -- A host draw through the register-created framebuffer: the
        //    fullscreen-triangle program (solid green) is the only GAL-level
        //    step (see the honesty note above). --
        let spirv_bytes =
            |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let sources = [
            ShaderSource {
                code: None,
                binary_code: Some(spirv_bytes(TRIANGLE_VERT_SPV)),
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Spirv,
            },
            ShaderSource {
                code: None,
                binary_code: Some(spirv_bytes(TRIANGLE_FRAG_SPV)),
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Spirv,
            },
        ];
        let info = ShaderInfo {
            fragment_output_map: 0,
            resource_layout: ResourceLayout {
                sets: Vec::new(),
                set_usages: Vec::new(),
            },
            pipeline_state: None,
            from_cache: false,
            uses_hmma: false,
        };
        let program = fx.ctx.renderer().create_program(&sources, info);
        fx.ctx.renderer().pipeline().set_program(&program);
        fx.ctx.renderer().pipeline().draw(3, 1, 0, 0);

        // The fullscreen triangle covers every texel; the fragment shader
        // writes solid green -- proof the register-created render target is
        // the live framebuffer of a real GPU draw.
        let data = target.with_host_texture(|host| host.expect("host texture present").get_data());
        let center = (32 * 64 + 32) * 4;
        assert_eq!(
            &data[center..center + 4],
            &[0, 255, 0, 255],
            "centre texel was rendered through the register-built framebuffer",
        );
    }

    // -----------------------------------------------------------------------
    // RegisterWindow + MacroJit MME1 / MME2 inline write tests
    // -----------------------------------------------------------------------

    use std::collections::VecDeque;

    use ryujinx_graphics_device::IDeviceState;

    use crate::engine::mme::{
        FifoWord, IMacroEE, MacroCompiled, MacroInterpreter, MacroJit, Mme2SharedState, Mme2Target,
        execute_mme2,
    };

    /// Wraps `Fx<MockRenderer>` as an `Mme2Target`, counting writes that fell
    /// back to `IDeviceState::write` so tests can verify inline writes bypassed
    /// the slow path.
    struct WindowTestTarget {
        fx: Fx<MockRenderer>,
        expose_window: bool,
        slow_writes: usize,
        slow_reads: std::sync::atomic::AtomicUsize,
    }

    impl WindowTestTarget {
        fn new(expose_window: bool) -> Self {
            Self {
                fx: make_fx(),
                expose_window,
                slow_writes: 0,
                slow_reads: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn slow_reads(&self) -> usize {
            self.slow_reads.load(std::sync::atomic::Ordering::Relaxed)
        }

        fn dirty_mask(&mut self) -> u64 {
            let (_, mask_ptr) = self.fx.td.state_updater.window_pointers();
            // SAFETY: `mask_ptr` points to the live `u64` dirty mask inside `self`.
            unsafe { *mask_ptr }
        }

        fn shadow_read(&mut self, byte_offset: usize) -> i32 {
            let (_, shadow_ptr, _) = self.fx.td.state.window_pointers();
            assert!(byte_offset / 4 < REGISTER_COUNT);
            // SAFETY: `byte_offset / 4 < REGISTER_COUNT`, valid within shadow RAM.
            unsafe { *shadow_ptr.add(byte_offset / 4) }
        }

        fn shadow_mode(&mut self) -> SetMmeShadowRamControlMode {
            self.fx.td.state.window_pointers().2
        }

        /// Seeds distinct live and shadow registers while leaving `offset < 0x200`
        /// untouched in shadow RAM and clearing dirty bits, then selects `mode`.
        fn seed_and_select_mode(&mut self, mode: i32) {
            let vb = offset_of!(ThreedClassState, vertex_buffer_state);
            let mask_reg = offset_of!(ThreedClassState, rt_color_mask);
            let point_reg = offset_of!(ThreedClassState, point_size);
            let early_z = offset_of!(ThreedClassState, early_z_force);
            let scratch = offset_of!(ThreedClassState, set_mme_shadow_scratch);

            // Seed shadow RAM via MethodTrack (all offsets >= 0x200).
            self.fx
                .td
                .set_shadow_ram_control(SetMmeShadowRamControlMode::MethodTrack as i32);
            self.fx.write(vb, 0x1111_0001);
            self.fx.write(vb + 4, 0x1111_0002);
            self.fx.write(mask_reg, 0x0000_000F);
            self.fx.write(point_reg, 0x3F80_0000);
            self.fx.write(early_z, 1);
            self.fx.write(scratch, 0x2222_0001);
            self.fx.write(scratch + 4, 0x2222_0002);
            self.fx.write(BLEND_ENABLE_BASE, 1);

            // Diverge live state from shadow RAM via MethodPassthrough so Replay
            // and redundancy-check edge cases are distinguishable.
            self.fx
                .td
                .set_shadow_ram_control(SetMmeShadowRamControlMode::MethodPassthrough as i32);
            self.fx.write(vb, 0x3333_0001);
            self.fx.write(mask_reg, 0x0000_0005);
            self.fx.write(scratch, 0x4444_0001);

            // Select the test mode and reset dirty tracking + slow counters.
            self.fx.td.set_shadow_ram_control(mode);
            self.fx.td.state_updater = StateUpdater::new();
            self.slow_writes = 0;
            self.slow_reads
                .store(0, std::sync::atomic::Ordering::Relaxed);
        }

        fn assert_equivalent(&mut self, other: &mut Self, context: &str) {
            assert_eq!(
                self.shadow_mode(),
                other.shadow_mode(),
                "{context}: shadow mode mismatch"
            );
            assert_eq!(
                self.dirty_mask(),
                other.dirty_mask(),
                "{context}: dirty_mask mismatch ({:#018x} vs {:#018x})",
                self.dirty_mask(),
                other.dirty_mask()
            );
            for group in 0..28 {
                assert_eq!(
                    self.fx.td.state_updater.is_group_dirty(group),
                    other.fx.td.state_updater.is_group_dirty(group),
                    "{context}: group {group} dirty mismatch"
                );
            }
            for reg in 0..REGISTER_COUNT {
                let off = reg * 4;
                assert_eq!(
                    self.fx.td.state.read(off as i32),
                    other.fx.td.state.read(off as i32),
                    "{context}: live register {off:#x} mismatch"
                );
                assert_eq!(
                    self.shadow_read(off),
                    other.shadow_read(off),
                    "{context}: shadow register {off:#x} mismatch"
                );
            }
            assert_eq!(
                self.fx.td.draw_state.draw_indexed, other.fx.td.draw_state.draw_indexed,
                "{context}: draw_indexed mismatch"
            );
            assert_eq!(
                self.fx.ctx.synchronization().get_syncpoint_value(7),
                other.fx.ctx.synchronization().get_syncpoint_value(7),
                "{context}: syncpoint 7 mismatch"
            );
        }
    }

    impl IDeviceState for WindowTestTarget {
        fn read(&self, offset: i32) -> i32 {
            self.slow_reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.fx.td.read(offset)
        }

        fn write(&mut self, offset: i32, data: i32) {
            self.slow_writes += 1;
            let mut deps = StateUpdaterDeps {
                context: &self.fx.ctx,
                memory_manager: &self.fx.mm,
                physical_memory: &self.fx.phys,
                buffer_manager: &mut self.fx.bm,
                buffer_cache: &mut self.fx.bc,
                texture_manager: &mut self.fx.tm,
                texture_cache: &mut self.fx.tc,
                texture_pool_cache: &mut self.fx.tpc,
                sampler_pool_cache: &mut self.fx.spc,
                shader_cache: &mut self.fx.sc,
                support_buffer_updater: &mut self.fx.sbu,
                guest_writes: &self.fx.guest_writes,
            };
            self.fx.td.write(offset, data, None, &mut deps);
        }
    }

    impl Mme2Target for WindowTestTarget {
        fn register_window(&mut self) -> Option<RegisterWindow> {
            self.expose_window.then(|| self.fx.td.register_window())
        }
    }

    const fn mme1_imm(alu: u32, assign: u32, dst: u32, a: u32, imm: i32) -> i32 {
        ((alu | (assign << 4) | (dst << 8) | (a << 11)) | ((imm as u32) << 14)) as i32
    }

    const fn mme1_exit(word: i32) -> i32 {
        word | 0x80
    }

    const fn mme1_method(byte_off: usize, incr: i32) -> i32 {
        (byte_off as i32 / 4) | (incr << 12)
    }

    /// `MoveAndSetMaddrThenFetchAndSend`: sets method address, fetches one FIFO
    /// word, and sends it to `byte_off`.
    const fn mme1_fetch_send_at(byte_off: usize) -> i32 {
        mme1_imm(1, 6, 0, 0, mme1_method(byte_off, 0))
    }

    /// `ReadImmediate`: reads register at `byte_off` into GPR `dst`.
    const fn mme1_read_to(dst: u32, byte_off: usize) -> i32 {
        mme1_imm(5, 1, dst, 0, (byte_off / 4) as i32)
    }

    /// `MoveAndSetMaddr`: sets method address to `byte_off` with `incr`.
    const fn mme1_set_method(byte_off: usize, incr: i32) -> i32 {
        mme1_imm(1, 2, 0, 0, mme1_method(byte_off, incr))
    }

    /// `MoveAndSend`: sends GPR `src` + `imm` to the current method address.
    const fn mme1_send_reg(src: u32, imm: i32) -> i32 {
        mme1_imm(1, 4, 0, src, imm)
    }

    const MME1_NOP: i32 = mme1_imm(1, 1, 0, 0, 0);

    fn fifo_words(args: &[i32]) -> VecDeque<FifoWord> {
        args.iter()
            .enumerate()
            .map(|(i, &w)| FifoWord::new(i as u64 * 4, w))
            .collect()
    }

    /// Encodes one 96-bit `MMEv2` VLIW instruction (unconditional, ALU1 idle).
    const fn mme2_inst(
        end_next: bool,
        alu0_op: u32,
        alu0_dst: u32,
        alu0_src0: u32,
        alu0_src1: u32,
        imm0: u16,
        out0_mthd: u32,
        out0_emit: u32,
        imm1: u16,
    ) -> [i32; 3] {
        const REG_ZERO: u32 = 24;
        let bits: u128 = (end_next as u128)
            | ((REG_ZERO as u128) << 5)
            | ((alu0_op as u128) << 10)
            | ((alu0_dst as u128) << 15)
            | ((alu0_src0 as u128) << 20)
            | ((alu0_src1 as u128) << 25)
            | ((imm0 as u128) << 30)
            | ((REG_ZERO as u128) << 51)
            | ((REG_ZERO as u128) << 56)
            | ((REG_ZERO as u128) << 61)
            | ((imm1 as u128) << 66)
            | ((out0_mthd as u128) << 82)
            | ((out0_emit as u128) << 85);
        [
            (bits >> 64) as u32 as i32,
            (bits >> 32) as u32 as i32,
            bits as u32 as i32,
        ]
    }

    /// `MMEv2` instruction: emit next FIFO parameter (`LOAD0`) to `byte_off`.
    const fn mme2_emit_load(byte_off: usize, end_next: bool) -> [i32; 3] {
        const REG_ZERO: u32 = 24;
        const OUT_IMM0: u32 = 5;
        const OUT_LOAD0: u32 = 3;
        mme2_inst(
            end_next,
            0,
            REG_ZERO,
            REG_ZERO,
            REG_ZERO,
            (byte_off / 4) as u16,
            OUT_IMM0,
            OUT_LOAD0,
            0,
        )
    }

    /// `MMEv2` instruction: `ALU0 = STATE(src_byte_off)` then emit `ALU0` to
    /// `dst_byte_off`.
    const fn mme2_state_copy(src_byte_off: usize, dst_byte_off: usize, end_next: bool) -> [i32; 3] {
        const ALU_STATE: u32 = 22;
        const REG_ZERO: u32 = 24;
        const REG_IMM: u32 = 25;
        const OUT_ALU0: u32 = 1;
        const OUT_IMM1: u32 = 6;
        mme2_inst(
            end_next,
            ALU_STATE,
            REG_ZERO,
            REG_IMM,
            REG_ZERO,
            (src_byte_off / 4) as u16,
            OUT_IMM1,
            OUT_ALU0,
            (dst_byte_off / 4) as u16,
        )
    }

    const fn mme2_idle() -> [i32; 3] {
        const REG_ZERO: u32 = 24;
        mme2_inst(false, 0, REG_ZERO, REG_ZERO, REG_ZERO, 0, 0, 0, 0)
    }

    #[test]
    fn register_window_tables_match_classification_and_shadow_rules() {
        let ctrl_method = ThreedClassState::SHADOW_RAM_CONTROL_OFFSET / 4;
        let tracked_start_method = SHADOW_TRACKED_START as usize / 4;

        for method in 0..ENGINE_METHOD_END {
            let is_plain = classify_register(method * 4) == CLASS_PLAIN;
            let expected_passthrough = u8::from(is_plain && method != ctrl_method);
            let expected_track = u8::from(is_plain && method >= tracked_start_method);
            assert_eq!(
                WINDOW_PLAIN_PASSTHROUGH[method], expected_passthrough,
                "passthrough plain mismatch at method {method:#x}"
            );
            assert_eq!(
                WINDOW_PLAIN_TRACK[method], expected_track,
                "track plain mismatch at method {method:#x}"
            );
        }
    }

    #[test]
    fn mme1_jit_register_window_matches_slow_path_across_all_shadow_modes() {
        let low_a = offset_of!(ThreedClassState, line_length_in); // 0x180 (< 0x200)
        let low_b = offset_of!(ThreedClassState, line_count); // 0x184 (< 0x200)
        let vb = offset_of!(ThreedClassState, vertex_buffer_state);
        let mask_reg = offset_of!(ThreedClassState, rt_color_mask);
        let point_reg = offset_of!(ThreedClassState, point_size);
        let early_z = offset_of!(ThreedClassState, early_z_force);
        let scratch = offset_of!(ThreedClassState, set_mme_shadow_scratch);

        // Exercises:
        // 1-2: < 0x200 plain writes (shadow-isolated in Track modes)
        // 3:   >= 0x200 plain changed write (VB group)
        // 4:   >= 0x200 plain redundant write (same live value 0x3f80_0000 -> no dirty bit,
        //      still updates shadow in Track modes)
        // 5:   >= 0x200 plain changed write (RtMask group)
        // 6:   >= 0x200 unmapped plain write (scratch[0] -> dirty_groups == 0)
        // 7:   side-effect write (BLEND_ENABLE_COMMON -> fans out to blend_enable[0..8])
        // 8:   side-effect write (INDEX_BUFFER_COUNT -> sets draw_indexed)
        // 9:   side-effect write (SET_FALCON_04 -> sets scratch[0] = 1)
        // 10:  deps write (SYNCPOINT_ACTION -> increments syncpoint 7)
        // 11:  read of inline-written register + write to scratch[2] (tests Stacked-Borrows read)
        // 12:  read of RENDER_ENABLE_CONDITION (must return 0) + write to early_z
        let code = [
            mme1_fetch_send_at(low_a),
            mme1_fetch_send_at(low_b),
            mme1_fetch_send_at(vb),
            mme1_fetch_send_at(point_reg),
            mme1_fetch_send_at(mask_reg),
            mme1_fetch_send_at(scratch),
            mme1_fetch_send_at(BLEND_ENABLE_COMMON),
            mme1_fetch_send_at(INDEX_BUFFER_COUNT),
            mme1_fetch_send_at(SET_FALCON_04),
            mme1_fetch_send_at(SYNCPOINT_ACTION),
            mme1_read_to(2, vb),
            mme1_set_method(scratch + 8, 0),
            mme1_send_reg(2, 1),
            mme1_read_to(3, RENDER_ENABLE_CONDITION),
            mme1_set_method(early_z, 0),
            mme1_exit(mme1_send_reg(3, 0)),
            MME1_NOP,
            MME1_NOP,
        ];
        let args = [
            0x0000_0040, // low_a (< 0x200)
            0x0000_0002, // low_b (< 0x200)
            0x5555_0009, // vb (changed)
            0x3F80_0000, // point_reg (redundant vs live!)
            0x0000_000A, // mask_reg (changed)
            0x7777_0001, // scratch[0] (unmapped)
            0,           // BLEND_ENABLE_COMMON (side effect)
            12,          // INDEX_BUFFER_COUNT (side effect)
            0,           // SET_FALCON_04 (side effect)
            7,           // SYNCPOINT_ACTION (deps, syncpoint 7)
        ];

        let compiled = MacroCompiled::compile(&code).expect("MME1 macro compiles");
        let jit = MacroJit::compile_mme1(&compiled, true).expect("MME1 JIT compiles");

        for mode in 0..4 {
            let mut fast = WindowTestTarget::new(true);
            let mut slow = WindowTestTarget::new(false);
            fast.seed_and_select_mode(mode);
            slow.seed_and_select_mode(mode);

            let mut interp = MacroInterpreter::new();
            *interp.fifo_mut() = fifo_words(&args);
            interp.execute(&code, &mut slow, 0);

            let mut fifo = fifo_words(&args);
            jit.execute_mme1(&mut fifo, &mut fast, 0);

            assert!(fifo.is_empty());
            assert!(interp.fifo_mut().is_empty());
            fast.assert_equivalent(&mut slow, &format!("MME1 mode={mode}"));

            // Strict < 0x200 shadow isolation in every mode: shadow RAM below
            // SHADOW_TRACKED_START must remain zeroed.
            for off in (0..SHADOW_TRACKED_START as usize).step_by(4) {
                assert_eq!(
                    fast.shadow_read(off),
                    0,
                    "MME1 mode={mode}: shadow[{off:#x}] polluted below 0x200"
                );
            }

            // Verify inline vs slow write counts:
            // Total writes = 12 (2 low + 4 plain>=0x200 + 4 side-effect/deps + 2 post-read plain>=0x200).
            assert_eq!(slow.slow_writes, 12);
            let expected_fast_slow_writes = match mode {
                // MethodTrack / MethodTrackWithFilter: 2 low (< 0x200) + 4 side-effect/deps = 6.
                0 | 1 => 6,
                // MethodPassthrough: only 4 side-effect/deps (even < 0x200 plain writes go inline!).
                2 => 4,
                // MethodReplay: count == 0 window routes all 12 writes to slow path.
                _ => 12,
            };
            assert_eq!(
                fast.slow_writes, expected_fast_slow_writes,
                "MME1 mode={mode}: unexpected slow-path write count"
            );
            // Verify inline vs slow read counts:
            // Total reads = 2 (plain `vb` + callback `RENDER_ENABLE_CONDITION`).
            // Modes 0..=2 read `vb` inline and only hit slow path for `RENDER_ENABLE_CONDITION`;
            // Mode 3 (MethodReplay, count == 0) routes both reads to slow path.
            assert_eq!(slow.slow_reads(), 2);
            let expected_fast_slow_reads = if mode == 3 { 2 } else { 1 };
            assert_eq!(
                fast.slow_reads(),
                expected_fast_slow_reads,
                "MME1 mode={mode}: unexpected slow-path read count"
            );
        }
    }

    #[test]
    fn mme1_jit_mid_macro_shadow_mode_transitions() {
        let ctrl = ThreedClassState::SHADOW_RAM_CONTROL_OFFSET;
        let low = offset_of!(ThreedClassState, line_length_in); // 0x180 (< 0x200)
        let vb = offset_of!(ThreedClassState, vertex_buffer_state);
        let mask_reg = offset_of!(ThreedClassState, rt_color_mask);
        let scratch = offset_of!(ThreedClassState, set_mme_shadow_scratch);

        // Starts in MethodReplay (count = 0 window):
        // 1. write `vb` in Replay -> slow path replays seeded shadow value (0x1111_0001)
        // 2. write `ctrl = MethodTrack (0)` -> slow path + renew_window activates TRACK window
        // 3. write `low` (< 0x200) -> slow path (no shadow write)
        // 4. write `vb` -> INLINE (updates live + shadow + VB dirty bit)
        // 5. write `mask_reg` -> INLINE (updates live + shadow + RtMask dirty bit)
        // 6. write `ctrl = MethodPassthrough (2)` -> slow path + renew_window activates PASSTHROUGH
        // 7. write `vb` -> INLINE (updates live ONLY, leaves shadow at step 4's value)
        // 8. write `scratch` -> INLINE (unmapped, live ONLY)
        // 9. write `ctrl = MethodReplay (3)` -> slow path + renew_window sets count = 0
        // 10. write `vb` -> slow path replays step 4's tracked shadow value (NOT step 7's!)
        let code = [
            mme1_fetch_send_at(vb),
            mme1_fetch_send_at(ctrl),
            mme1_fetch_send_at(low),
            mme1_fetch_send_at(vb),
            mme1_fetch_send_at(mask_reg),
            mme1_fetch_send_at(ctrl),
            mme1_fetch_send_at(vb),
            mme1_fetch_send_at(scratch),
            mme1_fetch_send_at(ctrl),
            mme1_exit(mme1_fetch_send_at(vb)),
            MME1_NOP,
            MME1_NOP,
        ];
        let args = [
            0xDEAD_0001_u32 as i32,                               // 1: ignored in Replay
            SetMmeShadowRamControlMode::MethodTrack as i32,       // 2: switch Replay -> Track
            0x0000_0080,                                          // 3: low (< 0x200)
            0xAAAA_1234_u32 as i32, // 4: tracked in both live + shadow
            0x0000_000D,            // 5: tracked in both live + shadow
            SetMmeShadowRamControlMode::MethodPassthrough as i32, // 6: switch Track -> Passthrough
            0xBBBB_5678_u32 as i32, // 7: passthrough live only
            0xCCCC_9999_u32 as i32, // 8: passthrough live only
            SetMmeShadowRamControlMode::MethodReplay as i32, // 9: switch Passthrough -> Replay
            0xDEAD_0002_u32 as i32, // 10: ignored in Replay -> replays 0xAAAA_1234
        ];

        let compiled = MacroCompiled::compile(&code).expect("MME1 transition macro compiles");
        let jit = MacroJit::compile_mme1(&compiled, true).expect("MME1 JIT compiles");

        let mut fast = WindowTestTarget::new(true);
        let mut slow = WindowTestTarget::new(false);
        // Start in MethodReplay so initial window has count == 0!
        fast.seed_and_select_mode(SetMmeShadowRamControlMode::MethodReplay as i32);
        slow.seed_and_select_mode(SetMmeShadowRamControlMode::MethodReplay as i32);
        assert!(fast.register_window().is_some());

        let mut interp = MacroInterpreter::new();
        *interp.fifo_mut() = fifo_words(&args);
        interp.execute(&code, &mut slow, 0);

        let mut fifo = fifo_words(&args);
        jit.execute_mme1(&mut fifo, &mut fast, 0);

        fast.assert_equivalent(&mut slow, "MME1 mid-macro transitions");
        // Final `vb` must equal the value written inline during Track (step 4), replayed at step 10.
        assert_eq!(fast.fx.read(vb), 0xAAAA_1234_u32 as i32);
        assert_eq!(fast.shadow_read(vb), 0xAAAA_1234_u32 as i32);
        // Step 3 (< 0x200) wrote live but NOT shadow RAM.
        assert_eq!(fast.fx.read(low), 0x0000_0080);
        assert_eq!(fast.shadow_read(low), 0);
        // Step 8 happened in Passthrough: live updated, shadow stayed at seeded 0x2222_0001.
        assert_eq!(fast.fx.read(scratch), 0xCCCC_9999_u32 as i32);
        assert_eq!(fast.shadow_read(scratch), 0x2222_0001);
        // Slow writes: step 1 (Replay) + step 2 (ctrl) + step 3 (< 0x200 in Track)
        // + step 6 (ctrl) + step 9 (ctrl) + step 10 (Replay) = 6.
        // Steps 4, 5, 7, 8 MUST have gone inline!
        assert_eq!(slow.slow_writes, 10);
        assert_eq!(fast.slow_writes, 6);
    }

    #[test]
    fn mme2_jit_register_window_matches_slow_path_across_all_shadow_modes_and_transitions() {
        let ctrl = ThreedClassState::SHADOW_RAM_CONTROL_OFFSET;
        let low_a = offset_of!(ThreedClassState, line_length_in); // 0x180 (< 0x200)
        let vb = offset_of!(ThreedClassState, vertex_buffer_state);
        let mask_reg = offset_of!(ThreedClassState, rt_color_mask);
        let point_reg = offset_of!(ThreedClassState, point_size);
        let early_z = offset_of!(ThreedClassState, early_z_force);
        let scratch = offset_of!(ThreedClassState, set_mme_shadow_scratch);

        // Part A: All 4 shadow modes with plain, < 0x200, redundant, unmapped,
        // side-effect, deps, and STATE-read-then-inline-write instructions.
        let insts_all_modes = [
            mme2_emit_load(low_a, false),                            // 1: < 0x200
            mme2_emit_load(vb, false),                               // 2: plain >= 0x200 (changed)
            mme2_emit_load(point_reg, false), // 3: plain >= 0x200 (redundant)
            mme2_emit_load(mask_reg, false),  // 4: plain >= 0x200 (changed)
            mme2_emit_load(scratch, false),   // 5: plain >= 0x200 (unmapped)
            mme2_emit_load(BLEND_ENABLE_COMMON, false), // 6: side effect
            mme2_emit_load(INDEX_BUFFER_COUNT, false), // 7: side effect
            mme2_emit_load(SYNCPOINT_ACTION, false), // 8: deps
            mme2_state_copy(vb, scratch + 8, false), // 9: STATE read + inline write
            mme2_state_copy(RENDER_ENABLE_CONDITION, early_z, true), // 10: read callback -> 0 + write
            mme2_idle(),
        ];
        let code_all_modes: Vec<i32> = insts_all_modes.into_iter().flatten().collect();
        let (jit_all, _) =
            MacroJit::compile_mme2(&code_all_modes, 0, true).expect("MME2 JIT compiles");

        let arg0 = 0x0000_0050; // low_a
        let tail_args = [
            0x6666_0007, // vb
            0x3F80_0000, // point_reg (redundant)
            0x0000_000C, // mask_reg
            0x7777_0005, // scratch
            0,           // BLEND_ENABLE_COMMON
            24,          // INDEX_BUFFER_COUNT
            7,           // SYNCPOINT_ACTION
        ];

        for mode in 0..4 {
            let mut fast = WindowTestTarget::new(true);
            let mut slow = WindowTestTarget::new(false);
            fast.seed_and_select_mode(mode);
            slow.seed_and_select_mode(mode);

            let mut shared_slow = Mme2SharedState::new();
            let mut fifo_slow = fifo_words(&tail_args);
            execute_mme2(
                &code_all_modes,
                0,
                arg0,
                &mut fifo_slow,
                &mut shared_slow,
                &mut slow,
                None,
                None,
            );

            let mut shared_fast = Mme2SharedState::new();
            let mut fifo_fast = fifo_words(&tail_args);
            jit_all.execute_mme2(
                &mut fifo_fast,
                &mut shared_fast,
                &mut fast,
                None,
                None,
                arg0,
            );

            fast.assert_equivalent(&mut slow, &format!("MME2 mode={mode}"));
            for off in (0..SHADOW_TRACKED_START as usize).step_by(4) {
                assert_eq!(
                    fast.shadow_read(off),
                    0,
                    "MME2 mode={mode}: shadow[{off:#x}] polluted below 0x200"
                );
            }

            assert_eq!(slow.slow_writes, 10);
            let expected_fast_slow_writes = match mode {
                0 | 1 => 4, // 1 low (< 0x200) + 3 side-effect/deps
                2 => 3,     // only 3 side-effect/deps
                _ => 10,    // Replay: all 10
            };
            assert_eq!(
                fast.slow_writes, expected_fast_slow_writes,
                "MME2 mode={mode}: unexpected slow-path write count"
            );
            assert_eq!(slow.slow_reads(), 2);
            let expected_fast_slow_reads = if mode == 3 { 2 } else { 1 };
            assert_eq!(
                fast.slow_reads(),
                expected_fast_slow_reads,
                "MME2 mode={mode}: unexpected slow-path read count"
            );
        }

        // Part B: Mid-macro transitions starting in MethodReplay:
        // Replay -> MethodTrack -> MethodPassthrough -> MethodReplay.
        let insts_trans = [
            mme2_emit_load(vb, false),       // 1: Replay (slow)
            mme2_emit_load(ctrl, false),     // 2: -> MethodTrack (slow + renew)
            mme2_emit_load(low_a, false),    // 3: < 0x200 in Track (slow, no shadow)
            mme2_emit_load(vb, false),       // 4: Track (INLINE: live + shadow)
            mme2_emit_load(mask_reg, false), // 5: Track (INLINE: live + shadow)
            mme2_emit_load(ctrl, false),     // 6: -> MethodPassthrough (slow + renew)
            mme2_emit_load(vb, false),       // 7: Passthrough (INLINE: live only)
            mme2_emit_load(ctrl, false),     // 8: -> MethodReplay (slow + renew)
            mme2_emit_load(vb, true),        // 9: Replay (slow: replays step 4!)
            mme2_idle(),
        ];
        let code_trans: Vec<i32> = insts_trans.into_iter().flatten().collect();
        let (jit_trans, _) =
            MacroJit::compile_mme2(&code_trans, 0, true).expect("MME2 transition JIT compiles");

        let trans_arg0 = 0xDEAD_0010_u32 as i32;
        let trans_tail = [
            SetMmeShadowRamControlMode::MethodTrack as i32,
            0x0000_00A0,
            0x1357_2468,
            0x0000_000E,
            SetMmeShadowRamControlMode::MethodPassthrough as i32,
            0x2468_1357,
            SetMmeShadowRamControlMode::MethodReplay as i32,
            0xDEAD_0020_u32 as i32,
        ];

        let mut fast = WindowTestTarget::new(true);
        let mut slow = WindowTestTarget::new(false);
        fast.seed_and_select_mode(SetMmeShadowRamControlMode::MethodReplay as i32);
        slow.seed_and_select_mode(SetMmeShadowRamControlMode::MethodReplay as i32);

        let mut shared_slow = Mme2SharedState::new();
        let mut fifo_slow = fifo_words(&trans_tail);
        execute_mme2(
            &code_trans,
            0,
            trans_arg0,
            &mut fifo_slow,
            &mut shared_slow,
            &mut slow,
            None,
            None,
        );

        let mut shared_fast = Mme2SharedState::new();
        let mut fifo_fast = fifo_words(&trans_tail);
        jit_trans.execute_mme2(
            &mut fifo_fast,
            &mut shared_fast,
            &mut fast,
            None,
            None,
            trans_arg0,
        );

        fast.assert_equivalent(&mut slow, "MME2 mid-macro transitions");
        assert_eq!(fast.fx.read(vb), 0x1357_2468);
        assert_eq!(fast.shadow_read(vb), 0x1357_2468);
        assert_eq!(fast.fx.read(low_a), 0x0000_00A0);
        assert_eq!(fast.shadow_read(low_a), 0);
        // Slow writes: steps 1, 2, 3, 6, 8, 9 = 6; steps 4, 5, 7 went INLINE!
        assert_eq!(slow.slow_writes, 9);
        assert_eq!(fast.slow_writes, 6);
    }

    #[test]
    fn write_packets_non_inc_roundtrip_preserves_dirty_and_vb_elements_stream_inline() {
        let rt_mask = offset_of!(ThreedClassState, rt_color_mask) / 4;
        let vb = offset_of!(ThreedClassState, vertex_buffer_state) / 4;
        let depth_en = offset_of!(ThreedClassState, depth_test_enable) / 4;
        let rt_sel = AMPERE_SET_ROOT_TABLE_SELECTOR / 4;
        let rt_load = AMPERE_LOAD_ROOT_TABLE / 4;

        for mode in 0..4 {
            let mut bulk = make_fx();
            let mut single = make_fx();
            for fx in [&mut bulk, &mut single] {
                fx.td
                    .set_shadow_ram_control(SetMmeShadowRamControlMode::MethodTrack as i32);
                fx.write(rt_mask * 4, 0x1111);
                fx.write(depth_en * 4, 1);
                fx.write(vb * 4, 0x100);
                fx.write((vb + 1) * 4, 0x200);
                fx.write(AMPERE_SET_ROOT_TABLE_SELECTOR, 0x0002);

                fx.td.set_shadow_ram_control(mode);
                fx.td.state_updater = StateUpdater::new();
                fx.sbu = SupportBufferUpdater::new();
            }

            // 1) NonInc [A, A] (redundant): must NOT mark RtMask dirty.
            let redundant = [packet(SecOp::NonIncMethod, rt_mask, 2), 0x1111, 0x1111];
            {
                let mut fast_deps = TestFastDeps {
                    mm: &bulk.mm,
                    bm: &mut bulk.bm,
                    bc: &mut bulk.bc,
                    sbu: &mut bulk.sbu,
                    gets: 0,
                };
                assert_eq!(
                    bulk.td
                        .write_packets_with_deps(&redundant, &mut fast_deps, None, None)
                        .consumed,
                    redundant.len()
                );
                assert_eq!(fast_deps.gets, 0);
            }
            single.write(rt_mask * 4, 0x1111);
            single.write(rt_mask * 4, 0x1111);
            assert_eq!(
                bulk.td
                    .state_updater
                    .is_group_dirty(crate::engine::threed::state_updater::RT_COLOR_MASK_INDEX),
                single
                    .td
                    .state_updater
                    .is_group_dirty(crate::engine::threed::state_updater::RT_COLOR_MASK_INDEX),
                "mode={mode}: redundant NonInc dirty mismatch"
            );
            assert!(
                !bulk
                    .td
                    .state_updater
                    .is_group_dirty(crate::engine::threed::state_updater::RT_COLOR_MASK_INDEX),
                "mode={mode}: redundant NonInc [A, A] must stay clean"
            );

            // 2) NonInc [B, A] round-trip: even though final value equals initial
            //    value `A`, writing `B` then `A` MUST mark the group dirty in
            //    non-Replay modes (matching per-word dispatch)!
            let roundtrip = [packet(SecOp::NonIncMethod, rt_mask, 2), 0x2222, 0x1111];
            {
                let mut fast_deps = TestFastDeps {
                    mm: &bulk.mm,
                    bm: &mut bulk.bm,
                    bc: &mut bulk.bc,
                    sbu: &mut bulk.sbu,
                    gets: 0,
                };
                assert_eq!(
                    bulk.td
                        .write_packets_with_deps(&roundtrip, &mut fast_deps, None, None)
                        .consumed,
                    roundtrip.len()
                );
                assert_eq!(fast_deps.gets, 0);
            }
            single.write(rt_mask * 4, 0x2222);
            single.write(rt_mask * 4, 0x1111);
            assert_eq!(
                bulk.td
                    .state_updater
                    .is_group_dirty(crate::engine::threed::state_updater::RT_COLOR_MASK_INDEX),
                single
                    .td
                    .state_updater
                    .is_group_dirty(crate::engine::threed::state_updater::RT_COLOR_MASK_INDEX),
                "mode={mode}: NonInc [B, A] dirty mismatch"
            );
            if mode != SetMmeShadowRamControlMode::MethodReplay as i32 {
                assert!(
                    bulk.td
                        .state_updater
                        .is_group_dirty(crate::engine::threed::state_updater::RT_COLOR_MASK_INDEX),
                    "mode={mode}: NonInc [B, A] must preserve dirty bit"
                );
            }

            // 3) Inline index streams (`VB_ELEMENT_U8/U16/U32`) must be consumed
            //    inside `write_packets_with_deps` without querying `fast_deps`.
            let vb_stream = [
                packet(SecOp::NonIncMethod, VB_ELEMENT_U8 / 4, 2),
                0x0302_0100,
                0x0706_0504,
                packet(SecOp::NonIncMethod, VB_ELEMENT_U16 / 4, 2),
                0x0001_0000,
                0x0003_0002,
                packet(SecOp::NonIncMethod, VB_ELEMENT_U32 / 4, 2),
                10,
                11,
            ];
            {
                let mut fast_deps = TestFastDeps {
                    mm: &bulk.mm,
                    bm: &mut bulk.bm,
                    bc: &mut bulk.bc,
                    sbu: &mut bulk.sbu,
                    gets: 0,
                };
                assert_eq!(
                    bulk.td
                        .write_packets_with_deps(&vb_stream, &mut fast_deps, None, None)
                        .consumed,
                    vb_stream.len(),
                    "mode={mode}: VB_ELEMENT stream consumed"
                );
                assert_eq!(
                    fast_deps.gets, 0,
                    "mode={mode}: VB_ELEMENT stream must not lock fast_deps"
                );
            }
            single.write(VB_ELEMENT_U8, 0x0302_0100);
            single.write(VB_ELEMENT_U8, 0x0706_0504);
            single.write(VB_ELEMENT_U16, 0x0001_0000);
            single.write(VB_ELEMENT_U16, 0x0003_0002);
            single.write(VB_ELEMENT_U32, 10);
            single.write(VB_ELEMENT_U32, 11);
            assert_eq!(
                bulk.td.draw_state.ib_streamer.has_inline_index_data(),
                single.td.draw_state.ib_streamer.has_inline_index_data(),
                "mode={mode}: inline index streamer state mismatch"
            );

            // 4) Ampere root table OneInc + NonInc: single `fast_deps.get()` per
            //    packet and exact parity across all shadow modes.
            let root_words = [
                packet(SecOp::OneInc, rt_sel, 4),
                0x0001,
                0x1111_0001,
                0x1111_0002,
                0x1111_0003,
                packet(SecOp::NonIncMethod, rt_load, 2),
                0x2222_0001,
                0x2222_0002,
            ];
            {
                let mut fast_deps = TestFastDeps {
                    mm: &bulk.mm,
                    bm: &mut bulk.bm,
                    bc: &mut bulk.bc,
                    sbu: &mut bulk.sbu,
                    gets: 0,
                };
                assert_eq!(
                    bulk.td
                        .write_packets_with_deps(&root_words, &mut fast_deps, None, None)
                        .consumed,
                    root_words.len(),
                    "mode={mode}: root table burst consumed"
                );
                assert_eq!(
                    fast_deps.gets, 2,
                    "mode={mode}: root table must acquire fast_deps once per packet"
                );
            }
            single.write(AMPERE_SET_ROOT_TABLE_SELECTOR, 0x0001);
            single.write(AMPERE_LOAD_ROOT_TABLE, 0x1111_0001);
            single.write(AMPERE_LOAD_ROOT_TABLE, 0x1111_0002);
            single.write(AMPERE_LOAD_ROOT_TABLE, 0x1111_0003);
            single.write(AMPERE_LOAD_ROOT_TABLE, 0x2222_0001);
            single.write(AMPERE_LOAD_ROOT_TABLE, 0x2222_0002);

            // 5) `try_write_plain_increasing_batch` parity + rejection on side effects.
            assert!(
                !bulk
                    .td
                    .try_write_plain_increasing_batch(BLEND_ENABLE_COMMON / 4, &[1])
            );
            assert!(
                bulk.td
                    .try_write_plain_increasing_batch(vb, &[0x999, 0x888, 0x777])
            );
            single.write(vb * 4, 0x999);
            single.write((vb + 1) * 4, 0x888);
            single.write((vb + 2) * 4, 0x777);

            for g in 0..28 {
                assert_eq!(
                    bulk.td.state_updater.is_group_dirty(g),
                    single.td.state_updater.is_group_dirty(g),
                    "mode={mode}: group {g} dirty mismatch"
                );
            }
            for reg in 0..REGISTER_COUNT {
                let off = (reg * 4) as i32;
                assert_eq!(
                    bulk.td.state.read(off),
                    single.td.state.read(off),
                    "mode={mode}: register {off:#x} mismatch"
                );
            }
        }
    }

    #[test]
    fn mme1_and_mme2_jit_dynamic_inline_reads_respect_callback_oob_and_replay() {
        let vb = offset_of!(ThreedClassState, vertex_buffer_state);
        let scratch = offset_of!(ThreedClassState, set_mme_shadow_scratch);

        // MME1 macro: reads register at dynamic method `arg0` (`ReadImmediate`
        // with `a = R1, imm = 0`) and stores result into `scratch[0]`.
        let mme1_code = [
            mme1_imm(5, 1, 2, 1, 0), // r2 = read(r1 + 0)
            mme1_set_method(scratch, 0),
            mme1_exit(mme1_send_reg(2, 0)),
            MME1_NOP,
            MME1_NOP,
        ];
        let compiled = MacroCompiled::compile(&mme1_code).expect("MME1 compiles");
        let jit1 = MacroJit::compile_mme1(&compiled, true).expect("MME1 JIT compiles");

        // MME2 macro: `ALU0 = STATE(LOAD0 + 0)` (dynamic!), emit `ALU0` to `scratch`.
        const REG_ZERO: u32 = 24;
        const REG_LOAD0: u32 = 28;
        const ALU_STATE: u32 = 22;
        const OUT_ALU0: u32 = 1;
        const OUT_IMM1: u32 = 6;
        let mme2_code: Vec<i32> = [
            mme2_inst(
                true,
                ALU_STATE,
                REG_ZERO,
                REG_LOAD0,
                REG_ZERO,
                0,
                OUT_IMM1,
                OUT_ALU0,
                (scratch / 4) as u16,
            ),
            mme2_idle(),
        ]
        .into_iter()
        .flatten()
        .collect();
        let (jit2, _) = MacroJit::compile_mme2(&mme2_code, 0, true).expect("MME2 JIT compiles");

        let cases = [
            // (method_index, expected_slow_reads_in_track, expected_value)
            ((vb / 4) as i32, 0usize, 0x3333_0001_i32),
            ((RENDER_ENABLE_CONDITION / 4) as i32, 1usize, 0i32),
            (0x0E10_i32, 1usize, 0i32), // >= ENGINE_METHOD_END (OOB of window)
        ];

        for &(method_arg, expected_track_slow_reads, expected_val) in &cases {
            for mode in [
                SetMmeShadowRamControlMode::MethodTrackWithFilter as i32,
                SetMmeShadowRamControlMode::MethodReplay as i32,
            ] {
                let expected_reads = if mode == SetMmeShadowRamControlMode::MethodReplay as i32 {
                    1
                } else {
                    expected_track_slow_reads
                };

                // MME1 slice execution
                let mut t1 = WindowTestTarget::new(true);
                t1.seed_and_select_mode(mode);
                jit1.execute_mme1_slice(&[], &mut t1, method_arg);
                assert_eq!(
                    t1.slow_reads(),
                    expected_reads,
                    "MME1 dynamic read method={method_arg:#x} mode={mode}"
                );
                if mode != SetMmeShadowRamControlMode::MethodReplay as i32 {
                    assert_eq!(t1.fx.read(scratch), expected_val);
                }

                // MME2 slice execution
                let mut t2 = WindowTestTarget::new(true);
                t2.seed_and_select_mode(mode);
                let mut sh = Mme2SharedState::new();
                jit2.execute_mme2_slice(&[], &mut sh, &mut t2, None, None, method_arg);
                assert_eq!(
                    t2.slow_reads(),
                    expected_reads,
                    "MME2 dynamic read method={method_arg:#x} mode={mode}"
                );
                if mode != SetMmeShadowRamControlMode::MethodReplay as i32 {
                    assert_eq!(t2.fx.read(scratch), expected_val);
                }
            }
        }
    }

    #[test]
    fn consume_plain_run_handles_non_inc_and_one_inc_on_packet_one() {
        let rt_mask = offset_of!(ThreedClassState, rt_color_mask) / 4;
        let vb = offset_of!(ThreedClassState, vertex_buffer_state) / 4;

        for mode in [
            SetMmeShadowRamControlMode::MethodTrack as i32,
            SetMmeShadowRamControlMode::MethodTrackWithFilter as i32,
            SetMmeShadowRamControlMode::MethodPassthrough as i32,
            SetMmeShadowRamControlMode::MethodReplay as i32,
        ] {
            let mut bulk = make_fx();
            let mut single = make_fx();
            for fx in [&mut bulk, &mut single] {
                fx.td
                    .set_shadow_ram_control(SetMmeShadowRamControlMode::MethodTrack as i32);
                fx.write(rt_mask * 4, 0x1111);
                fx.write(vb * 4, 0x0100);
                fx.write((vb + 1) * 4, 0x0200);
                fx.td.set_shadow_ram_control(mode);
                fx.td.state_updater = StateUpdater::new();
            }

            // Packet #1 is NonInc (>1 word roundtrip), followed by OneInc (1, 2,
            // and 3-word roundtrip) and Immd in one uninterrupted plain run.
            let words = [
                packet(SecOp::NonIncMethod, rt_mask, 2),
                0x2222,
                0x1111,
                packet(SecOp::OneInc, vb, 1),
                0x0101,
                packet(SecOp::OneInc, vb, 2),
                0x0102,
                0x0202,
                packet(SecOp::OneInc, vb, 3),
                0x0103,
                0x0999,
                0x0202,
                packet(SecOp::ImmdDataMethod, rt_mask + 1, 0x7),
            ];
            {
                let mut fast_deps = TestFastDeps {
                    mm: &bulk.mm,
                    bm: &mut bulk.bm,
                    bc: &mut bulk.bc,
                    sbu: &mut bulk.sbu,
                    gets: 0,
                };
                assert_eq!(
                    bulk.td
                        .write_packets_with_deps(&words, &mut fast_deps, None, None)
                        .consumed,
                    words.len(),
                    "mode={mode}: entire plain run consumed"
                );
                assert_eq!(fast_deps.gets, 0);
            }
            single.write(rt_mask * 4, 0x2222);
            single.write(rt_mask * 4, 0x1111);
            single.write(vb * 4, 0x0101);
            single.write(vb * 4, 0x0102);
            single.write((vb + 1) * 4, 0x0202);
            single.write(vb * 4, 0x0103);
            single.write((vb + 1) * 4, 0x0999);
            single.write((vb + 1) * 4, 0x0202);
            single.write((rt_mask + 1) * 4, 0x7);

            for g in 0..28 {
                assert_eq!(
                    bulk.td.state_updater.is_group_dirty(g),
                    single.td.state_updater.is_group_dirty(g),
                    "mode={mode}: group {g} dirty mismatch"
                );
            }
            for reg in 0..REGISTER_COUNT {
                assert_eq!(
                    bulk.read(reg * 4),
                    single.read(reg * 4),
                    "mode={mode}: register {reg:#x} mismatch"
                );
            }
        }
    }

    #[test]
    fn set_object_ampere_stays_inline_once_ampere_mode_is_active() {
        let mut fx = make_fx();
        let rt_mask = offset_of!(ThreedClassState, rt_color_mask) / 4;
        let ampere_class = 0xC797_i32;

        // Before Ampere mode is active, an Ampere `SET_OBJECT` (`method = 0`)
        // must break out of the subchannel-0 burst so `GPFifoClass` emits
        // `SetAmpereMode(true)`.
        let words = [
            packet(SecOp::IncMethod, 0, 1),
            ampere_class,
            packet(SecOp::ImmdDataMethod, rt_mask, 0xA),
        ];
        {
            let mut fast_deps = TestFastDeps {
                mm: &fx.mm,
                bm: &mut fx.bm,
                bc: &mut fx.bc,
                sbu: &mut fx.sbu,
                gets: 0,
            };
            assert_eq!(
                fx.td
                    .write_packets_with_deps(&words, &mut fast_deps, Some(&mut fx.fifo), None)
                    .consumed,
                0,
                "initial Ampere SET_OBJECT must break to activate Ampere mode"
            );
        }

        // Activate Ampere mode on `GPFifoClass`; repeat Ampere `SET_OBJECT`
        // packets (both `IncMethod(0, 1)` and `NonIncMethod(0, 1)`) must now
        // stay inline without breaking the burst.
        assert_eq!(
            fx.fifo.write(0, ampere_class, None, 0),
            crate::engine::gpfifo::gpfifo_class::FifoRegisterAction::SetAmpereMode(true)
        );
        let repeat_words = [
            packet(SecOp::IncMethod, 0, 1),
            ampere_class,
            packet(SecOp::NonIncMethod, 0, 1),
            0xC7C0_i32,
            packet(SecOp::ImmdDataMethod, rt_mask, 0xB),
        ];
        {
            let mut fast_deps = TestFastDeps {
                mm: &fx.mm,
                bm: &mut fx.bm,
                bc: &mut fx.bc,
                sbu: &mut fx.sbu,
                gets: 0,
            };
            assert_eq!(
                fx.td
                    .write_packets_with_deps(
                        &repeat_words,
                        &mut fast_deps,
                        Some(&mut fx.fifo),
                        None
                    )
                    .consumed,
                repeat_words.len(),
                "repeat Ampere SET_OBJECT must execute inline once Ampere mode is active"
            );
        }
        assert_eq!(fx.fifo.read(0), 0xC7C0_i32);
        assert_eq!(fx.read(rt_mask * 4), 0xB);
    }

    #[test]
    fn sub0_burst_consumes_zero_nop_padding_and_zero_count_headers_inline() {
        let mut fx = make_fx();
        let rt_mask = offset_of!(ThreedClassState, rt_color_mask) / 4;
        assert_eq!(
            fx.fifo.write(0, 0xC797_i32, None, 0),
            crate::engine::gpfifo::gpfifo_class::FifoRegisterAction::SetAmpereMode(true)
        );

        // Contiguous `0x0000_0000` NOP padding, zero-count DMA headers, non-DMA
        // `EndPbSegment` NOP, and valid Ampere `SET_OBJECT` must all stay inline
        // without breaking the subchannel-0 burst.
        let end_pb_nop = ((SecOp::EndPbSegment as u32) << 29) as i32;
        let sub1_set_object = ((SecOp::IncMethod as u32) << 29) | (1u32 << 16) | (1u32 << 13);
        let words = [
            0,
            0,
            0,
            packet(SecOp::ImmdDataMethod, rt_mask, 0x3),
            0,
            packet(SecOp::IncMethod, 0, 0),
            packet(SecOp::NonIncMethod, 0, 0),
            packet(SecOp::OneInc, 0, 0),
            end_pb_nop,
            packet(SecOp::IncMethod, 0, 1),
            0xC797_i32,
            packet(SecOp::ImmdDataMethod, rt_mask, 0x9),
            // Different subchannel (subchannel 1) must still break cleanly.
            sub1_set_object as i32,
            0xC7C0_i32,
        ];
        {
            let mut fast_deps = TestFastDeps {
                mm: &fx.mm,
                bm: &mut fx.bm,
                bc: &mut fx.bc,
                sbu: &mut fx.sbu,
                gets: 0,
            };
            assert_eq!(
                fx.td
                    .write_packets_with_deps(&words, &mut fast_deps, Some(&mut fx.fifo), None)
                    .consumed,
                words.len() - 2,
                "NOP padding, zero-count headers, and Ampere SET_OBJECT must stay inline, stopping at subchannel 1"
            );
        }
        assert_eq!(fx.fifo.read(0), 0xC797_i32);
        assert_eq!(fx.read(rt_mask * 4), 0x9);

        // Zero-word NOP padding and zero-count headers also stay inline when
        // `fifo_class` is `None`.
        let no_fifo_words = [
            0,
            0,
            packet(SecOp::IncMethod, 0, 0),
            packet(SecOp::ImmdDataMethod, rt_mask, 0xD),
            0,
        ];
        {
            let mut fast_deps = TestFastDeps {
                mm: &fx.mm,
                bm: &mut fx.bm,
                bc: &mut fx.bc,
                sbu: &mut fx.sbu,
                gets: 0,
            };
            assert_eq!(
                fx.td
                    .write_packets_with_deps(&no_fifo_words, &mut fast_deps, None, None)
                    .consumed,
                no_fifo_words.len(),
                "zero-word NOP padding and zero-count headers must stay inline without fifo_class"
            );
        }
        assert_eq!(fx.read(rt_mask * 4), 0xD);
    }

    #[test]
    fn plain_run_len_matches_register_class_and_packed_table() {
        let mut fx = make_fx();
        let (groups_ptr, _) = fx.td.state_updater.window_pointers();
        for m in 0..ENGINE_METHOD_END {
            let mut expected = 0usize;
            while m + expected < ENGINE_METHOD_END
                && expected < 255
                && REGISTER_CLASS[m + expected] == CLASS_PLAIN
            {
                expected += 1;
            }
            assert_eq!(
                usize::from(PLAIN_RUN_LEN[m]),
                expected,
                "PLAIN_RUN_LEN mismatch at method {m:#x}"
            );
            let packed = fx.td.plain_group_table[m];
            assert_eq!(
                packed as u8, PLAIN_RUN_LEN[m],
                "packed run_len mismatch at method {m:#x}"
            );
            // SAFETY: `groups_ptr` has `ENGINE_METHOD_END` entries.
            let expected_group = unsafe { *groups_ptr.add(m) };
            assert_eq!(
                (packed >> 8) as u8,
                expected_group,
                "packed group mismatch at method {m:#x}"
            );
        }
    }

    #[test]
    fn branchless_consume_plain_run_matches_per_word_dispatch() {
        let rt_mask = offset_of!(ThreedClassState, rt_color_mask) / 4;
        let vb = offset_of!(ThreedClassState, vertex_buffer_state) / 4;
        let probe = make_fx();
        let unmapped_plain = (SHADOW_TRACKED_START_METHOD..ENGINE_METHOD_END)
            .find(|&m| PLAIN_RUN_LEN[m] >= 2 && (probe.td.plain_group_table[m] >> 8) as u8 == 0)
            .expect("unmapped plain register exists");
        drop(probe);

        for mode in [
            SetMmeShadowRamControlMode::MethodPassthrough,
            SetMmeShadowRamControlMode::MethodTrack,
            SetMmeShadowRamControlMode::MethodTrackWithFilter,
        ] {
            let mut bulk = make_fx();
            let mut single = make_fx();
            for fx in [&mut bulk, &mut single] {
                fx.td.set_shadow_ram_control(mode as i32);
                fx.write(rt_mask * 4, 0x0A0A);
                fx.write(vb * 4, 0x1010);
                fx.write((vb + 1) * 4, 0x2020);
                fx.write(unmapped_plain * 4, 0x3030);
                fx.td.state_updater = StateUpdater::new();
            }

            // Includes unchanged writes (must not dirty their group), changed
            // mapped writes, unmapped plain writes (`group == 0`), Inc > 4,
            // NonInc roundtrip, OneInc, and Immd.
            let words = [
                // Unchanged writes on `rt_mask` (group 14) and `vb` (group 28).
                packet(SecOp::ImmdDataMethod, rt_mask, 0x0A0A),
                packet(SecOp::IncMethod, vb, 2),
                0x1010,
                0x2020,
                // Changed write on unmapped plain register (`group == 0`).
                packet(SecOp::IncMethod, unmapped_plain, 2),
                0x4444,
                0x5555,
                // Changed 5-word Inc run on `rt_mask + 1..+6` (exercises count > 4 copy).
                packet(SecOp::IncMethod, rt_mask + 1, 5),
                0x11,
                0x22,
                0x33,
                0x44,
                0x55,
                // NonInc roundtrip returning to initial value (must still dirty).
                packet(SecOp::NonIncMethod, vb + 2, 2),
                0x9999,
                0,
                // OneInc with 3 words.
                packet(SecOp::OneInc, vb + 4, 3),
                0x7777,
                0x8888,
                0x6666,
            ];

            let mut local_dirty = 0u64;
            let (next_idx, pkts) = ThreeDClass::<MockRenderer>::consume_plain_run(
                &mut bulk.td.state,
                bulk.td.plain_group_table,
                &mut local_dirty,
                mode,
                &words,
                0,
            );
            ThreeDClass::<MockRenderer>::flush_local_dirty(&mut bulk.td.state_updater, local_dirty);
            assert_eq!(next_idx, words.len(), "mode={mode:?}: all words consumed");
            assert_eq!(pkts, 6, "mode={mode:?}: all 6 packets consumed");

            single.write(rt_mask * 4, 0x0A0A);
            single.write(vb * 4, 0x1010);
            single.write((vb + 1) * 4, 0x2020);
            single.write(unmapped_plain * 4, 0x4444);
            single.write((unmapped_plain + 1) * 4, 0x5555);
            for (i, v) in [0x11, 0x22, 0x33, 0x44, 0x55].into_iter().enumerate() {
                single.write((rt_mask + 1 + i) * 4, v);
            }
            single.write((vb + 2) * 4, 0x9999);
            single.write((vb + 2) * 4, 0);
            single.write((vb + 4) * 4, 0x7777);
            single.write((vb + 5) * 4, 0x8888);
            single.write((vb + 5) * 4, 0x6666);

            for g in 0..45 {
                assert_eq!(
                    bulk.td.state_updater.is_group_dirty(g),
                    single.td.state_updater.is_group_dirty(g),
                    "mode={mode:?}: group {g} dirty mismatch"
                );
            }
            for reg in 0..REGISTER_COUNT {
                assert_eq!(
                    bulk.read(reg * 4),
                    single.read(reg * 4),
                    "mode={mode:?}: register {reg:#x} mismatch"
                );
            }
            // Verify shadow RAM parity by replaying all touched registers.
            if mode != SetMmeShadowRamControlMode::MethodPassthrough {
                bulk.td
                    .set_shadow_ram_control(SetMmeShadowRamControlMode::MethodReplay as i32);
                single
                    .td
                    .set_shadow_ram_control(SetMmeShadowRamControlMode::MethodReplay as i32);
                for reg in [
                    rt_mask,
                    rt_mask + 1,
                    rt_mask + 5,
                    vb,
                    vb + 2,
                    vb + 4,
                    vb + 5,
                    unmapped_plain,
                ] {
                    bulk.write(reg * 4, -1);
                    single.write(reg * 4, -1);
                    assert_eq!(
                        bulk.read(reg * 4),
                        single.read(reg * 4),
                        "mode={mode:?}: shadow replay mismatch at {reg:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn pb_clean_pages_multi_page_clean_hit_and_overlap_invalidation() {
        struct TestPbDeps<'a> {
            ctx: &'a Arc<GpuContext<MockRenderer>>,
            phys: &'a Arc<PhysicalMemory>,
            mm: &'a Arc<MemoryManager>,
            bm: &'a mut BufferManager,
            bc: &'a mut BufferCache,
            tm: &'a mut TextureManager<MockRenderer>,
            tc: &'a mut TextureCache<MockRenderer>,
            tpc: &'a mut TexturePoolCache<MockRenderer>,
            spc: &'a mut SamplerPoolCache<MockRenderer>,
            sc: &'a mut ShaderCache<MockRenderer>,
            sbu: &'a mut SupportBufferUpdater,
            guest_writes: &'a GuestWriteJournal,
            full_calls: usize,
            bucket_calls: usize,
        }

        impl PacketFastDeps for TestPbDeps<'_> {
            fn get(
                &mut self,
            ) -> (
                &MemoryManager,
                &mut BufferManager,
                &mut BufferCache,
                &mut SupportBufferUpdater,
            ) {
                (&**self.mm, self.bm, self.bc, self.sbu)
            }
        }

        impl PacketDeps<MockRenderer> for TestPbDeps<'_> {
            fn full(&mut self) -> Option<StateUpdaterDeps<'_, MockRenderer>> {
                self.full_calls += 1;
                Some(StateUpdaterDeps {
                    context: self.ctx,
                    memory_manager: self.mm,
                    physical_memory: self.phys,
                    buffer_manager: self.bm,
                    buffer_cache: self.bc,
                    texture_manager: self.tm,
                    texture_cache: self.tc,
                    texture_pool_cache: self.tpc,
                    sampler_pool_cache: self.spc,
                    shader_cache: self.sc,
                    support_buffer_updater: self.sbu,
                    guest_writes: self.guest_writes,
                })
            }

            fn fast_pb_bucket_gens(
                &mut self,
                pa_page: u64,
            ) -> Option<(&MemoryManager, &mut BufferCache, u64)> {
                self.bucket_calls += 1;
                let tex_gen = self.tc.generation_for_64m_bucket(pa_page);
                Some((&**self.mm, self.bc, tex_gen))
            }
        }

        let mut fx = make_fx();
        // Map a 4-page pushbuffer [0x10000..0x14000) -> PA [0x1000..0x5000),
        // a cold disjoint single page 0x15000 -> PA 0x6000,
        // a disjoint UBO page 0x20000 -> PA 0x8000,
        // and a VA alias 0x30000 -> PA 0x2000 (aliases page 1 of the pushbuffer).
        fx.mm.map(0x1000, 0x10000, 0x4000, PteKind::Pitch);
        fx.mm.map(0x6000, 0x15000, 0x1000, PteKind::Pitch);
        fx.mm.map(0x8000, 0x20000, 0x1000, PteKind::Pitch);
        fx.mm.map(0x2000, 0x30000, 0x1000, PteKind::Pitch);

        let mut hosts = [0usize; MAX_PB_CLEAN_MULTI_PAGES];
        let mut full_calls;
        let mut bucket_calls;

        // 1. Cold 4-page check populates `pb_clean_pages` via `full()`.
        {
            let mut deps = TestPbDeps {
                ctx: &fx.ctx,
                phys: &fx.phys,
                mm: &fx.mm,
                bm: &mut fx.bm,
                bc: &mut fx.bc,
                tm: &mut fx.tm,
                tc: &mut fx.tc,
                tpc: &mut fx.tpc,
                spc: &mut fx.spc,
                sc: &mut fx.sc,
                sbu: &mut fx.sbu,
                guest_writes: &fx.guest_writes,
                full_calls: 0,
                bucket_calls: 0,
            };
            let hit = fx
                .td
                .is_pb_range_clean_pa(0x10000, 0x3800, &mut deps, false, &mut hosts);
            assert!(matches!(
                hit,
                Some(PbCleanHit::MultiPage {
                    page_count: 4,
                    last_page_whole: Some(_),
                    ..
                })
            ));
            assert_eq!(deps.full_calls, 1);

            // 2. Second 4-page check hits `pb_clean_pages` with ZERO `full()` calls.
            let hit2 = fx
                .td
                .is_pb_range_clean_pa(0x10000, 0x3800, &mut deps, false, &mut hosts);
            assert!(matches!(
                hit2,
                Some(PbCleanHit::MultiPage {
                    page_count: 4,
                    last_page_whole: Some(_),
                    ..
                })
            ));
            assert_eq!(deps.full_calls, 1);
            assert_eq!(deps.bucket_calls, 1);
            full_calls = deps.full_calls;
            bucket_calls = deps.bucket_calls;
        }

        // 3. Stage inline UBO write on a DISJOINT page (0x20000 -> PA 0x8000):
        //    must NOT invalidate `validate_last_pb_clean_for_advance`, must NOT
        //    miss multi-page fast lookup, and must NOT flush on a disjoint cold miss!
        fx.td
            .cb_updater
            .update_bulk_at(0x20000, &[0x1234], &fx.mm, &mut fx.bc);
        assert!(fx.td.cb_updater.has_staged_data());
        {
            let mut deps = TestPbDeps {
                ctx: &fx.ctx,
                phys: &fx.phys,
                mm: &fx.mm,
                bm: &mut fx.bm,
                bc: &mut fx.bc,
                tm: &mut fx.tm,
                tc: &mut fx.tc,
                tpc: &mut fx.tpc,
                spc: &mut fx.spc,
                sc: &mut fx.sc,
                sbu: &mut fx.sbu,
                guest_writes: &fx.guest_writes,
                full_calls,
                bucket_calls,
            };
            let synthetic_last = PbCleanEntry {
                host_page_ptr: 0x4000,
                ..fx.td.pb_clean_last
            };
            assert_eq!(
                fx.td
                    .validate_last_pb_clean_for_advance(synthetic_last, &mut deps),
                (0x13000, 0x4000),
                "disjoint staged UBO must not invalidate same-page fast advance"
            );

            let hit3 = fx
                .td
                .is_pb_range_clean_pa(0x10000, 0x3800, &mut deps, false, &mut hosts);
            assert!(matches!(
                hit3,
                Some(PbCleanHit::MultiPage { page_count: 4, .. })
            ));
            assert_eq!(deps.full_calls, full_calls);
            assert_eq!(deps.bucket_calls, bucket_calls + 2);
            assert!(fx.td.cb_updater.has_staged_data());

            // Cold single-page miss on disjoint 0x15000 (PA 0x6000) must keep staged UBO!
            let hit_cold = fx
                .td
                .is_pb_range_clean_pa(0x15000, 0x100, &mut deps, false, &mut hosts);
            assert!(matches!(hit_cold, Some(PbCleanHit::Single { .. })));
            assert!(
                fx.td.cb_updater.has_staged_data(),
                "disjoint cold miss must not flush unrelated staged UBO data"
            );
            full_calls = deps.full_calls;
            bucket_calls = deps.bucket_calls;
        }

        // 4. Stage inline UBO write on OVERLAPPING VA-alias page (0x30000 -> PA 0x2000,
        //    which aliases page 1 [0x11000] of the 4-page pushbuffer):
        //    must invalidate fast lookup AND flush staged UBO data on slow path!
        fx.td
            .cb_updater
            .update_bulk_at(0x30000, &[0x5678], &fx.mm, &mut fx.bc);
        assert!(fx.td.cb_updater.has_staged_data());
        {
            let mut deps = TestPbDeps {
                ctx: &fx.ctx,
                phys: &fx.phys,
                mm: &fx.mm,
                bm: &mut fx.bm,
                bc: &mut fx.bc,
                tm: &mut fx.tm,
                tc: &mut fx.tc,
                tpc: &mut fx.tpc,
                spc: &mut fx.spc,
                sc: &mut fx.sc,
                sbu: &mut fx.sbu,
                guest_writes: &fx.guest_writes,
                full_calls,
                bucket_calls,
            };
            let aliased_page1 = PbCleanEntry {
                va_page: 0x11000,
                pa_page: 0x2000,
                host_page_ptr: 0x4000,
                ..fx.td.pb_clean_last
            };
            assert_eq!(
                fx.td
                    .validate_last_pb_clean_for_advance(aliased_page1, &mut deps),
                (u64::MAX, 0),
                "PA-aliased staged UBO must invalidate same-page fast advance"
            );

            let hit4 = fx
                .td
                .is_pb_range_clean_pa(0x10000, 0x3800, &mut deps, false, &mut hosts);
            assert!(matches!(
                hit4,
                Some(PbCleanHit::MultiPage { page_count: 4, .. })
            ));
            assert_eq!(
                deps.full_calls,
                full_calls + 1,
                "overlapping staged UBO must bypass fast hit and flush via slow path"
            );
            assert!(
                !fx.td.cb_updater.has_staged_data(),
                "overlapping multi-page slow path must flush staged UBO data"
            );
            full_calls = deps.full_calls;
            bucket_calls = deps.bucket_calls;
        }

        // 5. Remapping a page inside the 4-page range invalidates cached entries.
        fx.mm.map(0x7000, 0x11000, 0x1000, PteKind::Pitch);
        {
            let mut deps = TestPbDeps {
                ctx: &fx.ctx,
                phys: &fx.phys,
                mm: &fx.mm,
                bm: &mut fx.bm,
                bc: &mut fx.bc,
                tm: &mut fx.tm,
                tc: &mut fx.tc,
                tpc: &mut fx.tpc,
                spc: &mut fx.spc,
                sc: &mut fx.sc,
                sbu: &mut fx.sbu,
                guest_writes: &fx.guest_writes,
                full_calls,
                bucket_calls,
            };
            let hit5 = fx
                .td
                .is_pb_range_clean_pa(0x10000, 0x3800, &mut deps, false, &mut hosts);
            assert!(matches!(
                hit5,
                Some(PbCleanHit::MultiPage { page_count: 4, .. })
            ));
            assert_eq!(
                deps.full_calls,
                full_calls + 1,
                "remap_gen change must invalidate multi-page fast lookup"
            );
        }
    }

    #[test]
    fn plain_group_table_separates_hot_vs_fs_from_rare_shader_stages_for_ampere_bind() {
        let mut fx = make_fx();
        let shader_idx = crate::engine::threed::state_updater::SHADER_STATE_INDEX;
        let shader_bit = 1u64 << shader_idx;
        for hw_stage in 0usize..6 {
            let ctrl_m = 0x800 | (hw_stage << 4);
            let g = (fx.td.plain_group_table[ctrl_m] >> 8) as u8;
            assert_ne!(g, 0, "shader_state[{hw_stage}].control must map to a group");
            let bit = 1u64 << (g - 1);
            if matches!(hw_stage, 1 | 5) {
                assert_eq!(
                    bit, shader_bit,
                    "hot VS/FS stage {hw_stage} must map to SHADER_STATE_INDEX"
                );
            } else {
                assert_ne!(
                    bit, shader_bit,
                    "rare stage {hw_stage} must map to RARE_SHADER_GROUP (not SHADER_STATE_INDEX)"
                );
                let (_, dirty_ptr) = fx.td.state_updater.window_pointers();
                // SAFETY: exclusive `&mut fx` test access.
                unsafe {
                    *dirty_ptr = bit;
                }
                assert!(
                    fx.td.state_updater.is_group_dirty(shader_idx),
                    "rare stage {hw_stage} group bit must dirty SHADER_STATE_INDEX"
                );
            }
        }
    }

    #[test]
    fn pb_unmod_bufs_survives_unrelated_buf_removal_gen_bump_and_invalidates_on_dispose() {
        use crate::memory::{BufferStage, PteKind};

        let mut fx = make_fx();
        const PB_PA: u64 = 0x1000;
        const PB_VA: u64 = 0x10_0000;
        fx.mm.map(PB_PA, PB_VA, 0x1000, PteKind::Pitch);
        fx.bc.create_buffer(PB_PA, 0x2000, BufferStage::IndexBuffer);
        let pb_buf = fx.bc.find_buffer_arc(PB_PA, 0x1000).expect("pb buffer");
        let gen0 = fx.bc.removal_generation();
        let slot = fx
            .td
            .try_register_pb_unmod_buf(gen0, Arc::clone(&pb_buf))
            .expect("free pb_unmod_bufs slot");
        let entry = PbCleanEntry {
            va_page: PB_VA,
            pa_page: PB_PA,
            remap_gen: fx.mm.remap_generation(),
            buf_gen: gen0,
            tex_gen: fx.tc.generation_for_64m_bucket(PB_PA),
            host_page_ptr: 0x4000,
            buf_slot: slot,
        };
        fx.td.insert_pb_clean_page(entry);
        assert!(fx.td.is_pb_page_buffer_unmodified(PB_VA, &fx.mm, &fx.bc));

        // Merge two unrelated buffers far away to bump global `removal_generation`.
        fx.bc.create_buffer(0x8000, 0x1000, BufferStage::Compute);
        fx.bc.create_buffer(0x8800, 0x1000, BufferStage::Compute);
        let gen1 = fx.bc.removal_generation();
        assert_ne!(
            gen1, gen0,
            "unrelated buffer merge must advance removal_generation"
        );

        // Live unmodified pushbuffer buffer MUST survive unrelated `removal_generation` bump!
        assert!(
            fx.td.is_pb_page_buffer_unmodified(PB_VA, &fx.mm, &fx.bc),
            "pb_unmod_bufs must survive unrelated buf_removal_gen bumps"
        );
        assert!(fx.td.entry_buf_matches_pb_clean(entry, &fx.bc));

        // Merging an overlapping range over `PB_PA` disposes `pb_buf` and invalidates the entry.
        fx.bc
            .create_buffer(PB_PA + 0x1800, 0x2000, BufferStage::IndexBuffer);
        assert!(pb_buf.is_disposed());
        assert!(
            !fx.td.is_pb_page_buffer_unmodified(PB_VA, &fx.mm, &fx.bc),
            "disposed pushbuffer buffer must immediately fail validation"
        );
    }

    #[test]
    fn zero_draw_reset_counter_and_report_counter_short_circuits_until_draw() {
        use crate::memory::PteKind;

        let mut fx = make_fx();
        const VA: u64 = 0x20_0000;
        fx.mm.map(0x2000, VA, 0x1000, PteKind::Pitch);
        // Pre-fill guest RAM with sentinel non-zero bytes so we verify `{0, ticks}` write.
        fx.mm.write(VA, &[0xAAu8; 16]);

        let all_three = semaphore_updater::ZERO_DRAW_SAMPLES_PASSED
            | semaphore_updater::ZERO_DRAW_PRIMITIVES_GENERATED
            | semaphore_updater::ZERO_DRAW_TRANSFORM_FEEDBACK;
        // Before any draw has ever run on this engine, all three counter kinds
        // report zero-draw immediately even without a prior `RESET_COUNTER`.
        assert_eq!(fx.td.zero_draw_counter_mask(), all_three);

        // `RESET_COUNTER(SamplesPassed = 1)` sets deferred pending state with 0 draws.
        fx.write(RESET_COUNTER, 1);
        assert_eq!(fx.td.counter_draws_since_reset[0], 0);
        assert!(fx.td.counter_reset_pending[0]);
        assert_eq!(fx.td.zero_draw_counter_mask(), all_three);

        // Calling `perform_deferred_draws` with NO deferred draws must NOT clear zero-draw state.
        {
            let mut deps = StateUpdaterDeps {
                context: &fx.ctx,
                memory_manager: &fx.mm,
                physical_memory: &fx.phys,
                buffer_manager: &mut fx.bm,
                buffer_cache: &mut fx.bc,
                texture_manager: &mut fx.tm,
                texture_cache: &mut fx.tc,
                texture_pool_cache: &mut fx.tpc,
                sampler_pool_cache: &mut fx.spc,
                shader_cache: &mut fx.sc,
                support_buffer_updater: &mut fx.sbu,
                guest_writes: &fx.guest_writes,
            };
            fx.td.perform_deferred_draws(&mut deps);
        }
        assert!(fx.td.counter_reset_pending[0]);
        assert_eq!(fx.td.counter_draws_since_reset[0], 0);

        // `REPORT_COUNTER(SamplesPassed = 0x15, op = 2)` with 0 draws short-circuits:
        // zero live events registered in `CounterCache` and `{0, ticks}` written directly.
        fx.write(offset_of!(ThreedClassState, semaphore_address), 0);
        fx.write(
            offset_of!(ThreedClassState, semaphore_address) + 4,
            VA as i32,
        );
        fx.write(offset_of!(ThreedClassState, semaphore_payload), 0);
        fx.write(SEMAPHORE_CONTROL, 2 | (0x15 << 23));
        assert!(!fx.mm.counter_cache().has_live_events());
        let written = fx.mm.get_span(VA, 16, false);
        assert_eq!(
            u64::from_le_bytes(written[0..8].try_into().expect("8 bytes")),
            0
        );
        assert_ne!(
            u64::from_le_bytes(written[8..16].try_into().expect("8 bytes")),
            0xAAAA_AAAA_AAAA_AAAA
        );

        // Executing a draw with `tf_enable == 0` flushes SamplesPassed +
        // PrimitivesGenerated, increments their `draws_since_last_report`, and
        // leaves TransformFeedback gated at 0 draws (still zero-draw).
        fx.td.note_draw_for_counters();
        assert!(!fx.td.counter_reset_pending[0]);
        assert_eq!(fx.td.counter_draws_since_reset[0], 1);
        assert_eq!(fx.td.counter_draws_since_reset[2], 0);
        assert_eq!(fx.td.draws_since_last_report(0), 1);
        assert_eq!(fx.td.draws_since_last_report(1), 1);
        assert_eq!(fx.td.draws_since_last_report(2), 0);
        assert_eq!(
            fx.td.zero_draw_counter_mask(),
            semaphore_updater::ZERO_DRAW_TRANSFORM_FEEDBACK
        );

        // Reporting counter kind 0 resets only its `draws_since_last_report` to 0.
        fx.td.note_counter_reported_kind(0);
        assert_eq!(fx.td.draws_since_last_report(0), 0);
        assert_eq!(fx.td.draws_since_last_report(1), 1);

        // Enabling `tf_enable` and drawing clears TransformFeedback zero-draw
        // and advances all three `draws_since_last_report` counters.
        fx.write(offset_of!(ThreedClassState, tf_enable), 1);
        fx.td.note_draw_for_counters();
        assert_eq!(fx.td.counter_draws_since_reset[2], 1);
        assert_eq!(fx.td.draws_since_last_report(0), 1);
        assert_eq!(fx.td.draws_since_last_report(1), 2);
        assert_eq!(fx.td.draws_since_last_report(2), 1);
        assert_eq!(fx.td.zero_draw_counter_mask(), 0);

        // Outlier clamp keeps > 20 ms samples at 1x while scaling normal samples by 64x.
        assert_eq!(scale_sub0_sampled_ns(1_000), 64_000);
        assert_eq!(scale_sub0_sampled_ns(20_000_000), 20_000_000 * 64);
        assert_eq!(scale_sub0_sampled_ns(25_000_000), 25_000_000);
    }

    #[test]
    fn indirect_page_cache_tracks_strict_unmod_modified_and_invalidates_correctly() {
        use crate::memory::{BufferStage, PteKind};

        let mut fx = make_fx();
        const IND_PA: u64 = 0x2000;
        const IND_PA_ALT: u64 = 0x4000;
        const IND_VA: u64 = 0x30_0000;
        const OFF: u64 = 0x80;
        fx.mm.map(IND_PA, IND_VA, 0x1000, PteKind::Pitch);

        // Cold page returns Miss.
        assert_eq!(
            fx.td.probe_indirect_page(IND_VA + OFF, 20, &fx.mm, &fx.bc),
            IndirectPageProbe::Miss
        );

        // Recording clean on a page with no overlapping buffers stores PB_STRICT_CLEAN_SLOT.
        fx.td
            .note_indirect_page_clean(IND_VA + OFF, IND_PA + OFF, &fx.mm, &fx.bc);
        assert_eq!(
            fx.td.probe_indirect_page(IND_VA + OFF, 20, &fx.mm, &fx.bc),
            IndirectPageProbe::Clean
        );

        // Creating an overlapping buffer bumps 4M bucket struct_gen -> invalidates strict entry.
        fx.bc.create_buffer(IND_PA, 0x2000, BufferStage::Indirect);
        assert_eq!(
            fx.td.probe_indirect_page(IND_VA + OFF, 20, &fx.mm, &fx.bc),
            IndirectPageProbe::Unknown { pa: IND_PA + OFF }
        );

        // Re-recording clean caches the live unmodified buffer in pb_unmod_bufs.
        fx.td
            .note_indirect_page_clean(IND_VA + OFF, IND_PA + OFF, &fx.mm, &fx.bc);
        assert_eq!(
            fx.td.probe_indirect_page(IND_VA + OFF, 20, &fx.mm, &fx.bc),
            IndirectPageProbe::Clean
        );

        // GPU-modifying the buffer invalidates the clean hit immediately.
        let buf = fx.bc.find_buffer_arc(IND_PA, 0x1000).expect("ind buffer");
        buf.signal_modified(IND_PA + OFF, 20, BufferStage::Compute);
        assert_eq!(
            fx.td.probe_indirect_page(IND_VA + OFF, 20, &fx.mm, &fx.bc),
            IndirectPageProbe::Unknown { pa: IND_PA + OFF }
        );

        // Recording modified caches PB_INDIRECT_MODIFIED -> KnownModified { pa }.
        fx.td
            .note_indirect_page_modified(IND_VA + OFF, IND_PA + OFF, &fx.mm);
        assert_eq!(
            fx.td.probe_indirect_page(IND_VA + OFF, 20, &fx.mm, &fx.bc),
            IndirectPageProbe::KnownModified { pa: IND_PA + OFF }
        );

        // Remapping VA bumps remap_gen -> returns Miss.
        fx.mm.map(IND_PA_ALT, IND_VA, 0x1000, PteKind::Pitch);
        assert_eq!(
            fx.td.probe_indirect_page(IND_VA + OFF, 20, &fx.mm, &fx.bc),
            IndirectPageProbe::Miss
        );

        // Live unmodified buffer disposal (via overlapping merge) invalidates Clean immediately.
        fx.bc
            .create_buffer(IND_PA_ALT, 0x2000, BufferStage::Indirect);
        let alt_buf = fx
            .bc
            .find_buffer_arc(IND_PA_ALT, 0x1000)
            .expect("alt buffer");
        fx.td
            .note_indirect_page_clean(IND_VA + OFF, IND_PA_ALT + OFF, &fx.mm, &fx.bc);
        assert_eq!(
            fx.td.probe_indirect_page(IND_VA + OFF, 20, &fx.mm, &fx.bc),
            IndirectPageProbe::Clean
        );
        fx.bc
            .create_buffer(IND_PA_ALT + 0x1800, 0x2000, BufferStage::Indirect);
        assert!(alt_buf.is_disposed());
        assert_eq!(
            fx.td.probe_indirect_page(IND_VA + OFF, 20, &fx.mm, &fx.bc),
            IndirectPageProbe::Unknown {
                pa: IND_PA_ALT + OFF
            }
        );
    }

    #[test]
    fn threed_readback_sync_pacer_emits_and_rate_limits_without_overhead_when_clear() {
        struct ResetGuestStallGuard;
        impl Drop for ResetGuestStallGuard {
            fn drop(&mut self) {
                crate::memory::buffer::set_guest_readback_stall_frame_for_test(u64::MAX);
            }
        }

        let _guard = ResetGuestStallGuard;
        assert_eq!(
            ThreedReadbackSyncPacer::NORMAL_MIN_INTERVAL,
            std::time::Duration::from_micros(400)
        );
        assert_eq!(ThreedReadbackSyncPacer::NORMAL_MAX_SUPPRESSED, 16);
        assert_eq!(
            ThreedReadbackSyncPacer::URGENT_MIN_INTERVAL,
            std::time::Duration::from_micros(150)
        );
        assert_eq!(ThreedReadbackSyncPacer::URGENT_MAX_SUPPRESSED, 4);

        let mut fx = make_fx();
        // Advance past early frame numbers used by concurrent tests so a
        // sibling test's `LAST_GUEST_READBACK_STALL_FRAME` cannot mark this
        // frame urgent before the urgent phase below.
        for _ in 0..2000 {
            let _ = fx.ctx.advance_frame();
        }

        // Fast path: when pending_readback_sync is false, pacer does nothing.
        assert!(!fx.ctx.has_pending_readback_sync());
        fx.td.maybe_sync_readback_after_draw();
        assert!(fx.td.readback_sync.last_instant.is_none());

        // First armed draw emits host sync immediately and clears pending_readback_sync.
        fx.ctx.set_pending_readback_sync();
        fx.td.maybe_sync_readback_after_draw();
        assert!(!fx.ctx.has_pending_readback_sync());
        assert!(fx.td.readback_sync.last_instant.is_some());
        assert_eq!(fx.td.readback_sync.suppressed, 0);

        // Normal tier: repeated armed draws within the same frame and < 400 us
        // rate-limit up to NORMAL_MAX_SUPPRESSED (16), then force a host sync.
        let mut normal_early_timer = false;
        for expected in 1..=ThreedReadbackSyncPacer::NORMAL_MAX_SUPPRESSED {
            fx.ctx.set_pending_readback_sync();
            fx.td.maybe_sync_readback_after_draw();
            if fx.td.readback_sync.suppressed == 0 {
                // Wall-clock elapsed >= 400 us on a heavily loaded CI runner.
                assert!(!fx.ctx.has_pending_readback_sync());
                normal_early_timer = true;
                break;
            }
            assert_eq!(fx.td.readback_sync.suppressed, expected);
            assert!(fx.ctx.has_pending_readback_sync());
        }
        if !normal_early_timer {
            fx.td.maybe_sync_readback_after_draw();
            assert!(!fx.ctx.has_pending_readback_sync());
            assert_eq!(fx.td.readback_sync.suppressed, 0);
        }

        // Urgent tier (recent guest readback stall within 4 frames): frame change
        // emits immediately, then subsequent draws within < 150 us rate-limit up
        // to URGENT_MAX_SUPPRESSED (4) instead of firing unbounded on every draw.
        let urgent_frame = fx.ctx.advance_frame();
        crate::memory::buffer::set_guest_readback_stall_frame_for_test(urgent_frame);
        fx.ctx.set_pending_readback_sync();
        fx.td.maybe_sync_readback_after_draw();
        assert!(!fx.ctx.has_pending_readback_sync());
        assert_eq!(fx.td.readback_sync.suppressed, 0);

        fx.td.readback_sync.last_instant = Some(std::time::Instant::now());
        let mut urgent_early_timer = false;
        for expected in 1..=ThreedReadbackSyncPacer::URGENT_MAX_SUPPRESSED {
            fx.ctx.set_pending_readback_sync();
            fx.td.maybe_sync_readback_after_draw();
            if fx.td.readback_sync.suppressed == 0 {
                // Wall-clock elapsed >= 150 us on a heavily loaded CI runner.
                assert!(!fx.ctx.has_pending_readback_sync());
                urgent_early_timer = true;
                break;
            }
            assert_eq!(fx.td.readback_sync.suppressed, expected);
            assert!(fx.ctx.has_pending_readback_sync());
        }
        if !urgent_early_timer {
            fx.td.maybe_sync_readback_after_draw();
            assert!(!fx.ctx.has_pending_readback_sync());
            assert_eq!(fx.td.readback_sync.suppressed, 0);
        }

        // Advancing to a new frame immediately syncs even with suppressed == 0.
        let _ = fx.ctx.advance_frame();
        fx.td.readback_sync.last_instant = Some(std::time::Instant::now());
        fx.ctx.set_pending_readback_sync();
        fx.td.maybe_sync_readback_after_draw();
        assert!(!fx.ctx.has_pending_readback_sync());
        assert_eq!(fx.td.readback_sync.suppressed, 0);
    }

    #[test]
    fn pb_partial_unmod_slot_caches_partial_and_multi_buffer_pages_and_invalidates_on_bucket_mod() {
        use crate::memory::BufferStage;

        struct TestPbPartialDeps<'a> {
            ctx: &'a Arc<GpuContext<MockRenderer>>,
            phys: &'a Arc<PhysicalMemory>,
            mm: &'a Arc<MemoryManager>,
            bm: &'a mut BufferManager,
            bc: &'a mut BufferCache,
            tm: &'a mut TextureManager<MockRenderer>,
            tc: &'a mut TextureCache<MockRenderer>,
            tpc: &'a mut TexturePoolCache<MockRenderer>,
            spc: &'a mut SamplerPoolCache<MockRenderer>,
            sc: &'a mut ShaderCache<MockRenderer>,
            sbu: &'a mut SupportBufferUpdater,
            guest_writes: &'a GuestWriteJournal,
            full_calls: usize,
        }

        impl PacketFastDeps for TestPbPartialDeps<'_> {
            fn get(
                &mut self,
            ) -> (
                &MemoryManager,
                &mut BufferManager,
                &mut BufferCache,
                &mut SupportBufferUpdater,
            ) {
                (&**self.mm, self.bm, self.bc, self.sbu)
            }
        }

        impl PacketDeps<MockRenderer> for TestPbPartialDeps<'_> {
            fn full(&mut self) -> Option<StateUpdaterDeps<'_, MockRenderer>> {
                self.full_calls += 1;
                Some(StateUpdaterDeps {
                    context: self.ctx,
                    memory_manager: self.mm,
                    physical_memory: self.phys,
                    buffer_manager: self.bm,
                    buffer_cache: self.bc,
                    texture_manager: self.tm,
                    texture_cache: self.tc,
                    texture_pool_cache: self.tpc,
                    sampler_pool_cache: self.spc,
                    shader_cache: self.sc,
                    support_buffer_updater: self.sbu,
                    guest_writes: self.guest_writes,
                })
            }

            fn fast_pb_bucket_gens(
                &mut self,
                pa_page: u64,
            ) -> Option<(&MemoryManager, &mut BufferCache, u64)> {
                let tex_gen = self.tc.generation_for_64m_bucket(pa_page);
                Some((&**self.mm, self.bc, tex_gen))
            }
        }

        // 8 MiB backing covers two distinct 4 MiB buckets:
        // bucket 0 `[0x0000_0000, 0x0040_0000)` and bucket 1 `[0x0040_0000, 0x0080_0000)`.
        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        let mut fx = Fx::with(ctx, Arc::new(MockRenderer), 0x0080_0000);

        const PB_PA: u64 = 0x1000;
        const PB_VA: u64 = 0x40_0000;
        const OTHER_BUCKET_PA: u64 = 0x0040_1000;
        const IND_PA: u64 = 0x0041_0000;
        const IND_VA: u64 = 0x50_0000;
        fx.mm.map(PB_PA, PB_VA, 0x1000, PteKind::Pitch);
        fx.mm.map(IND_PA, IND_VA, 0x1000, PteKind::Pitch);

        // Create a partial-page unmodified buffer `[PB_PA + 0x800, PB_PA + 0x1000)`
        // inside `PB_PA`'s 4 KiB page so no single buffer covers the entire 4 KiB page.
        fx.bc
            .create_buffer_with_alignment(PB_PA + 0x800, 0x400, BufferStage::VertexBuffer, 0x100);
        let part_buf = fx
            .bc
            .find_buffer_arc(PB_PA, 0x1000)
            .expect("partial buffer");
        assert!(
            !part_buf.fully_contains(PB_PA, 0x1000),
            "test setup must use a genuine partial-page buffer"
        );
        let mod_gen_b0_init = fx.bc.gpu_mod_gen_for_4m_bucket(PB_PA);

        let mut hosts = [0usize; MAX_PB_CLEAN_MULTI_PAGES];
        let full_calls_after_cold;
        {
            let mut deps = TestPbPartialDeps {
                ctx: &fx.ctx,
                phys: &fx.phys,
                mm: &fx.mm,
                bm: &mut fx.bm,
                bc: &mut fx.bc,
                tm: &mut fx.tm,
                tc: &mut fx.tc,
                tpc: &mut fx.tpc,
                spc: &mut fx.spc,
                sc: &mut fx.sc,
                sbu: &mut fx.sbu,
                guest_writes: &fx.guest_writes,
                full_calls: 0,
            };
            let hit1 = fx
                .td
                .is_pb_range_clean_pa(PB_VA, 0x100, &mut deps, false, &mut hosts);
            let Some(PbCleanHit::Single {
                whole_page: Some(entry),
                ..
            }) = hit1
            else {
                panic!("partial-page unmodified buffers must cache whole_page in pb_clean_pages");
            };
            assert_eq!(entry.buf_slot, PB_PARTIAL_UNMOD_SLOT);
            assert_eq!(entry.buf_gen, mod_gen_b0_init);
            assert_eq!(deps.full_calls, 1);

            // Second lookup hits `PB_PARTIAL_UNMOD_SLOT` fast path with ZERO `full()` calls.
            let hit2 = fx
                .td
                .is_pb_range_clean_pa(PB_VA, 0x100, &mut deps, false, &mut hosts);
            assert!(matches!(
                hit2,
                Some(PbCleanHit::Single {
                    whole_page: Some(e),
                    ..
                }) if e.buf_slot == PB_PARTIAL_UNMOD_SLOT
            ));
            assert_eq!(deps.full_calls, 1);
            full_calls_after_cold = deps.full_calls;
        }
        assert!(fx.td.is_pb_page_buffer_unmodified(PB_VA, &fx.mm, &fx.bc));

        // GPU-modifying an unrelated buffer in 4 MiB bucket 1 must NOT invalidate
        // bucket 0's cached `PB_PARTIAL_UNMOD_SLOT` entry.
        fx.bc
            .create_buffer(OTHER_BUCKET_PA, 0x1000, BufferStage::Compute);
        let other_buf = fx
            .bc
            .find_buffer_arc(OTHER_BUCKET_PA, 0x1000)
            .expect("other bucket buffer");
        other_buf.signal_modified(OTHER_BUCKET_PA, 0x40, BufferStage::Compute);
        assert_eq!(fx.bc.gpu_mod_gen_for_4m_bucket(PB_PA), mod_gen_b0_init);
        assert!(fx.td.is_pb_page_buffer_unmodified(PB_VA, &fx.mm, &fx.bc));
        {
            let mut deps = TestPbPartialDeps {
                ctx: &fx.ctx,
                phys: &fx.phys,
                mm: &fx.mm,
                bm: &mut fx.bm,
                bc: &mut fx.bc,
                tm: &mut fx.tm,
                tc: &mut fx.tc,
                tpc: &mut fx.tpc,
                spc: &mut fx.spc,
                sc: &mut fx.sc,
                sbu: &mut fx.sbu,
                guest_writes: &fx.guest_writes,
                full_calls: full_calls_after_cold,
            };
            let hit3 = fx
                .td
                .is_pb_range_clean_pa(PB_VA, 0x100, &mut deps, false, &mut hosts);
            assert!(matches!(
                hit3,
                Some(PbCleanHit::Single {
                    whole_page: Some(_),
                    ..
                })
            ));
            assert_eq!(
                deps.full_calls, full_calls_after_cold,
                "unrelated 4 MiB bucket GPU write must not invalidate PB_PARTIAL_UNMOD_SLOT"
            );
        }

        // GPU-modifying the partial buffer in bucket 0 bumps `gpu_mod_gen_for_4m_bucket(PB_PA)`
        // and invalidates the cached page immediately.
        part_buf.signal_modified(PB_PA + 0x800, 0x40, BufferStage::Compute);
        assert_ne!(fx.bc.gpu_mod_gen_for_4m_bucket(PB_PA), mod_gen_b0_init);
        assert!(
            !fx.td.is_pb_page_buffer_unmodified(PB_VA, &fx.mm, &fx.bc),
            "same-bucket GPU modification must invalidate PB_PARTIAL_UNMOD_SLOT"
        );
        {
            let mut deps = TestPbPartialDeps {
                ctx: &fx.ctx,
                phys: &fx.phys,
                mm: &fx.mm,
                bm: &mut fx.bm,
                bc: &mut fx.bc,
                tm: &mut fx.tm,
                tc: &mut fx.tc,
                tpc: &mut fx.tpc,
                spc: &mut fx.spc,
                sc: &mut fx.sc,
                sbu: &mut fx.sbu,
                guest_writes: &fx.guest_writes,
                full_calls: 0,
            };
            // Overlapping the modified range must reject as dirty (`None`).
            assert!(
                fx.td
                    .is_pb_range_clean_pa(PB_VA + 0x800, 0x40, &mut deps, false, &mut hosts)
                    .is_none()
            );
            // Disjoint sub-page range succeeds without caching `whole_page`.
            assert!(matches!(
                fx.td
                    .is_pb_range_clean_pa(PB_VA + 0x100, 0x40, &mut deps, false, &mut hosts),
                Some(PbCleanHit::Single {
                    whole_page: None,
                    ..
                })
            ));
        }

        // Indirect page cache also caches partial-page unmodified buffers with
        // `PB_PARTIAL_UNMOD_SLOT` and invalidates when bucket 1's `gpu_mod_gen` bumps.
        fx.bc
            .create_buffer_with_alignment(IND_PA + 0x800, 0x400, BufferStage::Indirect, 0x100);
        fx.td
            .note_indirect_page_clean(IND_VA + 0x20, IND_PA + 0x20, &fx.mm, &fx.bc);
        assert_eq!(
            fx.td.indirect_page_cache[((IND_VA >> 12) & 63) as usize].buf_slot,
            PB_PARTIAL_UNMOD_SLOT
        );
        assert_eq!(
            fx.td.probe_indirect_page(IND_VA + 0x20, 20, &fx.mm, &fx.bc),
            IndirectPageProbe::Clean
        );
        other_buf.signal_modified(OTHER_BUCKET_PA + 0x40, 0x40, BufferStage::Compute);
        assert_eq!(
            fx.td.probe_indirect_page(IND_VA + 0x20, 20, &fx.mm, &fx.bc),
            IndirectPageProbe::Unknown { pa: IND_PA + 0x20 }
        );
    }

    /// Shaders may write the parameters of draws through the address of their buffer.
    #[test]
    fn indirect_pages_are_not_clean_after_raw_writes() {
        use std::sync::atomic::Ordering;

        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};
        use crate::memory::{BufferStage, PteKind};

        const VA: u64 = 0x30_0000;
        /// Offsets of a page with a buffer all over it, and of one with a smaller buffer.
        const WHOLE: u64 = 0x1000;
        const PARTIAL: u64 = 0x4000;
        const SIZE: u64 = 20;

        let mut fx = make_fx();
        let context = Arc::new(MockContextOps::new());
        context.is_gpu_thread.store(true, Ordering::Relaxed);
        fx.bc = BufferCache::new(
            Arc::new(MockRendererOps::new()),
            Arc::clone(&fx.phys),
            context.clone(),
        );
        fx.mm.map(0, VA, 0x8000, PteKind::Pitch);
        fx.bc.create_buffer(WHOLE, 0x2000, BufferStage::Indirect);
        fx.bc
            .create_buffer_with_alignment(PARTIAL + 0x800, 0x400, BufferStage::Indirect, 0x100);
        let buffers = [(WHOLE, 0x1000), (PARTIAL + 0x800, 0x400)]
            .map(|(pa, size)| fx.bc.find_buffer_arc(pa, size).expect("buffer exists"));

        let offsets = [WHOLE + 0x880, PARTIAL + 0x880];
        let probe = |fx: &mut Fx<MockRenderer>, offset: u64| {
            fx.td.probe_indirect_page(VA + offset, SIZE, &fx.mm, &fx.bc)
        };
        let note_clean = |fx: &mut Fx<MockRenderer>| {
            for offset in offsets {
                fx.td
                    .note_indirect_page_clean(VA + offset, offset, &fx.mm, &fx.bc);
            }
        };
        note_clean(&mut fx);
        let slot_of = |fx: &Fx<MockRenderer>, offset: u64| {
            fx.td.indirect_page_cache[(((VA + offset) >> 12) & 63) as usize].buf_slot
        };
        let slot = slot_of(&fx, WHOLE);
        assert!(usize::from(slot) < PB_UNMOD_BUF_SLOTS);
        assert_eq!(slot_of(&fx, PARTIAL), PB_PARTIAL_UNMOD_SLOT);
        // What pages without an entry of their own are checked with.
        fx.td.insert_pb_clean_page(PbCleanEntry {
            va_page: VA + WHOLE,
            pa_page: WHOLE,
            remap_gen: fx.mm.remap_generation(),
            buf_gen: fx.bc.removal_generation(),
            tex_gen: fx.tc.generation_for_64m_bucket(WHOLE),
            host_page_ptr: 0x4000,
            buf_slot: slot,
        });

        // That is not possible for buffers shaders do not know the address of.
        for is_exposed in [false, true] {
            if is_exposed {
                for buffer in &buffers {
                    fx.bc.expose_buffer_to_bda(buffer);
                }
            } else {
                context.bda_write_epoch.fetch_add(1, Ordering::Release);
            }
            for offset in offsets {
                assert_eq!(probe(&mut fx, offset), IndirectPageProbe::Clean);
            }
            let is_clean = fx
                .td
                .is_pb_page_buffer_unmodified(VA + WHOLE, &fx.mm, &fx.bc);
            assert!(is_clean);
        }

        context.bda_write_epoch.fetch_add(1, Ordering::Release);
        // Twice, as the first one may change the entry.
        for offset in offsets.repeat(2) {
            assert_eq!(
                probe(&mut fx, offset),
                IndirectPageProbe::Unknown { pa: offset }
            );
        }
        assert!(
            !fx.td
                .is_pb_page_buffer_unmodified(VA + WHOLE, &fx.mm, &fx.bc)
        );
        // There is no buffer at the start of this page.
        assert_eq!(probe(&mut fx, PARTIAL), IndirectPageProbe::Clean);

        for buffer in &buffers {
            let range = (buffer.address(), buffer.end_address());
            assert!(buffer.flush_bda_writes(range.0, buffer.size(), range));
        }
        note_clean(&mut fx);
        for offset in offsets {
            assert_eq!(probe(&mut fx, offset), IndirectPageProbe::Clean);
        }
    }

    #[test]
    fn deferred_ubo_data_skips_overwritten_inc_copies_and_matches_sequential_writes() {
        for track_shadow in [false, true] {
            let mut regs = vec![-1i32; REGISTER_COUNT];
            let mut shadow = vec![-1i32; REGISTER_COUNT];
            let mut expected = [-1i32; 16];
            let mut deferred = DeferredUboData::new();

            let inc1 = [1, 2, 3, 4];
            let inc2 = [10, 20, 30, 40, 50, 60];
            let inc3 = [100, 200];
            let inc4 = [400, 500, 600, 700];
            let one_inc = [800, 801, 802];
            let inc5 = [1000, 1001, 1002, 1003];

            // SAFETY: all slices live through `flush_to_regs`; `regs`/`shadow`
            // have `REGISTER_COUNT >= UNIFORM_BUFFER_UPDATE_DATA_END_METHOD` elements.
            unsafe {
                // `inc2` completely subsumes `inc1` -> zero materialization into `vals`!
                deferred.write_inc(0, &inc1);
                deferred.write_inc(0, &inc2);
                assert_eq!(
                    deferred.mask, 0,
                    "overwriting wider IncMethod must skip copying prior tail into deferred.vals"
                );
                assert_eq!(deferred.last_inc_len, 6);

                // Narrower `inc3` materializes `inc2` (`0..6`), then keeps `inc3` (`0..2`) lazy.
                deferred.write_inc(0, &inc3);
                // Disjoint/partial-overlap `inc4` (`4..8`) materializes `inc3` (`0..2`).
                deferred.write_inc(4, &inc4);
                // Single-slot write at `5` materializes `inc4` (`4..8`), then updates slot 5.
                deferred.write_slot(5, 999);
                // `OneInc` at `8` writes `800` to slot 8 and final `802` to slot 9.
                deferred.write_one_inc(8, &one_inc);
                // Trailing `IncMethod` overlapping slot 9 stays unmaterialized until `flush_to_regs`.
                deferred.write_inc(9, &inc5);
                assert_eq!(deferred.last_inc_slot, 9);
                assert_eq!(deferred.last_inc_len, 4);

                deferred.flush_to_regs(regs.as_mut_ptr(), shadow.as_mut_ptr(), track_shadow);
            }

            expected[0..4].copy_from_slice(&inc1);
            expected[0..6].copy_from_slice(&inc2);
            expected[0..2].copy_from_slice(&inc3);
            expected[4..8].copy_from_slice(&inc4);
            expected[5] = 999;
            expected[8] = 800;
            expected[9] = 802;
            expected[9..13].copy_from_slice(&inc5);

            let actual_regs =
                &regs[UNIFORM_BUFFER_UPDATE_DATA_METHOD..UNIFORM_BUFFER_UPDATE_DATA_END_METHOD];
            let actual_shadow =
                &shadow[UNIFORM_BUFFER_UPDATE_DATA_METHOD..UNIFORM_BUFFER_UPDATE_DATA_END_METHOD];
            assert_eq!(actual_regs, &expected);
            if track_shadow {
                assert_eq!(actual_shadow, &expected);
            } else {
                assert_eq!(
                    actual_shadow, &[-1i32; 16],
                    "MethodPassthrough must skip shadow RAM stores completely"
                );
            }
        }
    }
}
