// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Production `ProcessorContext`: the engine-ownership half of the GPFIFO
//! processor.
//!
//! Corresponds to the ownership/dispatch half of C#
//! `Ryujinx.Graphics.Gpu.Engine.GPFifo.GPFifoProcessor` (its constructor and
//! `Send`/`Write` engine routing, `GPFifoProcessor.cs:56-79, 217-276`). The
//! Rust port split the C# class in two: the DMA state machine and pushbuffer
//! decode live in [`GPFifoProcessor`](crate::engine::gpfifo::gpfifo_processor::GPFifoProcessor)
//! (owned by `GpuChannel`), while everything that class *owns* in C# -- the
//! five engine subchannel classes and the channel resources they operate on --
//! lives here, reached through the `ProcessorContext` trait.
//!
//! Ownership map (C# member -> Rust field):
//!
//! * `_3dClass`      -> `ThreeDClass` (subchannel 0, also macro target)
//! * `_computeClass` -> `ComputeClass` (subchannel 1)
//! * `_i2mClass`     -> `InlineToMemoryClass` (subchannel 2)
//! * `_2dClass`      -> `TwodClass` (subchannel 3, also macro target)
//! * `_dmaClass`     -> `DmaClass` (subchannel 4)
//! * `_fifoClass`    -> stays inside the channel's `GPFifoProcessor` (the
//!   trait hands it back to `ProcessorContext::execute_macro` and
//!   `ProcessorContext::write_subchannel` by reference)
//! * `_channel.BufferManager` / `_channel.TextureManager` and the caches C#
//!   reaches through `PhysicalMemory` -> owned here (`BufferManager`,
//!   `TextureManager`, `BufferCache`, `TextureCache`,
//!   `ShaderCache` -- C# reaches it through `PhysicalMemory.ShaderCache` --
//!   and `SupportBufferUpdater` -- C# `_context.SupportBufferUpdater`),
//!   because the ported `GpuChannel` predates them.
//! * The `TexturePoolCache`/`SamplerPoolCache` threaded into
//!   `StateUpdaterDeps` are owned here too (C# `TextureManager` owns them;
//!   the Rust `TextureManager` takes its dependencies as arguments, so the
//!   channel context holds them alongside the other channel resources). The
//!   binding commit resolves the guest-programmed pool-state registers into
//!   pools through these caches at bind time, exactly like C#
//!   `TextureBindingsManager.GetPools`.
//!
//! Lock order: `threed` is always the outermost lock, followed by the other
//! engines (`compute` -> `i2m` -> `twod` -> `dma`, where more than one is
//! needed); the deps mutexes are then taken in one fixed order (see
//! `ChannelProcessorContext::lock_deps`): `buffer_manager` -> `buffer_cache`
//! -> `texture_manager` -> `texture_cache` -> `texture_pool_cache` ->
//! `sampler_pool_cache` -> `shader_cache` -> `support_buffer_updater`. No code
//! may lock an engine while holding any deps guard. `LockedChannelContext`
//! holds everything but the four mutexes shared between channels
//! (`buffer_cache`, `texture_cache`, `shader_cache`, `support_buffer_updater`)
//! for as long as it exists, and takes those last, in this order.
//!
//! The type also implements the device-side
//! [`FifoProcessor`](crate::engine::gpfifo::gpfifo_device::FifoProcessor)
//! trait, so an `Arc<ChannelProcessorContext<R>>` is what a GPU executor hands
//! to [`GPFifoDevice::push_entries`](crate::engine::gpfifo::gpfifo_device::GPFifoDevice::push_entries)
//! (C# passes the `GPFifoProcessor` itself, which is one and the same object
//! there).
//!
//! Threading: all trait methods take `&self`; each engine sits behind a
//! [`parking_lot::Mutex`], matching the existing `GpuChannel` pattern of
//! `RwLock<GPFifoProcessor>`. The GPU thread is the only caller during
//! dispatch, so the locks are uncontended; they exist to satisfy the
//! `Send + Sync` bound of `FifoProcessor`.
//!
//! Caller contract: `GpuContext::set_gpu_thread` must have been called on
//! the dispatching thread before the first
//! [`GPFifoDevice::dispatch_calls`](crate::engine::gpfifo::gpfifo_device::GPFifoDevice::dispatch_calls)
//! (it populates the host `Capabilities` exactly like C# `GpuContext`
//! setting `Capabilities` during GPU-thread initialization).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::{Mutex, MutexGuard};
use ryujinx_graphics_device::IDeviceState;
use ryujinx_graphics_gal::traits::Pipeline;
use ryujinx_graphics_gal::types::{BufferHandle, BufferRange, Capabilities};
use ryujinx_graphics_gal::{BufferAccess, Renderer};
use ryujinx_memory::range::AddressRange;

use crate::engine::compute::{ComputeClass, ComputeClassAction};
use crate::engine::dma::dma_class::DmaClass;
use crate::engine::gpfifo::gpfifo_class::GPFifoClass;
use crate::engine::gpfifo::gpfifo_device::{FifoEntryFeed, FifoProcessor, FifoSession};
use crate::engine::gpfifo::gpfifo_processor::{MultiEntryBurst, PacketBurst, ProcessorContext};
use crate::engine::guest_write_journal::{GuestWriteJournal, SubmissionSerial};
use crate::engine::inline_to_memory::inline_to_memory_class::InlineToMemoryClass;
use crate::engine::threed::ThreeDClass;
use crate::engine::threed::state_updater::StateUpdaterDeps;
use crate::engine::threed::threed_class::{PacketDeps, PacketFastDeps};
use crate::engine::twod::TwodClass;
use crate::engine::twod::twod_class_state::TwodClassState;
use crate::engine::types::{Boolean32, ColorFormat, GpuVa, MemoryLayout};
use crate::gpu_channel::GpuChannel;
use crate::gpu_context::{GpuContext, GuestBarrier};
use crate::image::sampler_pool_cache::SamplerPoolCache;
use crate::image::texture_cache::TextureCache;
use crate::image::texture_manager::TextureManager;
use crate::image::texture_pool_cache::TexturePoolCache;
use crate::memory::buffer::{BufferContextOps, BufferRendererOps};
use crate::memory::memory_manager::PendingUnmaps;
use crate::memory::support_buffer_updater::SupportBufferUpdater;
use crate::memory::{BufferCache, BufferManager, BufferMigration, MemoryManager, PhysicalMemory};
use crate::shader::ShaderCache;
use crate::synchronization::{HostSyncFlags, SyncActionHandler, SynchronizationManager};

// ---------------------------------------------------------------------------
// Buffer-cache adapters over GpuContext
// ---------------------------------------------------------------------------

/// [`BufferRendererOps`] over the context's renderer: the host-buffer
/// operations C# `Buffer` performs through `_context.Renderer` /
/// `_context.Renderer.Pipeline`.
pub(crate) struct RendererBufferOps<R: Renderer + 'static>(pub(crate) Arc<GpuContext<R>>);

impl<R: Renderer + 'static> BufferRendererOps for RendererBufferOps<R> {
    fn create_buffer(&self, size: i32, access: BufferAccess) -> BufferHandle {
        self.0.renderer().create_buffer(size, access)
    }
    fn create_buffer_sparse(&self, storages: &[BufferRange]) -> BufferHandle {
        self.0.renderer().create_buffer_sparse(storages)
    }
    fn delete_buffer(&self, buffer: BufferHandle) {
        self.0.renderer().delete_buffer(buffer);
    }
    fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        // Buffers of the guest are only written on behalf of its engines, unlike those of
        // the emulator itself, which do not go through here.
        self.0
            .renderer()
            .set_buffer_data_engine(buffer, offset, data);
    }
    fn set_buffer_data_cpu_sync(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        self.0
            .renderer()
            .set_buffer_data_cpu_sync(buffer, offset, data);
    }
    fn set_buffer_data_batch_cpu_sync(&self, buffer: BufferHandle, spans: &[(i32, &[u8])]) {
        self.0
            .renderer()
            .set_buffer_data_batch_cpu_sync(buffer, spans);
    }
    fn set_buffer_data_batch_cpu_sync_owned(
        &self,
        buffer: BufferHandle,
        bytes: Arc<Vec<u8>>,
        spans: &[(i32, u32, u32)],
    ) {
        self.0
            .renderer()
            .set_buffer_data_batch_cpu_sync_owned(buffer, bytes, spans);
    }
    fn set_buffer_data_cpu_sync_with(
        &self,
        buffer: BufferHandle,
        max_spans: usize,
        fill: &mut dyn FnMut(
            &mut ryujinx_graphics_gal::CpuSyncStaging<'_>,
            &mut [ryujinx_graphics_gal::CpuSyncSpan],
        ) -> usize,
    ) {
        self.0
            .renderer()
            .set_buffer_data_cpu_sync_with(buffer, max_spans, fill);
    }
    fn set_buffer_data_ubo_inline(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        self.0
            .renderer()
            .set_buffer_data_ubo_inline(buffer, offset, data);
    }
    fn set_buffer_data_ubo_inline_with(
        &self,
        buffer: BufferHandle,
        offset: usize,
        size: usize,
        write_fn: &mut dyn FnMut(&mut [u8]),
    ) {
        self.0
            .renderer()
            .set_buffer_data_ubo_inline_with(buffer, offset, size, write_fn);
    }
    fn host_buffers_are_cached(&self) -> bool {
        self.0.renderer().host_buffers_are_cached()
    }
    fn all_buffers_are_host_visible(&self) -> bool {
        self.0.renderer().all_buffers_are_host_visible()
    }
    fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        self.0.renderer().get_buffer_data(buffer, offset, size)
    }
    fn get_buffer_data_synced(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        self.0
            .renderer()
            .get_buffer_data_synced(buffer, offset, size)
    }
    fn try_get_retired_buffer_data(
        &self,
        buffer: BufferHandle,
        offset: i32,
        size: i32,
    ) -> Option<Vec<u8>> {
        self.0
            .renderer()
            .try_get_retired_buffer_data(buffer, offset, size)
    }
    fn copy_buffer(
        &self,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: i32,
        dst_offset: i32,
        size: i32,
    ) {
        self.0
            .renderer()
            .pipeline()
            .copy_buffer(src, dst, src_offset, dst_offset, size);
    }
    fn clear_buffer(&self, buffer: BufferHandle, offset: i32, size: i32, value: u32) {
        self.0
            .renderer()
            .pipeline()
            .clear_buffer(buffer, offset, size, value);
    }
    fn wait_sync(&self, sync_number: u64) {
        self.0.renderer().wait_sync(sync_number);
    }
    fn create_sync(&self, id: u64, strict: bool) {
        self.0.renderer().create_sync(id, strict);
    }
    fn get_current_sync(&self) -> u64 {
        self.0.renderer().get_current_sync()
    }
    fn snapshot_buffer_for_readback(
        &self,
        buffer: BufferHandle,
        offset: usize,
        size: usize,
        sync_id: u64,
        on_retire: Box<dyn FnOnce(&[u8]) + Send>,
    ) -> bool {
        self.0
            .renderer()
            .snapshot_buffer_for_readback(buffer, offset, size, sync_id, on_retire)
    }
    fn background_context_action(&self, action: Box<dyn FnOnce() + Send>) {
        // C# `IRenderer.BackgroundContextAction(action)` defaults
        // `alwaysBackground` to false.
        self.0.renderer().background_context_action(action, false);
    }
}

/// [`BufferContextOps`] over the context: the sync/sequence bookkeeping C#
/// `Buffer` performs through `_context`.
struct ContextBufferOps<R: Renderer + 'static>(Arc<GpuContext<R>>);

impl<R: Renderer + 'static> BufferContextOps for ContextBufferOps<R> {
    fn sync_number(&self) -> u64 {
        self.0.sync_number()
    }
    fn sequence_number(&self) -> i32 {
        self.0.sequence_number()
    }
    fn register_sync_action(&self, action: Box<dyn SyncActionHandler + Send>) {
        // C# `GpuContext.RegisterSyncAction(action)` defaults `syncpointOnly`
        // to false.
        self.0.register_sync_action(action, false);
    }
    fn register_buffer_migration(&self, migration: Arc<BufferMigration>) {
        self.0.register_buffer_migration(migration);
    }
    fn system_memory_type(&self) -> ryujinx_graphics_gal::SystemMemoryType {
        self.0.capabilities().memory_type
    }
    fn supports_sparse_buffer(&self) -> bool {
        self.0.capabilities().supports_sparse_buffer
    }
    fn notify_buffer_recreated(&self) {
        self.0.bump_buffer_generation();
    }
    fn buffer_generation(&self) -> u64 {
        self.0.buffer_generation()
    }
    fn bda_write_epoch(&self) -> u64 {
        self.0.bda_write_epoch()
    }
    fn bda_write_epoch_at_sync(&self, sync_number: u64) -> Option<u64> {
        self.0.bda_write_epoch_at_sync(sync_number)
    }
    fn last_bda_write_sync(&self) -> u64 {
        self.0.last_bda_write_sync()
    }
    fn ensure_sync_created(&self, sync_number: u64) -> bool {
        if sync_number >= self.0.sync_number() && self.0.is_gpu_thread() {
            self.0
                .create_host_sync_if_needed(HostSyncFlags::FORCE | HostSyncFlags::STRICT);
        }
        sync_number < self.0.sync_number()
    }
    fn is_gpu_thread(&self) -> bool {
        self.0.is_gpu_thread()
    }
    fn frame_number(&self) -> u64 {
        self.0.frame_number()
    }
    fn set_pending_readback_sync(&self) {
        self.0.set_pending_readback_sync();
    }
    fn guest_cpu_write_gen(&self) -> u64 {
        self.0.guest_cpu_write_gen()
    }
    fn gpu_flush_epoch(&self) -> u64 {
        self.0.gpu_flush_epoch()
    }
    fn is_low_vram_host(&self) -> bool {
        let max_vram = self.0.capabilities().maximum_gpu_memory;
        max_vram > 0 && max_vram <= 6 * 1024 * 1024 * 1024
    }
}

// ---------------------------------------------------------------------------
// Macro write targets
// ---------------------------------------------------------------------------

/// [`IDeviceState`] view of the 3D engine for MME macro execution
/// (C# passes `_3dClass` as the `IDeviceState` to `GPFifoClass.CallMme`).
///
/// Each macro-issued register write locks the 3D engine and the channel deps
/// in the documented order and runs the full production write path. The
/// GPFIFO class itself is *not* reachable here -- `GPFifoClass::call_mme`
/// holds the exclusive borrow while the macro runs -- so draws issued from
/// inside a macro pass `fifo_class: None` to `ThreeDClass::write`: a pending
/// `WaitForIdle` sync is then created by the next non-macro `UpdateState`
/// (C# creates it inside the macro's draw; the sync itself is never lost).
struct ThreedMacroTarget<'a, R: Renderer + 'static> {
    threed: &'a mut ThreeDClass<R>,
    deps: StateUpdaterDeps<'a, R>,
}

static MME_DMA_DIAG_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static MME_DMA_WAIT_SYNC_CNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MME_DMA_WAIT_SYNC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MME_DMA_WAIT_CHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MME_DMA_WAIT_SAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MME_DMA_BUF_FLUSH_CNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MME_DMA_BUF_FLUSH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MME_DMA_MOD_FLUSH_CNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MME_DMA_MOD_FLUSH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn mme_dma_diag_enabled() -> bool {
    *MME_DMA_DIAG_ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

/// Prints `sync_mme_dma_read` synchronization breakdown (`RYUJINX_DIAG_STATS=1`).
#[allow(clippy::cast_precision_loss)]
pub fn dump_mme_dma_diag() {
    use std::sync::atomic::Ordering;
    let ws_c = MME_DMA_WAIT_SYNC_CNT.load(Ordering::Relaxed);
    let ws_ns = MME_DMA_WAIT_SYNC_NS.load(Ordering::Relaxed);
    let ws_chg = MME_DMA_WAIT_CHANGED.load(Ordering::Relaxed);
    let ws_same = MME_DMA_WAIT_SAME.load(Ordering::Relaxed);
    let bf_c = MME_DMA_BUF_FLUSH_CNT.load(Ordering::Relaxed);
    let bf_ns = MME_DMA_BUF_FLUSH_NS.load(Ordering::Relaxed);
    let mf_c = MME_DMA_MOD_FLUSH_CNT.load(Ordering::Relaxed);
    let mf_ns = MME_DMA_MOD_FLUSH_NS.load(Ordering::Relaxed);
    eprintln!(
        "[diag-mme-dma] wait_sync={ws_c}({:.1}ms, changed={ws_chg}, same={ws_same}) bda_buf_flush={bf_c}({:.1}ms) ssbo_mod_flush={mf_c}({:.1}ms)",
        ws_ns as f64 / 1e6,
        bf_ns as f64 / 1e6,
        mf_ns as f64 / 1e6,
    );
    crate::engine::gpfifo::gpfifo_class::dump_mme2_hle_diag();
    crate::engine::gpfifo::gpfifo_processor::sub0_diag::dump();
    crate::engine::mme::macro_hle::flush_range_diag::dump();
}

/// Range to read back ahead of an MME read of `[pa, end_pa)` that overlaps bytes
/// modified by a shader, within the buffer at `[buf_start, buf_end)`.
///
/// The per-draw reads of a list tend to be a few words each and right next to one
/// another, so that a read within a page has all of it read back. One that crosses
/// pages is large enough by itself.
const fn mme_ssbo_flush_window(pa: u64, end_pa: u64, buf_start: u64, buf_end: u64) -> (u64, u64) {
    let align = if pa >> 12 == (end_pa - 1) >> 12 {
        0x1000
    } else {
        64
    };
    clamp_flush_window(pa, end_pa, align, buf_start, buf_end)
}

/// Range to read back ahead of an MME read of `[pa, end_pa)` that a BDA shader may
/// have written, within the buffer at `[buf_start, buf_end)`: the 64 KiB block that
/// it is in, or all of them if it crosses into others.
const fn mme_bda_flush_window(pa: u64, end_pa: u64, buf_start: u64, buf_end: u64) -> (u64, u64) {
    clamp_flush_window(pa, end_pa, 0x1_0000, buf_start, buf_end)
}

/// Aligns `[pa, end_pa)` to `align` bytes, without leaving `[buf_start, buf_end)`.
const fn clamp_flush_window(
    pa: u64,
    end_pa: u64,
    align: u64,
    buf_start: u64,
    buf_end: u64,
) -> (u64, u64) {
    let start = pa & !(align - 1);
    let end = end_pa.saturating_add(align - 1) & !(align - 1);
    (
        if start > buf_start { start } else { buf_start },
        if end < buf_end { end } else { buf_end },
    )
}

/// Adds `[start, end)` to what was read back in the current epoch. It may be again and
/// again, if draws keep writing to it.
fn note_flushed_range(shared: &mut crate::engine::mme::Mme2SharedState, start: u64, end: u64) {
    let ranges = &mut shared.flushed_pa_ranges;
    if !ranges.iter().rev().any(|&(s, e)| start >= s && end <= e) {
        ranges.push((start, end));
    }
}

/// Synchronizes GPU-side writes into guest physical memory before an Ampere
/// `MMEv2` DMA read (`MME_DMA_READ` / `MME_DMA_READ_FIFOED` / `MME_DMA_REDUCTION`),
/// amortizing host readbacks across back-to-back reads within one GPU-write epoch.
fn sync_mme_dma_read<R: Renderer + 'static>(
    deps: &mut StateUpdaterDeps<'_, R>,
    gpu_va: u64,
    byte_len: u64,
    shared: &mut crate::engine::mme::Mme2SharedState,
) {
    if byte_len == 0 || gpu_va == 0 || !deps.memory_manager.is_mapped(gpu_va) {
        return;
    }

    // Everything below looks at the physical range that starts at `gpu_va`, which
    // is not all of a read that crosses into a page mapped elsewhere.
    if (gpu_va ^ gpu_va.wrapping_add(byte_len - 1)) >= 0x1000 {
        let range = deps.memory_manager.get_physical_regions(gpu_va, byte_len);
        if range.count() > 1 {
            let mut va = gpu_va;
            for i in 0..range.count() {
                let size = range.get_sub_range(i).size();
                sync_mme_dma_read(deps, va, size, shared);
                va += size;
            }
            return;
        }
    }

    // Flush any pending GPU counter query (e.g. occlusion / samples-passed) at this VA.
    if let Some(evt) = deps.memory_manager.counter_cache().find_event(gpu_va) {
        evt.flush();
        let mut wrote_this = false;
        deps.memory_manager.flush_counter_writebacks_with(|va| {
            deps.guest_writes.record_gpu_va(deps.memory_manager, va, 16);
            deps.buffer_cache
                .force_dirty_gpu_va(deps.memory_manager, va, 16);
            if va == gpu_va {
                wrote_this = true;
            }
        });
        if wrote_this {
            return;
        }
    }

    let pa = deps.memory_manager.translate(gpu_va);
    if pa == crate::memory::PTE_UNMAPPED {
        return;
    }
    let cur_epoch = deps.context.gpu_write_epoch();
    let cur_bda_epoch = deps.context.bda_write_epoch();
    let bda_epoch_changed = shared.synced_bda_write_epoch != cur_bda_epoch;
    if shared.synced_gpu_write_epoch != cur_epoch || bda_epoch_changed {
        shared.synced_gpu_write_epoch = cur_epoch;
        shared.flushed_pa_ranges.clear();
    }

    let end_pa = pa.saturating_add(byte_len);
    // Draws, transform feedback and copies write to buffers without a new epoch, so it
    // takes a look at those as well.
    if !bda_epoch_changed
        && shared
            .flushed_pa_ranges
            .iter()
            .rev()
            .any(|&(s, e)| pa >= s && end_pa <= e)
        && !deps.buffer_cache.may_range_be_modified(pa, byte_len)
    {
        return;
    }

    let diag = mme_dma_diag_enabled();
    let overlaps = deps
        .buffer_cache
        .find_physical_buffer_overlaps(pa, byte_len);
    let overlaps_len = overlaps.len();
    if !overlaps.is_empty() {
        // How much of the range is as new in guest memory as it gets.
        let mut settled_len = 0;
        for buf in overlaps {
            buf.copy_from_dependant_virtual_buffers();
            let (buf_start, buf_end) = (buf.address(), buf.end_address());
            let start = pa.max(buf_start);
            let len = end_pa.min(buf_end).saturating_sub(start);
            let mut is_settled = false;
            if buf.is_modified(start, len) {
                let t0 = diag.then(std::time::Instant::now);
                // SSBO-written buffer: these can be tens of MiB large, of which the
                // macro reads a few words per draw.
                let (win_start, win_end) = mme_ssbo_flush_window(pa, end_pa, buf_start, buf_end);
                buf.flush_modified_range(win_start, win_end - win_start);
                if let Some(t0) = t0 {
                    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    let n =
                        MME_DMA_MOD_FLUSH_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    MME_DMA_MOD_FLUSH_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
                    crate::engine::mme::macro_hle::flush_range_diag::record(
                        crate::engine::mme::macro_hle::flush_range_diag::Site::MmeDmaMod,
                        ns,
                    );
                    if n < 12 {
                        eprintln!(
                            "[diag-mme-dma] mod_flush #{n} va={gpu_va:#x} pa={pa:#x} len={byte_len} win={} buf={buf_start:#x}+{} dt={:.2}ms",
                            win_end - win_start,
                            buf.size(),
                            ns as f64 / 1e6,
                        );
                    }
                }
                note_flushed_range(shared, win_start, win_end);
                is_settled = true;
            }
            // Buffer may have been written via BDA (`PhysicalStorageBuffer64`) through
            // `BdaPageTable`'s priority BufferCache overlay, which only holds exposed
            // buffers. Each of those knows what of it was read back since. Flush a bounded
            // window around `pa` so consecutive visibility reads share a GPU readback.
            if buf.may_hold_bda_writes_for(start, len) {
                let (win_start, win_end) = mme_bda_flush_window(pa, end_pa, buf_start, buf_end);
                let t0 = diag.then(std::time::Instant::now);
                let did_flush = buf.flush_bda_writes(start, len, (win_start, win_end));
                if let Some(t0) = t0.filter(|_| did_flush) {
                    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    let n =
                        MME_DMA_BUF_FLUSH_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    MME_DMA_BUF_FLUSH_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
                    crate::engine::mme::macro_hle::flush_range_diag::record(
                        crate::engine::mme::macro_hle::flush_range_diag::Site::MmeDmaBda,
                        ns,
                    );
                    if n < 12 {
                        eprintln!(
                            "[diag-mme-dma] bda_buf_flush #{n} va={gpu_va:#x} pa={pa:#x} len={byte_len} win={} bda_ep={cur_bda_epoch} dt={:.2}ms",
                            win_end - win_start,
                            ns as f64 / 1e6,
                        );
                    }
                }
                if did_flush && buf.is_bda_exposed() {
                    // That waited for all of the raw writes, wherever they went.
                    shared.synced_bda_write_epoch = cur_bda_epoch;
                }
                if buf.may_hold_bda_writes_for(win_start, win_end - win_start) {
                    note_flushed_range(shared, start, start + len);
                } else {
                    note_flushed_range(shared, win_start, win_end);
                }
                is_settled = true;
            }
            // Just written by the CPU, without any GPU-modified bytes: guest memory is
            // already authoritative, whatever else of the buffer is dirty.
            if is_settled || buf.has_inline_dirty_overlapping(start, len) {
                settled_len += len;
            }
        }
        // Do NOT drain the GPU queue with `wait_sync` for that.
        if settled_len >= byte_len {
            return;
        }
    }

    // No BufferCache overlap: synchronize the GPU queue ONCE per BDA-write epoch
    // so zero-copy `PhysicalStorageBuffer64` writes to host DRAM are visible.
    // Non-BDA SSBO shaders cannot write outside registered `BufferCache` ranges,
    // and dedicated 64 KiB NVN report-semaphore pools (`ReportSemaphore` /
    // `CounterCache`) are written on the GPU thread rather than via BDA shaders.
    if shared.synced_bda_write_epoch != cur_bda_epoch && cur_bda_epoch > 0 {
        if deps.memory_manager.is_report_page(pa) {
            return;
        }
        let before = diag.then(|| {
            let mut b = [0u8; 24];
            let n = usize::try_from(byte_len.min(24)).unwrap_or(24);
            crate::memory::memory_manager::PhysicalMemoryOps::read(
                &**deps.physical_memory,
                pa,
                &mut b[..n],
            );
            (b, n)
        });
        let t0 = diag.then(std::time::Instant::now);
        // The sync that was next as of the last raw write covers all of them. Only if it
        // does not exist yet, the write may still be in the open command buffer, which has
        // to be submitted then. Backends take the sync 0 for completed.
        let mut sync_id = deps.context.last_bda_write_sync();
        if sync_id == 0 || sync_id >= deps.context.sync_number() {
            sync_id = deps.context.sync_number();
            deps.context
                .create_host_sync_if_needed(HostSyncFlags::FORCE | HostSyncFlags::STRICT);
        }
        let completed = deps.context.renderer().get_current_sync();
        if sync_id != 0 && completed < sync_id {
            deps.context.renderer().wait_sync(sync_id);
        }
        if let Some(t0) = t0 {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let n = MME_DMA_WAIT_SYNC_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            MME_DMA_WAIT_SYNC_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
            if let Some((bef, slen)) = before {
                let mut after_b = [0u8; 24];
                crate::memory::memory_manager::PhysicalMemoryOps::read(
                    &**deps.physical_memory,
                    pa,
                    &mut after_b[..slen],
                );
                let changed = bef[..slen] != after_b[..slen];
                if changed {
                    MME_DMA_WAIT_CHANGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else {
                    MME_DMA_WAIT_SAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if n < 15 {
                    eprintln!(
                        "[diag-mme-dma] wait_sync #{n} va={gpu_va:#x} pa={pa:#x} len={byte_len} ov={overlaps_len} bda_ep={cur_bda_epoch} chg={changed} bef={:02x?} aft={:02x?} dt={:.2}ms",
                        &bef[..slen.min(16)],
                        &after_b[..slen.min(16)],
                        ns as f64 / 1e6,
                    );
                }
            }
        }
        shared.synced_bda_write_epoch = cur_bda_epoch;
    }
}

impl<R: Renderer + 'static> IDeviceState for ThreedMacroTarget<'_, R>
where
    R::Program: 'static,
{
    #[inline]
    fn read(&self, offset: i32) -> i32 {
        self.threed.read(offset)
    }
    #[inline]
    fn write(&mut self, offset: i32, data: i32) {
        // Most macros only set registers, or select and bind uniform buffers.
        if !self.threed.try_write_fast(offset, data)
            && !self.threed.try_write_ubo_bind_fast(
                offset,
                data,
                self.deps.memory_manager,
                self.deps.buffer_manager,
                self.deps.buffer_cache,
            )
        {
            self.threed
                .write_full_deps(offset, data, None, &mut self.deps);
        }
    }
}

impl<R: Renderer + 'static> crate::engine::mme::Mme2Target for ThreedMacroTarget<'_, R>
where
    R::Program: 'static,
{
    fn sync_dma_read(
        &mut self,
        gpu_va: u64,
        byte_len: u64,
        shared: &mut crate::engine::mme::Mme2SharedState,
    ) {
        sync_mme_dma_read(&mut self.deps, gpu_va, byte_len, shared);
    }

    #[inline]
    fn try_write_plain(&mut self, offset: i32, data: i32) -> bool {
        self.threed.try_write_fast(offset, data)
    }

    #[inline]
    fn register_window(&mut self) -> Option<crate::engine::mme::RegisterWindow> {
        Some(self.threed.register_window())
    }

    fn notify_dma_write(&mut self, gpu_va: u64, byte_len: u64) {
        if byte_len <= 64 {
            self.deps.memory_manager.mark_report_page(gpu_va);
        }
        self.deps
            .guest_writes
            .record_gpu_va(self.deps.memory_manager, gpu_va, byte_len);
        self.deps
            .buffer_cache
            .force_dirty_gpu_va(self.deps.memory_manager, gpu_va, byte_len);
    }

    fn increment_syncpoint(&mut self, sync_mgr: &SynchronizationManager, id: u32) {
        self.deps.guest_writes.increment_syncpoint(sync_mgr, id);
    }
}

/// Byte offset of the only 2D engine register that is more than a plain store:
/// writing `PixelsFromMemorySrcY0Int` launches a blit.
const TWOD_LAUNCH_OFFSET: i32 =
    core::mem::offset_of!(TwodClassState, pixels_from_memory_src_y0_int) as i32;

/// Size up to which the memory written by a blit is recorded. Nothing that large is
/// a texture, so the registers do not make sense.
const MAX_RECORDED_BLIT_SIZE: u64 = 256 * 1024 * 1024;

/// Most that a semaphore release writes: the payload followed by a timestamp.
const MAX_SEMAPHORE_SIZE: u64 = 16;

/// Returns `true` when the 12-byte compute indirect grid at `gpu_va` stays
/// within a single 4 KiB page and overlaps a cached buffer that the GPU may
/// have modified there, without creating a tracked buffer on the CPU
/// pushbuffer ring.
#[inline]
fn is_indirect_grid_modified(
    memory_manager: &MemoryManager,
    buffer_cache: &BufferCache,
    gpu_va: u64,
) -> bool {
    const PAGE_SIZE: u64 = 0x1000;
    const GRID_BYTES: u64 = 12;
    if gpu_va == 0 || gpu_va % PAGE_SIZE > PAGE_SIZE - GRID_BYTES {
        return false;
    }
    let pa = memory_manager.translate(gpu_va);
    pa != crate::memory::PTE_UNMAPPED && buffer_cache.may_range_be_modified(pa, GRID_BYTES)
}

/// Launches a blit of the 2D engine of `channel`.
fn launch_twod_blit<R: Renderer + 'static>(
    channel: &ChannelProcessorContext<R>,
    twod: &mut TwodClass<R>,
    argument: i32,
    buffer_cache: &mut BufferCache,
    texture_cache: &mut TextureCache<R>,
) {
    channel
        .context
        .note_guest_barrier(GuestBarrier::EngineSwitch);
    twod.write(
        TWOD_LAUNCH_OFFSET,
        argument,
        &channel.memory_manager,
        texture_cache,
    );
    if !channel.context.config().fast_2d_copy {
        return;
    }
    let Some((gpu_va, size)) = twod_guest_write_range(twod) else {
        return;
    };
    if size <= MAX_RECORDED_BLIT_SIZE {
        channel
            .guest_writes
            .record_gpu_va(&channel.memory_manager, gpu_va, size);
        // Dirty overlapping buffers directly via `force_dirty_gpu_va` so
        // unrelated volatile buffers keep their `cur_seq` fast path.
        buffer_cache.force_dirty_gpu_va(&channel.memory_manager, gpu_va, size);
    } else {
        channel.guest_writes.invalidate();
        // Oversized blits are not tracked per-range; advance the CPU-write
        // visibility generation and sequence so buffers already uploaded in
        // this sequence re-check guest memory.
        channel.context.bump_guest_cpu_write_gen();
        channel.guest_writes.advance_sequence(&channel.context);
    }
}

/// GPU VA and maximum size of what the blit described by the registers of the 2D
/// engine writes to guest memory, or `None` if its result stays in a host texture.
///
/// Only copies between whole textures of the same layout may be done in guest memory
/// (`TwodClass::unscaled_full_copy`). Whether this one was also depends on what is
/// cached, so the range may turn out not to have been written.
fn twod_guest_write_range<R: Renderer + 'static>(twod: &TwodClass<R>) -> Option<(u64, u64)> {
    macro_rules! reg {
        ($field:ident) => {
            twod.read(core::mem::offset_of!(TwodClassState, $field) as i32) as u32
        };
    }

    let linear = bool::from(Boolean32::new(reg!(set_dst_memory_layout)));
    let height = reg!(set_dst_height);
    if linear != bool::from(Boolean32::new(reg!(set_src_memory_layout)))
        || reg!(set_src_block_size) != reg!(set_dst_block_size)
        || reg!(set_src_depth) != reg!(set_dst_depth)
        || reg!(set_src_height) != height
        || reg!(set_pixels_from_memory_dst_x0) != 0
        || reg!(set_pixels_from_memory_dst_y0) != 0
        || reg!(set_pixels_from_memory_dst_height) != height
    {
        return None;
    }
    let src_format = ColorFormat::try_from(reg!(set_src_format)).ok()?.convert();
    let format = ColorFormat::try_from(reg!(set_dst_format)).ok()?.convert();
    if src_format.format != format.format {
        return None;
    }

    let height = u64::from(height);
    let size = if linear {
        let stride = reg!(set_dst_pitch);
        if reg!(set_src_pitch) != stride {
            return None;
        }
        u64::from(stride) * height
    } else {
        let width = reg!(set_dst_width);
        if reg!(set_src_width) != width {
            return None;
        }
        let layout = MemoryLayout {
            packed: reg!(set_dst_block_size),
        };
        let row = (u64::from(width) * u64::from(format.bytes_per_pixel)).next_multiple_of(64);
        let rows = height.next_multiple_of(u64::from(layout.unpack_gob_blocks_in_y()) * 8);
        row.saturating_mul(rows * u64::from(layout.unpack_gob_blocks_in_z()))
    };
    let address = GpuVa {
        high: reg!(set_dst_offset_upper),
        low: reg!(set_dst_offset_lower),
    };
    Some((address.pack(), size))
}

/// [`IDeviceState`] view of the 2D engine for MME macro execution
/// (C# passes `_2dClass` as the `IDeviceState` to `GPFifoClass.CallMme`).
struct TwodMacroTarget<'a, R: Renderer + 'static> {
    channel: &'a ChannelProcessorContext<R>,
    twod: &'a mut TwodClass<R>,
    buffer_cache: &'a mut BufferCache,
    texture_cache: &'a mut TextureCache<R>,
}

impl<R: Renderer + 'static> IDeviceState for TwodMacroTarget<'_, R> {
    fn read(&self, offset: i32) -> i32 {
        self.twod.read(offset)
    }
    fn write(&mut self, offset: i32, data: i32) {
        if offset == TWOD_LAUNCH_OFFSET {
            launch_twod_blit(
                self.channel,
                self.twod,
                data,
                self.buffer_cache,
                self.texture_cache,
            );
        } else {
            self.twod.write_initial_register(offset, data);
        }
    }
}

impl<R: Renderer + 'static> crate::engine::mme::Mme2Target for TwodMacroTarget<'_, R> {
    fn try_write_plain(&mut self, offset: i32, data: i32) -> bool {
        let is_plain = offset != TWOD_LAUNCH_OFFSET;
        if is_plain {
            self.twod.write_initial_register(offset, data);
        }
        is_plain
    }

    fn increment_syncpoint(&mut self, sync_mgr: &SynchronizationManager, id: u32) {
        self.channel.guest_writes.increment_syncpoint(sync_mgr, id);
    }
}

/// [`IDeviceState`] view of the Compute engine (`subchannel 1`) for Ampere
/// `MMEv2` macro execution (`AMPERE_COMPUTE_B` / `0xC7C0`).
struct ComputeMacroTarget<'a, R: Renderer + 'static> {
    compute: &'a mut ComputeClass<R>,
    deps: StateUpdaterDeps<'a, R>,
    dispatched: bool,
    indirect_grid_gpu_va: Option<u64>,
}

impl<R: Renderer + 'static> IDeviceState for ComputeMacroTarget<'_, R>
where
    R::Program: 'static,
{
    fn read(&self, offset: i32) -> i32 {
        self.compute.read(offset)
    }
    fn write(&mut self, offset: i32, data: i32) {
        let action = if offset
            == crate::engine::inline_to_memory::inline_to_memory_class::offsets::LOAD_INLINE_DATA
        {
            self.deps
                .context
                .note_guest_barrier(GuestBarrier::EngineSwitch);
            self.compute.write_with_caches(
                offset,
                data,
                self.deps.buffer_cache,
                self.deps.texture_cache,
            )
        } else {
            self.compute.write(offset, data)
        };
        if !matches!(action, ComputeClassAction::None) {
            self.deps.check_excluded_bl_ranges();
        }
        match action {
            ComputeClassAction::SendSignalingPcasB => {
                self.compute.dispatch_compute(&mut self.deps);
                self.dispatched = true;
            }
            ComputeClassAction::SendSignalingPcas2B(act) => {
                self.compute.dispatch_pcas2(act, &mut self.deps);
                self.dispatched = true;
            }
            ComputeClassAction::DispatchInlineQmd => {
                self.compute
                    .dispatch_inline_qmd_indirect(self.indirect_grid_gpu_va.take(), &mut self.deps);
                self.dispatched = true;
            }
            ComputeClassAction::ReportAmpereSemaphore(arg) => {
                self.compute.report_ampere_semaphore(arg, &mut self.deps);
            }
            ComputeClassAction::ReportLegacySemaphore(arg) => {
                self.compute.report_legacy_semaphore(arg, &mut self.deps);
            }
            ComputeClassAction::None => {}
        }
    }
}

impl<R: Renderer + 'static> crate::engine::mme::Mme2Target for ComputeMacroTarget<'_, R>
where
    R::Program: 'static,
{
    fn sync_dma_read(
        &mut self,
        gpu_va: u64,
        byte_len: u64,
        shared: &mut crate::engine::mme::Mme2SharedState,
    ) {
        sync_mme_dma_read(&mut self.deps, gpu_va, byte_len, shared);
    }

    fn notify_dma_write(&mut self, gpu_va: u64, byte_len: u64) {
        if byte_len <= 64 {
            self.deps.memory_manager.mark_report_page(gpu_va);
        }
        self.deps
            .guest_writes
            .record_gpu_va(self.deps.memory_manager, gpu_va, byte_len);
        self.deps
            .buffer_cache
            .force_dirty_gpu_va(self.deps.memory_manager, gpu_va, byte_len);
    }

    fn increment_syncpoint(&mut self, sync_mgr: &SynchronizationManager, id: u32) {
        self.deps.guest_writes.increment_syncpoint(sync_mgr, id);
    }
}

// ---------------------------------------------------------------------------
// ChannelProcessorContext
// ---------------------------------------------------------------------------

/// Production [`ProcessorContext`] + [`FifoProcessor`]: owns the engine
/// subchannel classes and channel host resources for one GPU channel (see the
/// module documentation for the C# mapping).
pub struct ChannelProcessorContext<R: Renderer + 'static> {
    /// Shared GPU context (C# `GPFifoProcessor`'s `context` argument).
    context: Arc<GpuContext<R>>,
    /// The channel whose `GPFifoProcessor` decodes pushbuffers for us
    /// (C# `_channel`).
    channel: Arc<GpuChannel>,
    /// The channel's bound address space (C# `_channel.MemoryManager`).
    memory_manager: Arc<MemoryManager>,
    /// The physical memory the address space translates into (C#
    /// `_channel.MemoryManager.Physical`); pool creation inside the pool
    /// caches keeps an owning reference.
    physical_memory: Arc<PhysicalMemory>,
    /// 3D engine, subchannel 0 (C# `_3dClass`).
    threed: Mutex<ThreeDClass<R>>,
    /// Compute engine, subchannel 1 (C# `_computeClass`).
    compute: Mutex<ComputeClass<R>>,
    /// Inline-to-memory engine, subchannel 2 (C# `_i2mClass`).
    i2m: Mutex<InlineToMemoryClass<R>>,
    /// 2D engine, subchannel 3 (C# `_2dClass`).
    twod: Mutex<TwodClass<R>>,
    /// DMA copy engine, subchannel 4 (C# `_dmaClass`).
    dma: Mutex<DmaClass<R>>,
    /// Shared per-process buffer cache (C# `PhysicalMemory.BufferCache`).
    buffer_cache: Arc<Mutex<BufferCache>>,
    /// Buffer binding manager (C# `_channel.BufferManager`).
    buffer_manager: Mutex<BufferManager>,
    /// Texture binding manager (C# `_channel.TextureManager`).
    texture_manager: Mutex<TextureManager<R>>,
    /// Shared per-process texture cache (C# `PhysicalMemory.TextureCache`).
    texture_cache: Arc<Mutex<TextureCache<R>>>,
    /// Texture pool cache binding commits resolve guest-programmed texture
    /// pools from (C# `TextureManager._texturePoolCache`; see the module
    /// docs).
    texture_pool_cache: Mutex<TexturePoolCache<R>>,
    /// Sampler pool cache (C# `TextureManager._samplerPoolCache`; same note
    /// as [`Self::texture_pool_cache`]).
    sampler_pool_cache: Mutex<SamplerPoolCache<R>>,
    /// Shared per-process shader cache (C# `PhysicalMemory.ShaderCache`).
    shader_cache: Arc<Mutex<ShaderCache<R>>>,
    /// Journal of guest memory writes, shared by all users of `buffer_cache`.
    guest_writes: Arc<GuestWriteJournal>,
    /// Physical ranges that were unmapped, but not dropped from `buffer_cache` and
    /// `texture_cache` yet, shared by all users of those. Deferred so guest CPU
    /// `MemoryManager::unmap` never stalls behind a GPU frame/render-pass lock.
    pending_unmaps: Arc<PendingUnmaps>,
    /// Channel texture-pool reload flag shared with `memory_manager`.
    reload_pools_flag: Arc<AtomicBool>,
}

/// Every channel resource of [`StateUpdaterDeps`], locked in the documented
/// order and held together so a [`StateUpdaterDeps`] view can be built from
/// the guards (the deps struct wants plain `&mut` borrows).
struct ChannelDepsGuards<'a, R: Renderer + 'static> {
    channel: &'a ChannelProcessorContext<R>,
    context: &'a Arc<GpuContext<R>>,
    memory_manager: &'a Arc<MemoryManager>,
    physical_memory: &'a Arc<PhysicalMemory>,
    buffer_manager: MutexGuard<'a, BufferManager>,
    buffer_cache: MutexGuard<'a, BufferCache>,
    texture_manager: MutexGuard<'a, TextureManager<R>>,
    texture_cache: MutexGuard<'a, TextureCache<R>>,
    texture_pool_cache: MutexGuard<'a, TexturePoolCache<R>>,
    sampler_pool_cache: MutexGuard<'a, SamplerPoolCache<R>>,
    shader_cache: MutexGuard<'a, ShaderCache<R>>,
    support_buffer_updater: MutexGuard<'a, SupportBufferUpdater>,
    guest_writes: &'a GuestWriteJournal,
}

impl<R: Renderer + 'static> Drop for ChannelDepsGuards<'_, R> {
    fn drop(&mut self) {
        self.channel
            .drain_pending_unmaps_locked(&self.buffer_cache, &mut self.texture_cache);
    }
}

impl<R: Renderer + 'static> ChannelProcessorContext<R> {
    /// Locks `buffer_cache` and `texture_cache` in the documented order and
    /// immediately drains any deferred GPU unmap notifications.
    #[inline]
    fn lock_bc_tc(&self) -> (MutexGuard<'_, BufferCache>, MutexGuard<'_, TextureCache<R>>) {
        let bc = self.buffer_cache.lock();
        let mut tc = self.texture_cache.lock();
        self.drain_pending_unmaps_locked(&bc, &mut tc);
        (bc, tc)
    }

    /// Locks `buffer_cache`, draining any deferred GPU unmap notifications first
    /// if there are any (zero `texture_cache` lock on the common empty path).
    #[inline]
    fn lock_buffer_cache_draining(&self) -> MutexGuard<'_, BufferCache> {
        let bc = self.buffer_cache.lock();
        if !self.pending_unmaps.is_empty() {
            let mut tc = self.texture_cache.lock();
            self.drain_pending_unmaps_locked(&bc, &mut tc);
        }
        bc
    }

    /// Applies any deferred GPU unmap notifications accumulated while the GPU
    /// thread held `buffer_cache`/`texture_cache` (or deferred unconditionally
    /// from guest CPU `MemoryManager::unmap`/`map`), whichever channel they are for.
    #[inline]
    fn drain_pending_unmaps_locked(&self, bc: &BufferCache, tc: &mut TextureCache<R>) {
        if self.pending_unmaps.is_empty() {
            return;
        }
        let drained = self.pending_unmaps.take();
        if drained.is_empty() {
            return;
        }
        for unmapped in &drained {
            for i in 0..unmapped.count() {
                let sub = unmapped.get_sub_range(i);
                if sub.address() != crate::memory::PTE_UNMAPPED {
                    bc.memory_unmapped_handler(sub.address(), sub.size());
                }
            }
            let affected_textures = tc.memory_unmapped_handler(unmapped);
            for tex in affected_textures {
                tex.update_pool_mappings();
            }
        }
        self.reload_pools_flag.store(true, Ordering::Release);
    }
}

impl<R: Renderer + 'static> ChannelDepsGuards<'_, R> {
    /// Views the held guards as the state updater's dependency bundle.
    fn deps(&mut self) -> StateUpdaterDeps<'_, R> {
        StateUpdaterDeps {
            context: self.context,
            memory_manager: self.memory_manager,
            physical_memory: self.physical_memory,
            buffer_manager: &mut self.buffer_manager,
            buffer_cache: &mut self.buffer_cache,
            texture_manager: &mut self.texture_manager,
            texture_cache: &mut self.texture_cache,
            texture_pool_cache: &mut self.texture_pool_cache,
            sampler_pool_cache: &mut self.sampler_pool_cache,
            shader_cache: &mut self.shader_cache,
            support_buffer_updater: &mut self.support_buffer_updater,
            guest_writes: self.guest_writes,
        }
    }
}

impl<R: Renderer + 'static> ChannelProcessorContext<R>
where
    R::Program: 'static,
{
    /// Creates the production processor context for `channel`, binding
    /// `memory_manager` as the channel's address space.
    ///
    /// Mirrors the C# `GPFifoProcessor(GpuContext, GpuChannel)` constructor
    /// (engine construction order included), plus the
    /// `GpuChannel.BindMemory` step: callers create the channel, create the
    /// address-space `MemoryManager` (see
    /// [`GpuContext::create_memory_manager`]), and hand both here.
    /// `physical_memory` is the same process memory the manager translates
    /// into (see [`GpuContext::physical_memory`]); the channel caches are
    /// built over it. The [`ShaderCache`] shares the context's one renderer
    /// instance via [`GpuContext::renderer_arc`] (C# shares the single
    /// `IRenderer` reference; a second live backend would be a second device).
    #[must_use]
    #[allow(clippy::large_stack_frames)]
    pub fn new(
        context: Arc<GpuContext<R>>,
        channel: Arc<GpuChannel>,
        memory_manager: Arc<MemoryManager>,
        physical_memory: Arc<PhysicalMemory>,
    ) -> Arc<Self> {
        channel.bind_memory(Arc::clone(&memory_manager));

        let mut threed = ThreeDClass::new(Arc::clone(&context), Arc::clone(&channel));
        let mut compute = ComputeClass::new(Arc::clone(&context), Arc::clone(&channel));
        let mut i2m =
            InlineToMemoryClass::new_standalone(Arc::clone(&context), Arc::clone(&channel));
        let twod = TwodClass::new(Arc::clone(&context));
        let mut dma = DmaClass::new(Arc::clone(&context), Arc::clone(&channel));

        let caches = context.get_or_create_process_caches(&physical_memory, || {
            let buffer_cache = BufferCache::new(
                Arc::new(RendererBufferOps(Arc::clone(&context))),
                Arc::clone(&physical_memory),
                Arc::new(ContextBufferOps(Arc::clone(&context))),
            );
            let texture_cache = context.get_or_create_texture_cache(&physical_memory);
            let shader_cache = ShaderCache::new(Arc::clone(&context), context.renderer_arc());
            crate::gpu_context::ProcessGpuCaches::new(
                Arc::new(Mutex::new(buffer_cache)),
                texture_cache,
                Arc::new(Mutex::new(shader_cache)),
            )
        });
        caches.ensure_shader_cache_initialized(context.shader_cache_cancel());
        let guest_writes = GuestWriteJournal::for_buffer_cache(&caches.buffer_cache);
        threed.share_guest_writes(&guest_writes);
        compute.share_guest_writes(&guest_writes);
        i2m.share_guest_writes(Arc::clone(&guest_writes));
        dma.share_guest_writes(Arc::clone(&guest_writes));

        // The channel pool caches: binding commits resolve the guest
        // pool-state registers into pools through these (C# `TextureManager`
        // constructs its `TexturePoolCache`/`SamplerPoolCache` the same way).
        let texture_pool_cache = TexturePoolCache::new(Arc::clone(&context));
        let sampler_pool_cache = SamplerPoolCache::new(Arc::clone(&context));
        let texture_manager = TextureManager::new();

        // Mirror C# `MemoryManager` constructor + `GpuChannel.BindMemory`:
        // notify `CounterCache`, `BufferCache`, `TextureCache`, `TexturePool`,
        // and `TextureManager` whenever GPU virtual address mappings change.
        // Always defer `buffer_cache`/`texture_cache` invalidation onto
        // `pending_unmaps` so guest CPU `MemoryManager::unmap`/`map` never
        // locks GPU caches (drained immediately before any GPU cache access).
        // Channels share the queue like they share the caches.
        let pending_unmaps = Arc::clone(caches.buffer_cache.lock().pending_unmaps());
        memory_manager.defer_unmaps_to(&pending_unmaps);
        let reload_pools_flag = texture_manager.reload_pools_flag();
        memory_manager.add_pool_reload_flag(&reload_pools_flag);

        Arc::new(Self {
            context,
            channel,
            memory_manager,
            physical_memory,
            threed: Mutex::new(threed),
            compute: Mutex::new(compute),
            i2m: Mutex::new(i2m),
            twod: Mutex::new(twod),
            dma: Mutex::new(dma),
            buffer_cache: Arc::clone(&caches.buffer_cache),
            buffer_manager: Mutex::new(BufferManager::new()),
            texture_manager: Mutex::new(texture_manager),
            texture_cache: Arc::clone(&caches.texture_cache),
            texture_pool_cache: Mutex::new(texture_pool_cache),
            sampler_pool_cache: Mutex::new(sampler_pool_cache),
            shader_cache: Arc::clone(&caches.shader_cache),
            guest_writes,
            pending_unmaps,
            reload_pools_flag,
        })
    }

    /// The channel this context processes commands for.
    #[must_use]
    pub fn channel(&self) -> &Arc<GpuChannel> {
        &self.channel
    }

    /// The shared GPU context.
    #[must_use]
    pub fn context(&self) -> &Arc<GpuContext<R>> {
        &self.context
    }

    /// Populates Maxwell 3D and 2D hardware reset defaults on this channel,
    /// mirroring C# `ChannelInitialization.InitializeState(Channel)` called
    /// when `nvhost-gpu` opens a channel.
    pub fn initialize_state(&self) {
        let mut threed = self.threed.lock();
        let mut twod = self.twod.lock();
        crate::engine::channel_initialization::initialize_state(&mut threed, &mut twod);
    }

    /// Locks every [`StateUpdaterDeps`] resource in the documented order
    /// (`buffer_manager` -> `buffer_cache` -> `texture_manager` ->
    /// `texture_cache` -> `texture_pool_cache` -> `sampler_pool_cache` ->
    /// `shader_cache` -> `support_buffer_updater`). Callers that also need
    /// the 3D engine must lock `threed` *before* calling this (see the module
    /// docs).
    fn lock_deps(&self) -> ChannelDepsGuards<'_, R> {
        let buffer_manager = self.buffer_manager.lock();
        let mut buffer_cache = self.buffer_cache.lock();
        let texture_manager = self.texture_manager.lock();
        let mut texture_cache = self.texture_cache.lock();
        self.drain_pending_unmaps_locked(&buffer_cache, &mut texture_cache);
        // Ahead of a compute dispatch, which only looks at the generation this changes.
        buffer_cache
            .check_excluded_bl_ranges(texture_cache.large_block_linear_generation(), || {
                texture_cache.collect_large_block_linear_pa_ranges()
            });
        ChannelDepsGuards {
            channel: self,
            context: &self.context,
            memory_manager: &self.memory_manager,
            physical_memory: &self.physical_memory,
            buffer_manager,
            buffer_cache,
            texture_manager,
            texture_cache,
            texture_pool_cache: self.texture_pool_cache.lock(),
            sampler_pool_cache: self.sampler_pool_cache.lock(),
            shader_cache: self.shader_cache.lock(),
            support_buffer_updater: self.context.support_buffer_updater().lock(),
            guest_writes: &self.guest_writes,
        }
    }

    fn dispatch_compute_action(&self, action: ComputeClassAction) {
        match action {
            ComputeClassAction::SendSignalingPcasB => {
                // C# `ComputeClass.SendSignalingPcasB`: flush pending 3D
                // draws & UBOs, execute full compute dispatch, then force
                // 3D shader rebind before the next draw.
                self.perform_deferred_draws();
                self.flush_ubo_dirty();
                {
                    let mut compute = self.compute.lock();
                    let mut guards = self.lock_deps();
                    let mut deps = guards.deps();
                    compute.dispatch_compute(&mut deps);
                }
                self.threed.lock().notify_compute_dispatch();
            }
            ComputeClassAction::SendSignalingPcas2B(act) => {
                self.perform_deferred_draws();
                self.flush_ubo_dirty();
                {
                    let mut compute = self.compute.lock();
                    let mut guards = self.lock_deps();
                    let mut deps = guards.deps();
                    compute.dispatch_pcas2(act, &mut deps);
                }
                self.threed.lock().notify_compute_dispatch();
            }
            ComputeClassAction::DispatchInlineQmd => {
                self.perform_deferred_draws();
                self.flush_ubo_dirty();
                {
                    let mut compute = self.compute.lock();
                    let mut guards = self.lock_deps();
                    let mut deps = guards.deps();
                    compute.dispatch_inline_qmd(&mut deps);
                }
                self.threed.lock().notify_compute_dispatch();
            }
            ComputeClassAction::ReportAmpereSemaphore(arg) => {
                let compute = self.compute.lock();
                let mut guards = self.lock_deps();
                let mut deps = guards.deps();
                compute.report_ampere_semaphore(arg, &mut deps);
            }
            ComputeClassAction::ReportLegacySemaphore(arg) => {
                let compute = self.compute.lock();
                let mut guards = self.lock_deps();
                let mut deps = guards.deps();
                compute.report_legacy_semaphore(arg, &mut deps);
            }
            ComputeClassAction::None => {}
        }
    }

    fn write_subchannel1_batch(
        &self,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
        trace: bool,
    ) {
        let mut compute = Some(self.compute.lock());
        if !trace && !non_incrementing && !increment_once {
            if let Some(action) = compute
                .as_mut()
                .and_then(|c| c.try_write_inline_qmd_slice(start_method * 4, data))
            {
                drop(compute);
                if !matches!(action, ComputeClassAction::None) {
                    self.dispatch_compute_action(action);
                }
                return;
            }
        }
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        for &argument in data {
            let byte_offset = method * 4;
            if trace {
                eprintln!("[gpu-method] sub=1 offset={byte_offset:#x} arg={argument:#x}");
            }
            let guard = compute.get_or_insert_with(|| self.compute.lock());
            let action = if byte_offset
                == crate::engine::inline_to_memory::inline_to_memory_class::offsets::LOAD_INLINE_DATA
            {
                self.context.note_guest_barrier(GuestBarrier::EngineSwitch);
                let (mut bc, mut tc) = self.lock_bc_tc();
                guard.write_with_caches(byte_offset, argument, &mut bc, &mut tc)
            } else {
                guard.write(byte_offset, argument)
            };
            if !matches!(action, ComputeClassAction::None) {
                compute = None;
                self.dispatch_compute_action(action);
            }
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
    }

    fn write_subchannel2_batch(
        &self,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
        trace: bool,
    ) {
        let mut i2m = self.i2m.lock();
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        for &argument in data {
            let byte_offset = method * 4;
            if trace {
                eprintln!("[gpu-method] sub=2 offset={byte_offset:#x} arg={argument:#x}");
            }
            if byte_offset
                == crate::engine::inline_to_memory::inline_to_memory_class::offsets::LOAD_INLINE_DATA
            {
                self.context.note_guest_barrier(GuestBarrier::EngineSwitch);
                let (mut bc, mut tc) = self.lock_bc_tc();
                i2m.write_with_caches(byte_offset, argument, &mut bc, &mut tc);
            } else {
                i2m.write(byte_offset, argument);
            }
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
    }

    fn write_subchannel3_batch(
        &self,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
        trace: bool,
    ) {
        let mut twod = self.twod.lock();
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        for &argument in data {
            let byte_offset = method * 4;
            if trace {
                eprintln!("[gpu-method] sub=3 offset={byte_offset:#x} arg={argument:#x}");
            }
            if byte_offset == TWOD_LAUNCH_OFFSET {
                let (mut bc, mut tc) = self.lock_bc_tc();
                launch_twod_blit(self, &mut twod, argument, &mut bc, &mut tc);
            } else {
                twod.write_initial_register(byte_offset, argument);
            }
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
    }

    fn write_subchannel4_batch(
        &self,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
        trace: bool,
    ) {
        let mut dma = Some(self.dma.lock());
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        for &argument in data {
            let byte_offset = method * 4;
            if trace {
                eprintln!("[gpu-method] sub=4 offset={byte_offset:#x} arg={argument:#x}");
            }
            if byte_offset == crate::engine::dma::dma_class::LAUNCH_DMA_OFFSET
                && DmaClass::<R>::has_data_transfer(argument)
            {
                dma = None;
                self.perform_deferred_draws();
                self.refresh_modified_textures();
                self.flush_ubo_dirty();
                self.context.note_guest_barrier(GuestBarrier::EngineSwitch);
                let guard = dma.get_or_insert_with(|| self.dma.lock());
                let (mut bc, mut tc) = self.lock_bc_tc();
                guard.write_with_caches(byte_offset, argument, &mut bc, &mut tc);
            } else {
                dma.get_or_insert_with(|| self.dma.lock())
                    .write(byte_offset, argument);
            }
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ProcessorContext
// ---------------------------------------------------------------------------

impl<R: Renderer + 'static> ProcessorContext for ChannelProcessorContext<R>
where
    R::Program: 'static,
{
    fn memory_manager(&self) -> &MemoryManager {
        &self.memory_manager
    }

    fn get_timestamp(&self) -> u64 {
        self.context.get_timestamp()
    }

    fn capabilities(&self) -> &Capabilities {
        self.context.capabilities()
    }

    fn enable_macro_hle(&self) -> bool {
        self.context.config().enable_macro_hle
    }

    fn synchronization(&self) -> &SynchronizationManager {
        self.context.synchronization()
    }

    fn create_host_sync_if_needed(&self, flags: HostSyncFlags) {
        self.context.create_host_sync_if_needed(flags);
    }

    fn advance_sequence(&self) {
        self.context.note_guest_barrier(GuestBarrier::Sync);
        self.guest_writes.advance_sequence(&self.context);
    }

    fn pipeline_barrier(&self) {
        self.context.note_guest_barrier(GuestBarrier::WaitForIdle);
        // C# `GPFifoClass.WaitForIdle`: `_context.Renderer.Pipeline.Barrier()`.
        let pipeline = self.context.renderer().pipeline();
        pipeline.barrier();
        pipeline.invalidate_shader_data_cache();
    }

    fn pipeline_command_buffer_barrier(&self) {
        self.context.note_guest_barrier(GuestBarrier::WaitForIdle);
        // C# `GPFifoClass.SetReference`:
        // `_context.Renderer.Pipeline.CommandBufferBarrier()`.
        self.context.renderer().pipeline().command_buffer_barrier();
    }

    fn refresh_modified_textures(&self) {
        // C# `Syncpointb(Incr)`: `_channel.TextureManager.RefreshModifiedTextures()`.
        self.texture_manager.lock().refresh_modified_textures();
    }

    fn set_flush_skips(&self, count: i32) {
        self.channel.device().set_flush_skips(count);
    }

    fn note_cpu_sync(&self) {
        self.context.note_guest_barrier(GuestBarrier::Sync);
        self.guest_writes.invalidate();
        self.context.bump_guest_cpu_write_gen();
        self.context.advance_sequence();
    }

    fn note_syncpoint_wait(&self, id: u32) {
        self.context.note_guest_barrier(GuestBarrier::Sync);
        if self
            .guest_writes
            .note_syncpoint_wait(self.context.synchronization(), id)
        {
            self.context.bump_guest_cpu_write_gen();
        }
    }

    fn increment_syncpoint(&self, id: u32) {
        self.guest_writes
            .increment_syncpoint(self.context.synchronization(), id);
    }

    fn note_semaphore_release(&self, gpu_va: u64, payload: Option<u64>) {
        let (journal, memory) = (&self.guest_writes, &self.memory_manager);
        if let Some(payload) = payload {
            journal.record_semaphore_release(memory, gpu_va, MAX_SEMAPHORE_SIZE, payload);
        } else {
            journal.record_gpu_va(memory, gpu_va, MAX_SEMAPHORE_SIZE);
        }
    }

    fn note_semaphore_acquire(&self, gpu_va: u64, payload: u32) {
        self.context.note_guest_barrier(GuestBarrier::Sync);
        if self
            .guest_writes
            .note_semaphore_acquire(&self.memory_manager, gpu_va, payload)
        {
            self.context.bump_guest_cpu_write_gen();
            self.context.advance_sequence();
        }
    }

    fn wake_on_syncpoint(&self, id: u32, threshold: u32) -> Option<u64> {
        let device = self.channel.weak_device();
        self.context
            .synchronization()
            .register_callback_on_syncpoint(
                id,
                threshold,
                Arc::new(move |_| {
                    if let Some(device) = device.upgrade() {
                        device.signal_new_entries();
                    }
                }),
            )
    }

    fn write_subchannel0_batch(
        &self,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
        fifo_class: &mut GPFifoClass,
    ) {
        static METHOD_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace =
            *METHOD_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some());
        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        let t0 = prof.then(std::time::Instant::now);
        let mut threed = self.threed.lock();
        let mut guards: Option<ChannelDepsGuards<'_, R>> = None;
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        for &argument in data {
            let byte_offset = method * 4;
            if trace {
                eprintln!("[gpu-method] sub=0 offset={byte_offset:#x} arg={argument:#x}");
            }
            if !threed.try_write_fast(byte_offset, argument) {
                let g = guards.get_or_insert_with(|| self.lock_deps());
                let mut deps = g.deps();
                threed.write(byte_offset, argument, Some(fifo_class), &mut deps);
            }
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
        drop(guards);
        if let Some(t) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_sub0(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    fn write_subchannel_batch(
        &self,
        subchannel: i32,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
        fifo_class: &mut GPFifoClass,
    ) {
        if data.is_empty() {
            return;
        }
        if subchannel == 0 {
            self.write_subchannel0_batch(
                start_method,
                non_incrementing,
                increment_once,
                data,
                fifo_class,
            );
            return;
        }
        static METHOD_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace =
            *METHOD_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some());
        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        let t0 = prof.then(std::time::Instant::now);
        match subchannel {
            1 => {
                self.write_subchannel1_batch(
                    start_method,
                    non_incrementing,
                    increment_once,
                    data,
                    trace,
                );
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub1(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            2 => {
                self.write_subchannel2_batch(
                    start_method,
                    non_incrementing,
                    increment_once,
                    data,
                    trace,
                );
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub2(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            3 => {
                self.write_subchannel3_batch(
                    start_method,
                    non_incrementing,
                    increment_once,
                    data,
                    trace,
                );
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub3(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            4 => {
                self.write_subchannel4_batch(
                    start_method,
                    non_incrementing,
                    increment_once,
                    data,
                    trace,
                );
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub4(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            _ => {}
        }
    }

    fn write_subchannel(
        &self,
        subchannel: i32,
        byte_offset: i32,
        argument: i32,
        fifo_class: &mut GPFifoClass,
    ) {
        // Env-gated bring-up trace of every engine method (cached once).
        static METHOD_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *METHOD_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some()) {
            eprintln!("[gpu-method] sub={subchannel} offset={byte_offset:#x} arg={argument:#x}");
        }
        // C# `GPFifoProcessor.Send` subchannel switch (hardcoded NVN binding;
        // `SetObject` bind-channel writes are stored-and-ignored, and
        // subchannels 5-7 are dropped exactly like the C# switch without a
        // default arm).
        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        match subchannel {
            0 => {
                let t0 = prof.then(std::time::Instant::now);
                // Lock order: threed first, then the deps mutexes only when needed.
                let mut threed = self.threed.lock();
                if !threed.try_write_fast(byte_offset, argument) {
                    let mut guards = self.lock_deps();
                    let mut deps = guards.deps();
                    threed.write(byte_offset, argument, Some(fifo_class), &mut deps);
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub0(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            1 => {
                let t0 = prof.then(std::time::Instant::now);
                let action = {
                    let mut compute = self.compute.lock();
                    if byte_offset == crate::engine::inline_to_memory::inline_to_memory_class::offsets::LOAD_INLINE_DATA {
                        self.context.note_guest_barrier(GuestBarrier::EngineSwitch);
                        let (mut bc, mut tc) = self.lock_bc_tc();
                        compute.write_with_caches(byte_offset, argument, &mut bc, &mut tc)
                    } else {
                        compute.write(byte_offset, argument)
                    }
                };
                self.dispatch_compute_action(action);
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub1(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            2 => {
                let t0 = prof.then(std::time::Instant::now);
                let mut i2m = self.i2m.lock();
                if byte_offset == crate::engine::inline_to_memory::inline_to_memory_class::offsets::LOAD_INLINE_DATA {
                    self.context.note_guest_barrier(GuestBarrier::EngineSwitch);
                    let (mut bc, mut tc) = self.lock_bc_tc();
                    i2m.write_with_caches(byte_offset, argument, &mut bc, &mut tc);
                } else {
                    i2m.write(byte_offset, argument);
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub2(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            3 => {
                let t0 = prof.then(std::time::Instant::now);
                let mut twod = self.twod.lock();
                if byte_offset == TWOD_LAUNCH_OFFSET {
                    let (mut bc, mut tc) = self.lock_bc_tc();
                    launch_twod_blit(self, &mut twod, argument, &mut bc, &mut tc);
                } else {
                    twod.write_initial_register(byte_offset, argument);
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub3(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            4 => {
                let t0 = prof.then(std::time::Instant::now);
                if byte_offset == crate::engine::dma::dma_class::LAUNCH_DMA_OFFSET
                    && DmaClass::<R>::has_data_transfer(argument)
                {
                    // C# `DmaClass.DmaCopy`: refresh modified textures and flush
                    // dirty UBOs/pending draws before performing DMA transfers.
                    self.perform_deferred_draws();
                    self.refresh_modified_textures();
                    self.flush_ubo_dirty();
                    self.context.note_guest_barrier(GuestBarrier::EngineSwitch);
                    let mut dma = self.dma.lock();
                    let (mut bc, mut tc) = self.lock_bc_tc();
                    dma.write_with_caches(byte_offset, argument, &mut bc, &mut tc);
                } else {
                    self.dma.lock().write(byte_offset, argument);
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub4(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            _ => {}
        }
    }

    fn load_inline_data(&self, subchannel: i32, data: &[i32]) {
        // C# `GPFifoProcessor.TryFastI2mBufferUpdate` routing (subchannel
        // 0 -> 3D, 1 -> compute, 2 -> inline-to-memory).
        if subchannel != 0 {
            self.context.note_guest_barrier(GuestBarrier::EngineSwitch);
        }
        match subchannel {
            0 => {
                let mut threed = self.threed.lock();
                let (mut bc, mut tc) = self.lock_bc_tc();
                threed.load_inline_data_with_caches(data, &mut bc, &mut tc);
            }
            1 => {
                let mut compute = self.compute.lock();
                let (mut bc, mut tc) = self.lock_bc_tc();
                compute.load_inline_data_with_caches(data, &mut bc, &mut tc);
            }
            _ => {
                let mut i2m = self.i2m.lock();
                let (mut bc, mut tc) = self.lock_bc_tc();
                i2m.load_inline_data_with_caches(data, &mut bc, &mut tc);
            }
        }
    }

    fn constant_buffer_update(&self, data: &[i32]) {
        let t0 =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        // C# `ThreedClass.ConstantBufferUpdate(ReadOnlySpan<int>)`.
        self.threed.lock().constant_buffer_update_bulk(
            data,
            &self.memory_manager,
            &mut self.lock_buffer_cache_draining(),
        );
        if let Some(t) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_ubo(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    fn flush_ubo_dirty(&self) {
        let mut threed = self.threed.lock();
        if !threed.has_pending_ubo_dirty() {
            return;
        }
        let t0 =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        // C# `ThreedClass.FlushUboDirty()`.
        threed.flush_ubo_dirty(&self.memory_manager, &mut self.lock_buffer_cache_draining());
        if let Some(t) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_ubo(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    fn perform_deferred_draws(&self) {
        // C# `ThreedClass.PerformDeferredDraws()`: drains the deferred
        // instanced-draw queue. Fast-skip without locking cache/manager deps
        // when no instanced draw is pending (99%+ of macros).
        let mut threed = self.threed.lock();
        if !threed.has_deferred_draws() {
            return;
        }
        let mut guards = self.lock_deps();
        let mut deps = guards.deps();
        threed.perform_deferred_draws(&mut deps);
    }

    fn set_shadow_ram_control(&self, control: i32) {
        // C# `GPFifoProcessor.SetShadowRamControl` -> `_3dClass`.
        self.threed.lock().set_shadow_ram_control(control);
    }

    fn set_ampere_mode(&self, enabled: bool) {
        self.context.set_ampere_mode(enabled);
        self.threed.lock().set_ampere_mode(enabled);
    }

    fn force_all_dirty(&self) {
        // C# `GPFifoProcessor.ForceAllDirty`: `_3dClass.ForceStateDirty()` +
        // `_channel.BufferManager.Rebind()` + `_channel.TextureManager.Rebind()`.
        self.threed.lock().force_state_dirty();
        self.buffer_manager.lock().rebind();
        self.texture_manager.lock().rebind();
    }

    fn execute_macro(&self, subchannel: i32, macro_index: usize, fifo_class: &mut GPFifoClass) {
        // Env-gated bring-up trace (cached once): a macro that never
        // returns shows as this line with no following `[gpu-method]` output.
        static METHOD_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *METHOD_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some()) {
            let snapshot = fifo_class.macro_snapshot(macro_index, 8);
            eprintln!("[gpu-macro] sub={subchannel} index={macro_index:#x} snapshot={snapshot:x?}");
        }
        // C# `GPFifoProcessor.Send` macro path: only subchannel 0 (3D) and
        // subchannel 3 (2D) are valid macro targets; anything else is
        // ignored.
        let t0 =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        match subchannel {
            0 => {
                if !fifo_class.execute_pending_hle_with_mme2(
                    macro_index,
                    |hle_fn, arg0, arg0_va, fifo, shared| {
                        if crate::engine::mme::macro_hle::try_execute_dram_only(
                            hle_fn, arg0, fifo, shared,
                        ) {
                            return;
                        }
                        if hle_fn
                            == crate::engine::mme::MacroHleFunctionName::SetComputeIndirectGrid
                        {
                            let gy = fifo.pop_front().unwrap_or_default();
                            let gz = fifo.pop_front().unwrap_or_default();
                            let contiguous = arg0_va != u64::MAX
                                && gy.gpu_va == arg0_va.wrapping_add(4)
                                && gz.gpu_va == arg0_va.wrapping_add(8);
                            let use_buf = contiguous
                                && is_indirect_grid_modified(
                                    &self.memory_manager,
                                    &self.lock_buffer_cache_draining(),
                                    arg0_va,
                                );
                            shared.set_indirect_grid(
                                use_buf.then_some(arg0_va),
                                [arg0 as u32, gy.word as u32, gz.word as u32],
                            );
                            return;
                        }
                        let mut threed = self.threed.lock();
                        let mut guards = self.lock_deps();
                        let mut deps = guards.deps();
                        crate::engine::mme::macro_hle::execute_with_mme2(
                            hle_fn,
                            crate::engine::mme::FifoWord::new(arg0_va, arg0),
                            fifo,
                            &mut threed,
                            &mut deps,
                            shared,
                        );
                    },
                ) {
                    let mut threed = self.threed.lock();
                    let mut guards = self.lock_deps();
                    let mut target = ThreedMacroTarget {
                        threed: &mut threed,
                        deps: guards.deps(),
                    };
                    fifo_class.call_mme_with_context(
                        macro_index,
                        &mut target,
                        Some(&self.memory_manager),
                        Some(self.context.synchronization()),
                    );
                }
            }
            1 => {
                let handled = fifo_class.execute_pending_hle_with_mme2(
                    macro_index,
                    |hle_fn, arg0, arg0_va, fifo, shared| {
                        if crate::engine::mme::macro_hle::try_execute_dram_only(
                            hle_fn, arg0, fifo, shared,
                        ) {
                            return;
                        }
                        if hle_fn
                            == crate::engine::mme::MacroHleFunctionName::AmpereDispatchInlineQmd
                        {
                            self.perform_deferred_draws();
                            self.flush_ubo_dirty();
                            {
                                let mut compute = self.compute.lock();
                                let mut guards = self.lock_deps();
                                let mut deps = guards.deps();
                                compute.load_and_dispatch_inline_qmd(arg0, fifo, shared, &mut deps);
                            }
                            shared.clear_indirect_grid();
                            self.threed.lock().notify_compute_dispatch();
                            return;
                        }
                        if hle_fn
                            == crate::engine::mme::MacroHleFunctionName::AmpereComputePatchAndScheduleQmd
                        {
                            self.perform_deferred_draws();
                            self.flush_ubo_dirty();
                            {
                                let mut compute = self.compute.lock();
                                let mut guards = self.lock_deps();
                                let mut deps = guards.deps();
                                compute.patch_and_schedule_qmd(arg0, fifo, shared, &mut deps);
                            }
                            shared.clear_indirect_grid();
                            self.threed.lock().notify_compute_dispatch();
                            return;
                        }
                        if hle_fn == crate::engine::mme::MacroHleFunctionName::SetComputeIndirectGrid
                        {
                            let gy = fifo.pop_front().unwrap_or_default();
                            let gz = fifo.pop_front().unwrap_or_default();
                            let contiguous = arg0_va != u64::MAX
                                && gy.gpu_va == arg0_va.wrapping_add(4)
                                && gz.gpu_va == arg0_va.wrapping_add(8);
                            let use_buf = contiguous
                                && is_indirect_grid_modified(
                                    &self.memory_manager,
                                    &self.lock_buffer_cache_draining(),
                                    arg0_va,
                                );
                            shared.set_indirect_grid(
                                use_buf.then_some(arg0_va),
                                [arg0 as u32, gy.word as u32, gz.word as u32],
                            );
                            return;
                        }
                        if hle_fn
                            == crate::engine::mme::MacroHleFunctionName::AmpereComputeUploadInlineUbo
                        {
                            self.flush_ubo_dirty();
                            self.context.note_guest_barrier(GuestBarrier::EngineSwitch);
                            let mut compute = self.compute.lock();
                            let (mut bc, mut tc) = self.lock_bc_tc();
                            let dst_va =
                                compute.upload_inline_ubo(arg0, fifo, shared, &mut bc, &mut tc);
                            if let Some(grid_va) = shared.indirect_grid_gpu_va() {
                                if dst_va != 0 {
                                    bc.copy_buffer_gpu_va(
                                        &self.memory_manager,
                                        grid_va,
                                        dst_va.wrapping_add(4),
                                        12,
                                    );
                                }
                            }
                        }
                    },
                );
                if !handled {
                    self.perform_deferred_draws();
                    self.flush_ubo_dirty();
                    let indirect_grid_gpu_va = fifo_class.mme2_shared().indirect_grid_gpu_va();
                    let is_indirect_ubo_macro = indirect_grid_gpu_va.is_some()
                        && fifo_class.is_ampere_compute_indirect_ubo_macro(macro_index);
                    let dispatched = {
                        let mut compute = self.compute.lock();
                        let mut guards = self.lock_deps();
                        let mut target = ComputeMacroTarget {
                            compute: &mut compute,
                            deps: guards.deps(),
                            dispatched: false,
                            indirect_grid_gpu_va,
                        };
                        fifo_class.call_mme_with_context(
                            macro_index,
                            &mut target,
                            Some(&self.memory_manager),
                            Some(self.context.synchronization()),
                        );
                        if is_indirect_ubo_macro {
                            if let Some(grid_va) = indirect_grid_gpu_va {
                                let (hi, lo) = (
                                    target.compute.read(0x0188) as u32,
                                    target.compute.read(0x018C) as u32,
                                );
                                let dst_va = ((u64::from(hi & 0x1_FFFF)) << 32) | u64::from(lo);
                                if dst_va != 0 {
                                    target.deps.buffer_cache.copy_buffer_gpu_va(
                                        target.deps.memory_manager,
                                        grid_va,
                                        dst_va.wrapping_add(4),
                                        12,
                                    );
                                }
                            }
                        }
                        target.dispatched
                    };
                    if dispatched {
                        fifo_class.mme2_shared_mut().clear_indirect_grid();
                        self.threed.lock().notify_compute_dispatch();
                    }
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_m_sub1(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            3 => {
                let mut twod = self.twod.lock();
                let (mut bc, mut tc) = self.lock_bc_tc();
                let mut target = TwodMacroTarget {
                    channel: self,
                    twod: &mut twod,
                    buffer_cache: &mut bc,
                    texture_cache: &mut tc,
                };
                fifo_class.call_mme_with_context(
                    macro_index,
                    &mut target,
                    Some(&self.memory_manager),
                    Some(self.context.synchronization()),
                );
            }
            _ => {}
        }
        if let Some(t) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_macro(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Per-pushbuffer locked ProcessorContext (eliminates ~150K mutex ops/frame)
// ---------------------------------------------------------------------------

/// Shared caches locked lazily within a single command-buffer `process()` call
/// and released before anything that may block on another thread.
struct SharedCacheGuards<'a, R: Renderer + 'static> {
    channel: &'a ChannelProcessorContext<R>,
    buffer_cache: MutexGuard<'a, BufferCache>,
    texture_cache: MutexGuard<'a, TextureCache<R>>,
    shader_cache: MutexGuard<'a, ShaderCache<R>>,
    support_buffer_updater: MutexGuard<'a, SupportBufferUpdater>,
}

impl<'a, R: Renderer + 'static> SharedCacheGuards<'a, R> {
    /// Locks the shared caches in the documented order.
    fn lock(channel: &'a ChannelProcessorContext<R>) -> Self {
        let buffer_cache = channel.buffer_cache.lock();
        let mut texture_cache = channel.texture_cache.lock();
        channel.drain_pending_unmaps_locked(&buffer_cache, &mut texture_cache);
        Self {
            channel,
            buffer_cache,
            texture_cache,
            shader_cache: channel.shader_cache.lock(),
            support_buffer_updater: channel.context.support_buffer_updater().lock(),
        }
    }

    /// Drains any unmaps that arrived while this guard was already held
    /// (single `Acquire` bool check when empty).
    #[inline]
    fn drain_if_pending(&mut self) {
        self.channel
            .drain_pending_unmaps_locked(&self.buffer_cache, &mut self.texture_cache);
    }
}

impl<R: Renderer + 'static> Drop for SharedCacheGuards<'_, R> {
    fn drop(&mut self) {
        self.channel
            .drain_pending_unmaps_locked(&self.buffer_cache, &mut self.texture_cache);
    }
}

/// Per-channel graphics engine and resource guards bundled under one `RefCell`
/// so subchannel-0 bursts and macros borrow all five in a single operation.
struct GraphicsGuards<'a, R: Renderer + 'static> {
    threed: MutexGuard<'a, ThreeDClass<R>>,
    buffer_manager: MutexGuard<'a, BufferManager>,
    texture_manager: MutexGuard<'a, TextureManager<R>>,
    texture_pool_cache: MutexGuard<'a, TexturePoolCache<R>>,
    sampler_pool_cache: MutexGuard<'a, SamplerPoolCache<R>>,
}

/// Lazily-borrowed shared-cache guards paired with already-borrowed per-channel
/// graphics resources for subchannel-0 fast packet and batch loops on
/// [`LockedChannelContext`].
///
/// The per-channel graphics resources (`bm`, `tm`, `tpc`, `spc`) are borrowed
/// once from `LockedChannelContext::gfx` alongside `threed`, while
/// `shared_caches` is acquired lazily on first use (matching the documented
/// lock order `threed -> buffer_manager -> buffer_cache -> texture_cache ->
/// shader_cache -> support_buffer_updater`).
struct LazyPacketDeps<'a, 'b, R: Renderer + 'static>
where
    R::Program: 'static,
{
    ctx: &'b LockedChannelContext<'a, R>,
    bm: &'b mut BufferManager,
    tm: &'b mut TextureManager<R>,
    tpc: &'b mut TexturePoolCache<R>,
    spc: &'b mut SamplerPoolCache<R>,
    sc: Option<std::cell::RefMut<'b, SharedCacheGuards<'a, R>>>,
}

impl<'a, 'b, R: Renderer + 'static> LazyPacketDeps<'a, 'b, R>
where
    R::Program: 'static,
{
    #[inline]
    fn new(
        ctx: &'b LockedChannelContext<'a, R>,
        bm: &'b mut BufferManager,
        tm: &'b mut TextureManager<R>,
        tpc: &'b mut TexturePoolCache<R>,
        spc: &'b mut SamplerPoolCache<R>,
    ) -> Self {
        Self {
            ctx,
            bm,
            tm,
            tpc,
            spc,
            sc: None,
        }
    }

    /// Borrows the shared caches, locking them unless they still are.
    #[inline]
    fn borrow_shared_caches(
        ctx: &'b LockedChannelContext<'a, R>,
    ) -> std::cell::RefMut<'b, SharedCacheGuards<'a, R>> {
        std::cell::RefMut::map(ctx.shared_caches.borrow_mut(), |opt| {
            let sc = opt.get_or_insert_with(|| SharedCacheGuards::lock(ctx.channel));
            sc.drain_if_pending();
            sc
        })
    }

    /// Returns everything that draws need, borrowing shared caches if not yet
    /// borrowed.
    #[inline]
    fn all(&mut self) -> StateUpdaterDeps<'_, R> {
        let ctx = self.ctx;
        let sc: &mut SharedCacheGuards<'a, R> = self
            .sc
            .get_or_insert_with(|| Self::borrow_shared_caches(ctx));
        StateUpdaterDeps {
            context: &ctx.channel.context,
            memory_manager: &ctx.channel.memory_manager,
            physical_memory: &ctx.channel.physical_memory,
            buffer_manager: self.bm,
            buffer_cache: &mut sc.buffer_cache,
            texture_manager: self.tm,
            texture_cache: &mut sc.texture_cache,
            texture_pool_cache: self.tpc,
            sampler_pool_cache: self.spc,
            shader_cache: &mut sc.shader_cache,
            support_buffer_updater: &mut sc.support_buffer_updater,
            guest_writes: &ctx.channel.guest_writes,
        }
    }
}

impl<'a, R: Renderer + 'static> PacketDeps<R> for LazyPacketDeps<'a, '_, R>
where
    R::Program: 'static,
{
    #[inline]
    fn full(&mut self) -> Option<StateUpdaterDeps<'_, R>> {
        Some(self.all())
    }

    #[inline]
    fn fast_cache_gens(&mut self) -> Option<(&MemoryManager, &mut BufferCache, u64)> {
        let ctx = self.ctx;
        let sc: &mut SharedCacheGuards<'a, R> = self
            .sc
            .get_or_insert_with(|| Self::borrow_shared_caches(ctx));
        let tex_gen = sc.texture_cache.generation();
        Some((&ctx.channel.memory_manager, &mut sc.buffer_cache, tex_gen))
    }

    #[inline]
    fn fast_pb_bucket_gens(
        &mut self,
        pa_page: u64,
    ) -> Option<(&MemoryManager, &mut BufferCache, u64)> {
        let ctx = self.ctx;
        let sc: &mut SharedCacheGuards<'a, R> = self
            .sc
            .get_or_insert_with(|| Self::borrow_shared_caches(ctx));
        let tex_bucket_gen = sc.texture_cache.generation_for_64m_bucket(pa_page);
        Some((
            &ctx.channel.memory_manager,
            &mut sc.buffer_cache,
            tex_bucket_gen,
        ))
    }

    #[inline]
    fn report_deps(&mut self) -> Option<(&MemoryManager, &GuestWriteJournal, f32)> {
        Some((
            &self.ctx.channel.memory_manager,
            &self.ctx.channel.guest_writes,
            self.tm.render_target_scale(),
        ))
    }

    fn execute_non_hle_macro(
        &mut self,
        threed: &mut ThreeDClass<R>,
        fifo_class: &mut GPFifoClass,
        macro_index: usize,
        arg0_va: u64,
        arg0: i32,
        rest_va: u64,
        rest_args: &[i32],
    ) -> bool {
        let ctx = self.ctx;
        if threed.has_pending_ubo_dirty() {
            let sc = self
                .sc
                .get_or_insert_with(|| Self::borrow_shared_caches(ctx));
            threed.flush_ubo_dirty(&ctx.channel.memory_manager, &mut sc.buffer_cache);
        }
        let mut sc_opt = self.sc.is_none().then(|| ctx.shared_caches.borrow_mut());
        let shared = if let Some(sc) = self.sc.as_deref_mut() {
            Some((
                &mut *sc.buffer_cache,
                &mut *sc.texture_cache,
                &mut *sc.shader_cache,
                &mut *sc.support_buffer_updater,
            ))
        } else if let Some(sc_guard) = sc_opt.as_deref_mut() {
            sc_guard.as_mut().map(|sc| {
                (
                    &mut *sc.buffer_cache,
                    &mut *sc.texture_cache,
                    &mut *sc.shader_cache,
                    &mut *sc.support_buffer_updater,
                )
            })
        } else {
            None
        };
        let mut target = LazyThreedMacroTarget {
            channel: ctx.channel,
            threed,
            buffer_manager: self.bm,
            texture_manager: self.tm,
            texture_pool_cache: self.tpc,
            sampler_pool_cache: self.spc,
            shared,
        };
        fifo_class.call_mme_inline_slice(
            macro_index,
            ctx.channel.context.capabilities(),
            arg0_va,
            arg0,
            rest_va,
            rest_args,
            &mut target,
            Some(&ctx.channel.memory_manager),
            Some(ctx.channel.context.synchronization()),
        );
        true
    }

    #[inline]
    fn is_clean_gpu_va_range(&mut self, va: u64, byte_len: usize) -> bool {
        let Some(pa) = self.ctx.translate_pb_contiguous(va, byte_len) else {
            return false;
        };
        if let Some(sc) = self.sc.as_deref() {
            !sc.buffer_cache.is_range_modified(pa, byte_len as u64)
                && !sc.texture_cache.has_overlap_range(pa, byte_len as u64)
        } else if let Some(sc) = self.ctx.shared_caches.borrow().as_ref() {
            !sc.buffer_cache.is_range_modified(pa, byte_len as u64)
                && !sc.texture_cache.has_overlap_range(pa, byte_len as u64)
        } else {
            false
        }
    }
}

impl<'a, R: Renderer + 'static> PacketFastDeps for LazyPacketDeps<'a, '_, R>
where
    R::Program: 'static,
{
    #[inline]
    fn get(
        &mut self,
    ) -> (
        &MemoryManager,
        &mut BufferManager,
        &mut BufferCache,
        &mut SupportBufferUpdater,
    ) {
        let sc: &mut SharedCacheGuards<'a, R> = self
            .sc
            .get_or_insert_with(|| Self::borrow_shared_caches(self.ctx));
        (
            &self.ctx.channel.memory_manager,
            self.bm,
            &mut sc.buffer_cache,
            &mut sc.support_buffer_updater,
        )
    }
}

/// Direct [`PacketFastDeps`] over already-borrowed channel refs (used by
/// [`LazyThreedMacroTarget`]).
struct DirectPacketDeps<'a> {
    mm: &'a MemoryManager,
    bm: &'a mut BufferManager,
    bc: &'a mut BufferCache,
    sbu: &'a mut SupportBufferUpdater,
}

impl PacketFastDeps for DirectPacketDeps<'_> {
    #[inline]
    fn get(
        &mut self,
    ) -> (
        &MemoryManager,
        &mut BufferManager,
        &mut BufferCache,
        &mut SupportBufferUpdater,
    ) {
        (self.mm, self.bm, self.bc, self.sbu)
    }
}

/// Lazy [`Mme2Target`](crate::engine::mme::Mme2Target) for subchannel-0 MME
/// macros executed on [`LockedChannelContext`].
///
/// Holds only `Send + Sync` mutable references (no `RefCell` or `MutexGuard`
/// inside the struct) so it satisfies `IDeviceState: Send + Sync` safely. When
/// `LockedChannelContext::shared_caches` is not yet locked, `shared` is `None`
/// and plain/side-effect macros avoid locking the four shared cache mutexes
/// altogether; slow writes transiently lock them in the documented lock order.
struct LazyThreedMacroTarget<'a, R: Renderer + 'static> {
    channel: &'a ChannelProcessorContext<R>,
    threed: &'a mut ThreeDClass<R>,
    buffer_manager: &'a mut BufferManager,
    texture_manager: &'a mut TextureManager<R>,
    texture_pool_cache: &'a mut TexturePoolCache<R>,
    sampler_pool_cache: &'a mut SamplerPoolCache<R>,
    shared: Option<(
        &'a mut BufferCache,
        &'a mut TextureCache<R>,
        &'a mut ShaderCache<R>,
        &'a mut SupportBufferUpdater,
    )>,
}

impl<R: Renderer + 'static> IDeviceState for LazyThreedMacroTarget<'_, R>
where
    R::Program: 'static,
{
    #[inline]
    fn read(&self, offset: i32) -> i32 {
        self.threed.read(offset)
    }

    #[inline]
    fn write(&mut self, offset: i32, data: i32) {
        if self.threed.try_write_fast(offset, data) {
            return;
        }
        let needs_full = ThreeDClass::<R>::offset_needs_full_deps(offset);
        if let Some((bc, tc, shc, sbu)) = self.shared.as_mut() {
            if !needs_full {
                let mut fast = DirectPacketDeps {
                    mm: &self.channel.memory_manager,
                    bm: self.buffer_manager,
                    bc,
                    sbu,
                };
                if self
                    .threed
                    .try_write_fast_with_deps(offset, data, &mut fast)
                {
                    return;
                }
            }
            let mut deps = StateUpdaterDeps {
                context: &self.channel.context,
                memory_manager: &self.channel.memory_manager,
                physical_memory: &self.channel.physical_memory,
                buffer_manager: self.buffer_manager,
                buffer_cache: bc,
                texture_manager: self.texture_manager,
                texture_cache: *tc,
                texture_pool_cache: self.texture_pool_cache,
                sampler_pool_cache: self.sampler_pool_cache,
                shader_cache: *shc,
                support_buffer_updater: sbu,
                guest_writes: &self.channel.guest_writes,
            };
            self.threed.write_full_deps(offset, data, None, &mut deps);
        } else {
            let mut sc = SharedCacheGuards::lock(self.channel);
            if !needs_full {
                let mut fast = DirectPacketDeps {
                    mm: &self.channel.memory_manager,
                    bm: self.buffer_manager,
                    bc: &mut sc.buffer_cache,
                    sbu: &mut sc.support_buffer_updater,
                };
                if self
                    .threed
                    .try_write_fast_with_deps(offset, data, &mut fast)
                {
                    return;
                }
            }
            let mut deps = StateUpdaterDeps {
                context: &self.channel.context,
                memory_manager: &self.channel.memory_manager,
                physical_memory: &self.channel.physical_memory,
                buffer_manager: self.buffer_manager,
                buffer_cache: &mut sc.buffer_cache,
                texture_manager: self.texture_manager,
                texture_cache: &mut sc.texture_cache,
                texture_pool_cache: self.texture_pool_cache,
                sampler_pool_cache: self.sampler_pool_cache,
                shader_cache: &mut sc.shader_cache,
                support_buffer_updater: &mut sc.support_buffer_updater,
                guest_writes: &self.channel.guest_writes,
            };
            self.threed.write_full_deps(offset, data, None, &mut deps);
        }
    }
}

impl<R: Renderer + 'static> crate::engine::mme::Mme2Target for LazyThreedMacroTarget<'_, R>
where
    R::Program: 'static,
{
    fn sync_dma_read(
        &mut self,
        gpu_va: u64,
        byte_len: u64,
        shared_mme: &mut crate::engine::mme::Mme2SharedState,
    ) {
        if let Some((bc, tc, shc, sbu)) = self.shared.as_mut() {
            let mut deps = StateUpdaterDeps {
                context: &self.channel.context,
                memory_manager: &self.channel.memory_manager,
                physical_memory: &self.channel.physical_memory,
                buffer_manager: self.buffer_manager,
                buffer_cache: bc,
                texture_manager: self.texture_manager,
                texture_cache: *tc,
                texture_pool_cache: self.texture_pool_cache,
                sampler_pool_cache: self.sampler_pool_cache,
                shader_cache: *shc,
                support_buffer_updater: sbu,
                guest_writes: &self.channel.guest_writes,
            };
            sync_mme_dma_read(&mut deps, gpu_va, byte_len, shared_mme);
        } else {
            let mut sc = SharedCacheGuards::lock(self.channel);
            let mut deps = StateUpdaterDeps {
                context: &self.channel.context,
                memory_manager: &self.channel.memory_manager,
                physical_memory: &self.channel.physical_memory,
                buffer_manager: self.buffer_manager,
                buffer_cache: &mut sc.buffer_cache,
                texture_manager: self.texture_manager,
                texture_cache: &mut sc.texture_cache,
                texture_pool_cache: self.texture_pool_cache,
                sampler_pool_cache: self.sampler_pool_cache,
                shader_cache: &mut sc.shader_cache,
                support_buffer_updater: &mut sc.support_buffer_updater,
                guest_writes: &self.channel.guest_writes,
            };
            sync_mme_dma_read(&mut deps, gpu_va, byte_len, shared_mme);
        }
    }

    #[inline]
    fn try_write_plain(&mut self, offset: i32, data: i32) -> bool {
        self.threed.try_write_fast(offset, data)
    }

    #[inline]
    fn register_window(&mut self) -> Option<crate::engine::mme::RegisterWindow> {
        Some(self.threed.register_window())
    }

    fn notify_dma_write(&mut self, gpu_va: u64, byte_len: u64) {
        if byte_len <= 64 {
            self.channel.memory_manager.mark_report_page(gpu_va);
        }
        self.channel
            .guest_writes
            .record_gpu_va(&self.channel.memory_manager, gpu_va, byte_len);
        if let Some((bc, _, _, _)) = self.shared.as_mut() {
            bc.force_dirty_gpu_va(&self.channel.memory_manager, gpu_va, byte_len);
        } else {
            let mut sc = SharedCacheGuards::lock(self.channel);
            sc.buffer_cache
                .force_dirty_gpu_va(&self.channel.memory_manager, gpu_va, byte_len);
        }
    }

    fn increment_syncpoint(&mut self, sync_mgr: &SynchronizationManager, id: u32) {
        self.channel.guest_writes.increment_syncpoint(sync_mgr, id);
    }
}

/// Pushbuffer-scoped [`ProcessorContext`] wrapper that locks the 9 private
/// channel-owned mutexes (the engines, `buffer_manager`, `texture_manager`,
/// `texture_pool_cache`, `sampler_pool_cache`) — plus `GPFifoProcessor` for
/// batch sessions — ONCE for the entire batch and reuses lazily-acquired
/// shared cache guards across consecutive calls and macros on any subchannel.
/// As every engine is locked before the first shared cache is, switching
/// between them keeps to the documented lock order without letting go of the
/// caches.
struct LockedChannelContext<'a, R: Renderer + 'static>
where
    R::Program: 'static,
{
    channel: &'a ChannelProcessorContext<R>,
    trace: bool,
    prof: bool,
    /// When `true` (production batch sessions), `end_command_buffer` defers
    /// inline UBO flushes across consecutive GPFIFO entries until a draw,
    /// compute, DMA, sync, cache release, or session drop.
    defer_ubo_flush: bool,
    /// Tracks whether `ThreeDClass` may have pending deferred instanced draws so
    /// [`Self::perform_deferred_draws`] returns in O(1) with zero `RefCell::borrow`
    /// on the 99.99% of macros that do not enqueue deferred draws.
    has_deferred_draws: std::cell::Cell<bool>,
    /// Tracks whether `ThreeDClass` has buffered inline UBO words awaiting
    /// flush so [`Self::flush_ubo_dirty`] returns in O(1) with zero
    /// `RefCell::borrow` when empty.
    has_pending_ubo_dirty: std::cell::Cell<bool>,
    /// Single-page GPU VA -> PA translation cache for lazy pushbuffer
    /// cleanliness checks (validated against `MemoryManager::remap_generation`).
    pb_va_page: std::cell::Cell<u64>,
    pb_pa_page: std::cell::Cell<u64>,
    pb_remap_gen: std::cell::Cell<u64>,
    // Field drop order is reverse acquisition order (`shared_caches` -> engines
    // -> `gfx` -> `processor`).
    shared_caches: std::cell::RefCell<Option<SharedCacheGuards<'a, R>>>,
    dma: std::cell::RefCell<MutexGuard<'a, DmaClass<R>>>,
    twod: std::cell::RefCell<MutexGuard<'a, TwodClass<R>>>,
    i2m: std::cell::RefCell<MutexGuard<'a, InlineToMemoryClass<R>>>,
    compute: std::cell::RefCell<MutexGuard<'a, ComputeClass<R>>>,
    gfx: std::cell::RefCell<GraphicsGuards<'a, R>>,
    processor: std::cell::RefCell<
        Option<
            parking_lot::RwLockWriteGuard<
                'a,
                crate::engine::gpfifo::gpfifo_processor::GPFifoProcessor,
            >,
        >,
    >,
}

impl<R: Renderer + 'static> Drop for LockedChannelContext<'_, R>
where
    R::Program: 'static,
{
    fn drop(&mut self) {
        self.flush_ubo_dirty();
    }
}

impl<'a, R: Renderer + 'static> LockedChannelContext<'a, R>
where
    R::Program: 'static,
{
    /// Creates a test-compatible locked context without pre-locking
    /// `GPFifoProcessor` and with immediate end-of-command-buffer UBO flushes.
    #[cfg(test)]
    fn new(channel: &'a ChannelProcessorContext<R>) -> Self {
        Self::new_inner(channel, false)
    }

    /// Creates a production batch-session context that pre-locks
    /// `GPFifoProcessor` ONCE for all consecutive GPFIFO entries of this
    /// channel and defers end-of-entry UBO flushes across entries.
    fn new_session(channel: &'a ChannelProcessorContext<R>) -> Self {
        Self::new_inner(channel, true)
    }

    fn new_inner(channel: &'a ChannelProcessorContext<R>, lock_processor: bool) -> Self {
        static METHOD_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace =
            *METHOD_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some());
        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        // Lock order: `processor` (matching `force_all_dirty`) -> `threed` ->
        // other engines -> per-channel managers/pools -> `shared_caches` (lazy).
        let processor = lock_processor.then(|| channel.channel.processor_mut());
        let threed = channel.threed.lock();
        let has_deferred_draws = std::cell::Cell::new(threed.has_deferred_draws());
        let has_pending_ubo_dirty = std::cell::Cell::new(threed.has_pending_ubo_dirty());
        let compute = channel.compute.lock();
        let i2m = channel.i2m.lock();
        let twod = channel.twod.lock();
        let dma = channel.dma.lock();
        let buffer_manager = channel.buffer_manager.lock();
        let texture_manager = channel.texture_manager.lock();
        let texture_pool_cache = channel.texture_pool_cache.lock();
        let sampler_pool_cache = channel.sampler_pool_cache.lock();
        Self {
            channel,
            trace,
            prof,
            defer_ubo_flush: lock_processor,
            has_deferred_draws,
            has_pending_ubo_dirty,
            pb_va_page: std::cell::Cell::new(u64::MAX),
            pb_pa_page: std::cell::Cell::new(crate::memory::PTE_UNMAPPED),
            pb_remap_gen: std::cell::Cell::new(u64::MAX),
            shared_caches: std::cell::RefCell::new(None),
            dma: std::cell::RefCell::new(dma),
            twod: std::cell::RefCell::new(twod),
            i2m: std::cell::RefCell::new(i2m),
            compute: std::cell::RefCell::new(compute),
            gfx: std::cell::RefCell::new(GraphicsGuards {
                threed,
                buffer_manager,
                texture_manager,
                texture_pool_cache,
                sampler_pool_cache,
            }),
            processor: std::cell::RefCell::new(processor),
        }
    }

    #[inline]
    fn translate_pb_contiguous(&self, va: u64, byte_len: usize) -> Option<u64> {
        let mm = &self.channel.memory_manager;
        let off = va & 0xFFF;
        if off + (byte_len as u64) <= 0x1000 {
            let page = va & !0xFFF;
            let remap_gen = mm.remap_generation();
            if page == self.pb_va_page.get() && remap_gen == self.pb_remap_gen.get() {
                return Some(self.pb_pa_page.get() | off);
            }
            let pa = mm.translate(va);
            if pa != crate::memory::PTE_UNMAPPED {
                self.pb_va_page.set(page);
                self.pb_pa_page.set(pa & !0xFFF);
                self.pb_remap_gen.set(remap_gen);
                return Some(pa);
            }
            return None;
        }
        mm.translate_contiguous(va, byte_len)
    }

    #[inline]
    fn try_is_clean_pushbuffer(&self, va: u64, byte_len: usize) -> bool {
        if byte_len == 0 {
            return true;
        }
        if self.has_pending_ubo_dirty.get() {
            self.flush_ubo_dirty();
        }
        let sc_opt = self.shared_caches.borrow();
        let Some(sc) = sc_opt.as_ref() else {
            return false;
        };
        let Some(pa) = self.translate_pb_contiguous(va, byte_len) else {
            return false;
        };
        !sc.buffer_cache.is_range_modified(pa, byte_len as u64)
            && !sc.texture_cache.has_overlap_range(pa, byte_len as u64)
    }

    #[inline]
    fn process_typed(&self, base_gpu_va: u64, command_buffer: &[i32]) {
        if let Some(proc) = self.processor.borrow_mut().as_deref_mut() {
            proc.process_with(base_gpu_va, command_buffer, self);
        } else {
            self.channel
                .channel
                .process_command_buffer_typed(base_gpu_va, command_buffer, self);
        }
    }

    #[inline]
    fn release_shared_caches(&self) {
        self.flush_ubo_dirty();
        self.shared_caches.borrow_mut().take();
    }

    /// Runs `f` with the shared caches, locking them unless they still are. `f`
    /// must not call anything on `self` that needs them as well.
    #[inline]
    fn with_shared_caches<T>(&self, f: impl FnOnce(&mut SharedCacheGuards<'a, R>) -> T) -> T {
        let mut sc_opt = self.shared_caches.borrow_mut();
        let sc = sc_opt.get_or_insert_with(|| SharedCacheGuards::lock(self.channel));
        sc.drain_if_pending();
        f(sc)
    }

    fn with_threed_and_deps<F, T>(&self, f: F) -> T
    where
        F: FnOnce(&mut ThreeDClass<R>, &mut StateUpdaterDeps<'_, R>) -> T,
    {
        let mut gfx = self.gfx.borrow_mut();
        let GraphicsGuards {
            threed,
            buffer_manager,
            texture_manager,
            texture_pool_cache,
            sampler_pool_cache,
        } = &mut *gfx;
        let mut sc_opt = self.shared_caches.borrow_mut();
        let sc = sc_opt.get_or_insert_with(|| SharedCacheGuards::lock(self.channel));
        sc.drain_if_pending();
        let mut deps = StateUpdaterDeps {
            context: &self.channel.context,
            memory_manager: &self.channel.memory_manager,
            physical_memory: &self.channel.physical_memory,
            buffer_manager,
            buffer_cache: &mut sc.buffer_cache,
            texture_manager,
            texture_cache: &mut sc.texture_cache,
            texture_pool_cache,
            sampler_pool_cache,
            shader_cache: &mut sc.shader_cache,
            support_buffer_updater: &mut sc.support_buffer_updater,
            guest_writes: &self.channel.guest_writes,
        };
        let out = f(threed, &mut deps);
        if threed.has_deferred_draws() {
            self.has_deferred_draws.set(true);
        }
        self.has_pending_ubo_dirty
            .set(threed.has_pending_ubo_dirty());
        out
    }

    fn with_deps<F, T>(&self, f: F) -> T
    where
        F: FnOnce(&mut StateUpdaterDeps<'_, R>) -> T,
    {
        let mut gfx_guard = self.gfx.borrow_mut();
        let gfx = &mut *gfx_guard;
        let mut sc_opt = self.shared_caches.borrow_mut();
        let sc = sc_opt.get_or_insert_with(|| SharedCacheGuards::lock(self.channel));
        sc.drain_if_pending();
        let mut deps = StateUpdaterDeps {
            context: &self.channel.context,
            memory_manager: &self.channel.memory_manager,
            physical_memory: &self.channel.physical_memory,
            buffer_manager: &mut gfx.buffer_manager,
            buffer_cache: &mut sc.buffer_cache,
            texture_manager: &mut gfx.texture_manager,
            texture_cache: &mut sc.texture_cache,
            texture_pool_cache: &mut gfx.texture_pool_cache,
            sampler_pool_cache: &mut gfx.sampler_pool_cache,
            shader_cache: &mut sc.shader_cache,
            support_buffer_updater: &mut sc.support_buffer_updater,
            guest_writes: &self.channel.guest_writes,
        };
        f(&mut deps)
    }

    /// Runs a compute `dispatch`: after the 3D draws and UBO updates that are still
    /// pending, and with 3D shaders being bound again before the next draw.
    fn dispatch_compute<F>(&self, dispatch: F)
    where
        F: FnOnce(&mut ComputeClass<R>, &mut StateUpdaterDeps<'_, R>),
    {
        self.perform_deferred_draws();
        self.flush_ubo_dirty();
        let mut compute = self.compute.borrow_mut();
        let mut gfx_guard = self.gfx.borrow_mut();
        let gfx = &mut *gfx_guard;
        {
            let mut sc_opt = self.shared_caches.borrow_mut();
            let sc = sc_opt.get_or_insert_with(|| SharedCacheGuards::lock(self.channel));
            sc.drain_if_pending();
            let mut deps = StateUpdaterDeps {
                context: &self.channel.context,
                memory_manager: &self.channel.memory_manager,
                physical_memory: &self.channel.physical_memory,
                buffer_manager: &mut gfx.buffer_manager,
                buffer_cache: &mut sc.buffer_cache,
                texture_manager: &mut gfx.texture_manager,
                texture_cache: &mut sc.texture_cache,
                texture_pool_cache: &mut gfx.texture_pool_cache,
                sampler_pool_cache: &mut gfx.sampler_pool_cache,
                shader_cache: &mut sc.shader_cache,
                support_buffer_updater: &mut sc.support_buffer_updater,
                guest_writes: &self.channel.guest_writes,
            };
            deps.check_excluded_bl_ranges();
            dispatch(&mut compute, &mut deps);
        }
        gfx.threed.notify_compute_dispatch();
    }

    fn dispatch_compute_action(&self, action: ComputeClassAction) {
        match action {
            ComputeClassAction::SendSignalingPcasB => {
                self.dispatch_compute(ComputeClass::dispatch_compute);
            }
            ComputeClassAction::SendSignalingPcas2B(act) => {
                self.dispatch_compute(|compute, deps| {
                    compute.dispatch_pcas2(act, deps);
                });
            }
            ComputeClassAction::DispatchInlineQmd => {
                self.dispatch_compute(ComputeClass::dispatch_inline_qmd);
            }
            ComputeClassAction::ReportAmpereSemaphore(arg) => {
                self.flush_ubo_dirty();
                let compute = self.compute.borrow();
                self.with_deps(|deps| {
                    compute.report_ampere_semaphore(arg, deps);
                });
            }
            ComputeClassAction::ReportLegacySemaphore(arg) => {
                self.flush_ubo_dirty();
                let compute = self.compute.borrow();
                self.with_deps(|deps| {
                    compute.report_legacy_semaphore(arg, deps);
                });
            }
            ComputeClassAction::None => {}
        }
    }

    fn write_subchannel1_batch(
        &self,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
    ) {
        let mut compute = Some(self.compute.borrow_mut());
        if !self.trace && !non_incrementing && !increment_once {
            if let Some(action) = compute
                .as_mut()
                .and_then(|c| c.try_write_inline_qmd_slice(start_method * 4, data))
            {
                drop(compute);
                if !matches!(action, ComputeClassAction::None) {
                    self.dispatch_compute_action(action);
                }
                return;
            }
        }
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        for &argument in data {
            let byte_offset = method * 4;
            if self.trace {
                eprintln!("[gpu-method] sub=1 offset={byte_offset:#x} arg={argument:#x}");
            }
            let is_inline_data = byte_offset
                == crate::engine::inline_to_memory::inline_to_memory_class::offsets::LOAD_INLINE_DATA;
            if is_inline_data {
                compute = None;
                self.flush_ubo_dirty();
            }
            let guard = compute.get_or_insert_with(|| self.compute.borrow_mut());
            let action = if is_inline_data {
                self.channel
                    .context
                    .note_guest_barrier(GuestBarrier::EngineSwitch);
                self.with_shared_caches(|sc| {
                    guard.write_with_caches(
                        byte_offset,
                        argument,
                        &mut sc.buffer_cache,
                        &mut sc.texture_cache,
                    )
                })
            } else {
                guard.write(byte_offset, argument)
            };
            if !matches!(action, ComputeClassAction::None) {
                compute = None;
                self.dispatch_compute_action(action);
            }
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
    }

    fn write_subchannel2_batch(
        &self,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
    ) {
        let mut i2m = Some(self.i2m.borrow_mut());
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        for &argument in data {
            let byte_offset = method * 4;
            if self.trace {
                eprintln!("[gpu-method] sub=2 offset={byte_offset:#x} arg={argument:#x}");
            }
            let is_inline_data = byte_offset
                == crate::engine::inline_to_memory::inline_to_memory_class::offsets::LOAD_INLINE_DATA;
            if is_inline_data {
                i2m = None;
                self.flush_ubo_dirty();
                self.channel
                    .context
                    .note_guest_barrier(GuestBarrier::EngineSwitch);
                let guard = i2m.get_or_insert_with(|| self.i2m.borrow_mut());
                self.with_shared_caches(|sc| {
                    guard.write_with_caches(
                        byte_offset,
                        argument,
                        &mut sc.buffer_cache,
                        &mut sc.texture_cache,
                    );
                });
            } else {
                i2m.get_or_insert_with(|| self.i2m.borrow_mut())
                    .write(byte_offset, argument);
            }
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
    }

    fn write_subchannel3_batch(
        &self,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
    ) {
        let mut twod = Some(self.twod.borrow_mut());
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        for &argument in data {
            let byte_offset = method * 4;
            if self.trace {
                eprintln!("[gpu-method] sub=3 offset={byte_offset:#x} arg={argument:#x}");
            }
            if byte_offset == TWOD_LAUNCH_OFFSET {
                twod = None;
                self.flush_ubo_dirty();
                let guard = twod.get_or_insert_with(|| self.twod.borrow_mut());
                self.with_shared_caches(|sc| {
                    launch_twod_blit(
                        self.channel,
                        guard,
                        argument,
                        &mut sc.buffer_cache,
                        &mut sc.texture_cache,
                    );
                });
            } else {
                twod.get_or_insert_with(|| self.twod.borrow_mut())
                    .write_initial_register(byte_offset, argument);
            }
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
    }

    fn write_subchannel4_batch(
        &self,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
    ) {
        let mut dma = Some(self.dma.borrow_mut());
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        for &argument in data {
            let byte_offset = method * 4;
            if self.trace {
                eprintln!("[gpu-method] sub=4 offset={byte_offset:#x} arg={argument:#x}");
            }
            if byte_offset == crate::engine::dma::dma_class::LAUNCH_DMA_OFFSET
                && DmaClass::<R>::has_data_transfer(argument)
            {
                dma = None;
                self.perform_deferred_draws();
                self.refresh_modified_textures();
                self.flush_ubo_dirty();
                self.channel
                    .context
                    .note_guest_barrier(GuestBarrier::EngineSwitch);
                let guard = dma.get_or_insert_with(|| self.dma.borrow_mut());
                self.with_shared_caches(|sc| {
                    guard.write_with_caches(
                        byte_offset,
                        argument,
                        &mut sc.buffer_cache,
                        &mut sc.texture_cache,
                    );
                });
            } else {
                dma.get_or_insert_with(|| self.dma.borrow_mut())
                    .write(byte_offset, argument);
            }
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
    }

    /// Installs the grid of an indirect dispatch, which `args` has the last two
    /// of three words of (see [`Mme2SharedState::set_indirect_grid`]).
    ///
    /// [`Mme2SharedState::set_indirect_grid`]: crate::engine::mme::Mme2SharedState::set_indirect_grid
    fn set_compute_indirect_grid_args(
        &self,
        arg0: i32,
        arg0_va: u64,
        args: &mut crate::engine::mme::macro_hle::MacroArgs<'_>,
        shared: &mut crate::engine::mme::Mme2SharedState,
    ) {
        self.flush_ubo_dirty();
        let gy = args.pop_fifo_word().unwrap_or_default();
        let gz = args.pop_fifo_word().unwrap_or_default();
        let contiguous = arg0_va != u64::MAX
            && gy.gpu_va == arg0_va.wrapping_add(4)
            && gz.gpu_va == arg0_va.wrapping_add(8);
        let use_buf = contiguous
            && self.with_shared_caches(|sc| {
                is_indirect_grid_modified(&self.channel.memory_manager, &sc.buffer_cache, arg0_va)
            });
        shared.set_indirect_grid(
            use_buf.then_some(arg0_va),
            [arg0 as u32, gy.word as u32, gz.word as u32],
        );
    }

    /// Installs the grid of an indirect dispatch from a queued `VecDeque`.
    fn set_compute_indirect_grid(
        &self,
        arg0: i32,
        arg0_va: u64,
        fifo: &mut std::collections::VecDeque<crate::engine::mme::FifoWord>,
        shared: &mut crate::engine::mme::Mme2SharedState,
    ) {
        let mut args = crate::engine::mme::macro_hle::MacroArgs::from_fifo(fifo);
        self.set_compute_indirect_grid_args(arg0, arg0_va, &mut args, shared);
    }

    /// Executes a non-HLE subchannel-0 macro via [`LazyThreedMacroTarget`],
    /// passing any already-locked shared caches without locking them eagerly
    /// when `self.shared_caches` is `None`.
    #[inline(never)]
    fn with_lazy_threed_macro_target<F>(&self, f: F)
    where
        F: FnOnce(&mut LazyThreedMacroTarget<'_, R>),
    {
        self.flush_ubo_dirty();
        let mut gfx = self.gfx.borrow_mut();
        let GraphicsGuards {
            threed,
            buffer_manager,
            texture_manager,
            texture_pool_cache,
            sampler_pool_cache,
        } = &mut *gfx;
        let mut sc_opt = self.shared_caches.borrow_mut();
        let shared = sc_opt.as_mut().map(|sc| {
            (
                &mut *sc.buffer_cache,
                &mut *sc.texture_cache,
                &mut *sc.shader_cache,
                &mut *sc.support_buffer_updater,
            )
        });
        let mut target = LazyThreedMacroTarget {
            channel: self.channel,
            threed,
            buffer_manager,
            texture_manager,
            texture_pool_cache,
            sampler_pool_cache,
            shared,
        };
        f(&mut target);
        if target.threed.has_deferred_draws() {
            self.has_deferred_draws.set(true);
        }
        self.has_pending_ubo_dirty
            .set(target.threed.has_pending_ubo_dirty());
    }

    /// Dispatches a matched subchannel-0 HLE macro across tiered lock scopes:
    /// Tier 0 (pure DRAM / early exit), Tier 1 (`ThreeDClass`-only), Tier 2
    /// (`ThreeDClass` + lazy `PacketFastDeps` for UBO/shader binds), and Tier 3
    /// (full `StateUpdaterDeps` for draws/clears).
    fn execute_sub0_hle_args(
        &self,
        hle_fn: crate::engine::mme::MacroHleFunctionName,
        arg0: i32,
        arg0_va: u64,
        args: &mut crate::engine::mme::macro_hle::MacroArgs<'_>,
        shared: &mut crate::engine::mme::Mme2SharedState,
    ) {
        struct OuterHleDiagGuard(
            crate::engine::mme::MacroHleFunctionName,
            Option<std::time::Instant>,
        );
        impl Drop for OuterHleDiagGuard {
            #[inline]
            fn drop(&mut self) {
                if let Some(t0) = self.1 {
                    crate::engine::gpfifo::gpfifo_processor::sub0_diag::record_outer_sub0_hle(
                        self.0,
                        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
        }
        let _diag_guard = OuterHleDiagGuard(
            hle_fn,
            crate::engine::gpfifo::gpfifo_processor::sub0_diag::enabled()
                .then(std::time::Instant::now),
        );
        if crate::engine::mme::macro_hle::try_execute_dram_only_args(hle_fn, arg0, args, shared) {
            return;
        }
        if hle_fn == crate::engine::mme::MacroHleFunctionName::SetComputeIndirectGrid {
            self.set_compute_indirect_grid_args(arg0, arg0_va, args, shared);
            return;
        }
        let mut gfx = self.gfx.borrow_mut();
        let GraphicsGuards {
            threed,
            buffer_manager,
            texture_manager,
            texture_pool_cache,
            sampler_pool_cache,
        } = &mut *gfx;
        if crate::engine::mme::macro_hle::try_execute_threed_only_args(
            hle_fn, arg0, args, threed, shared,
        ) {
            return;
        }
        let mut fast_deps = LazyPacketDeps::new(
            self,
            buffer_manager,
            texture_manager,
            texture_pool_cache,
            sampler_pool_cache,
        );
        if crate::engine::mme::macro_hle::try_execute_ubo_bind_args(
            hle_fn,
            arg0,
            args,
            threed,
            shared,
            &mut fast_deps,
        ) {
            self.has_pending_ubo_dirty
                .set(threed.has_pending_ubo_dirty());
            return;
        }
        crate::engine::mme::macro_hle::execute_with_mme2_args(
            hle_fn,
            crate::engine::mme::FifoWord::new(arg0_va, arg0),
            args,
            threed,
            &mut fast_deps.all(),
            shared,
        );
        if threed.has_deferred_draws() {
            self.has_deferred_draws.set(true);
        }
        self.has_pending_ubo_dirty
            .set(threed.has_pending_ubo_dirty());
    }
}

impl<R: Renderer + 'static> ProcessorContext for LockedChannelContext<'_, R>
where
    R::Program: 'static,
{
    fn memory_manager(&self) -> &MemoryManager {
        &self.channel.memory_manager
    }

    fn get_timestamp(&self) -> u64 {
        self.channel.context.get_timestamp()
    }

    fn capabilities(&self) -> &Capabilities {
        self.channel.context.capabilities()
    }

    fn enable_macro_hle(&self) -> bool {
        self.channel.context.config().enable_macro_hle
    }

    fn synchronization(&self) -> &SynchronizationManager {
        // Release shared caches before potential blocking `wait_on_syncpoint`.
        self.release_shared_caches();
        self.channel.context.synchronization()
    }

    fn create_host_sync_if_needed(&self, flags: HostSyncFlags) {
        self.release_shared_caches();
        self.channel.context.create_host_sync_if_needed(flags);
    }

    fn advance_sequence(&self) {
        self.flush_ubo_dirty();
        self.channel.context.note_guest_barrier(GuestBarrier::Sync);
        self.channel
            .guest_writes
            .advance_sequence(&self.channel.context);
    }

    fn pipeline_barrier(&self) {
        self.channel
            .context
            .note_guest_barrier(GuestBarrier::WaitForIdle);
        let pipeline = self.channel.context.renderer().pipeline();
        pipeline.barrier();
        pipeline.invalidate_shader_data_cache();
    }

    fn pipeline_command_buffer_barrier(&self) {
        self.channel
            .context
            .note_guest_barrier(GuestBarrier::WaitForIdle);
        self.channel
            .context
            .renderer()
            .pipeline()
            .command_buffer_barrier();
    }

    fn refresh_modified_textures(&self) {
        self.gfx
            .borrow_mut()
            .texture_manager
            .refresh_modified_textures();
    }

    fn set_flush_skips(&self, count: i32) {
        self.channel.channel.device().set_flush_skips(count);
    }

    fn note_cpu_sync(&self) {
        self.flush_ubo_dirty();
        self.channel.context.note_guest_barrier(GuestBarrier::Sync);
        self.channel.guest_writes.invalidate();
        self.channel.context.bump_guest_cpu_write_gen();
        self.channel.context.advance_sequence();
    }

    fn note_syncpoint_wait(&self, id: u32) {
        self.flush_ubo_dirty();
        self.channel.note_syncpoint_wait(id);
    }

    fn increment_syncpoint(&self, id: u32) {
        // Runs the callbacks of whoever waits for it.
        self.release_shared_caches();
        self.channel.increment_syncpoint(id);
    }

    fn note_semaphore_release(&self, gpu_va: u64, payload: Option<u64>) {
        self.flush_ubo_dirty();
        self.channel.note_semaphore_release(gpu_va, payload);
    }

    fn note_semaphore_acquire(&self, gpu_va: u64, payload: u32) {
        self.flush_ubo_dirty();
        self.channel.note_semaphore_acquire(gpu_va, payload);
    }

    fn wake_on_syncpoint(&self, id: u32, threshold: u32) -> Option<u64> {
        self.channel.wake_on_syncpoint(id, threshold)
    }

    #[inline]
    fn write_subchannel0_packets(
        &self,
        words: &[i32],
        fifo_class: &mut GPFifoClass,
    ) -> PacketBurst {
        self.write_subchannel0_packets_with_va(u64::MAX, words, fifo_class, true)
    }

    #[inline]
    fn write_subchannel0_packets_with_va(
        &self,
        base_gpu_va: u64,
        words: &[i32],
        fifo_class: &mut GPFifoClass,
        allow_inline_macros: bool,
    ) -> PacketBurst {
        if self.trace {
            // Keep every method visible to `RYUJINX_GPU_METHOD_TRACE`.
            return PacketBurst::default();
        }
        let Some(&first) = words.first() else {
            return PacketBurst::default();
        };
        if !ThreeDClass::<R>::can_start_packet_burst(first)
            && !ThreeDClass::<R>::can_start_inline_fifo_burst(first, fifo_class)
            && (!allow_inline_macros
                || !ThreeDClass::<R>::can_start_inline_macro_burst(words, fifo_class))
        {
            return PacketBurst::default();
        }
        let t0 = self.prof.then(std::time::Instant::now);
        let mut ubo_ns = 0u64;
        let burst = {
            let mut gfx = self.gfx.borrow_mut();
            let GraphicsGuards {
                threed,
                buffer_manager,
                texture_manager,
                texture_pool_cache,
                sampler_pool_cache,
            } = &mut *gfx;
            let mut fast_deps = LazyPacketDeps::new(
                self,
                buffer_manager,
                texture_manager,
                texture_pool_cache,
                sampler_pool_cache,
            );
            let burst = threed.write_packets_with_deps_va(
                base_gpu_va,
                words,
                &mut fast_deps,
                Some(fifo_class),
                allow_inline_macros,
                self.prof.then_some(&mut ubo_ns),
            );
            if threed.has_deferred_draws() {
                self.has_deferred_draws.set(true);
            }
            self.has_pending_ubo_dirty
                .set(threed.has_pending_ubo_dirty());
            burst
        };
        if burst.consumed != 0 {
            if let Some(t) = t0 {
                let total_ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
                if ubo_ns != 0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_ubo(ubo_ns);
                }
                ryujinx_common::performance_counter::perf_prof::record_gpu_sub0(
                    total_ns.saturating_sub(ubo_ns),
                );
            }
        }
        burst
    }

    #[inline]
    fn write_subchannel0_packets_with_feed(
        &self,
        start_idx: usize,
        fifo_class: &mut GPFifoClass,
        allow_inline_macros: bool,
        feed: &mut dyn FifoEntryFeed,
    ) -> MultiEntryBurst {
        if self.trace {
            return MultiEntryBurst {
                consumed: start_idx,
                released: false,
                advanced_entries: 0,
            };
        }
        let can_start = {
            let (_, words) = feed.current_words();
            let tail = &words[start_idx..];
            match tail.first() {
                Some(&first) => {
                    ThreeDClass::<R>::can_start_packet_burst(first)
                        || ThreeDClass::<R>::can_start_inline_fifo_burst(first, fifo_class)
                        || (allow_inline_macros
                            && (ThreeDClass::<R>::can_start_inline_macro_burst(tail, fifo_class)
                                || ThreeDClass::<R>::can_start_split_macro_burst(tail, fifo_class)))
                }
                None => false,
            }
        };
        if !can_start {
            return MultiEntryBurst {
                consumed: start_idx,
                released: false,
                advanced_entries: 0,
            };
        }
        let t0 = self.prof.then(std::time::Instant::now);
        let mut ubo_ns = 0u64;
        let burst = {
            let mut gfx = self.gfx.borrow_mut();
            let GraphicsGuards {
                threed,
                buffer_manager,
                texture_manager,
                texture_pool_cache,
                sampler_pool_cache,
            } = &mut *gfx;
            let mut fast_deps = LazyPacketDeps::new(
                self,
                buffer_manager,
                texture_manager,
                texture_pool_cache,
                sampler_pool_cache,
            );
            let burst = threed.write_packets_with_deps_feed(
                start_idx,
                &mut fast_deps,
                Some(fifo_class),
                allow_inline_macros,
                self.prof.then_some(&mut ubo_ns),
                feed,
            );
            if threed.has_deferred_draws() {
                self.has_deferred_draws.set(true);
            }
            self.has_pending_ubo_dirty
                .set(threed.has_pending_ubo_dirty());
            burst
        };
        if burst.advanced_entries != 0 || burst.consumed != start_idx {
            if let Some(t) = t0 {
                let total_ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
                if ubo_ns != 0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_ubo(ubo_ns);
                }
                ryujinx_common::performance_counter::perf_prof::record_gpu_sub0(
                    total_ns.saturating_sub(ubo_ns),
                );
            }
        }
        burst
    }

    fn write_subchannel0_batch(
        &self,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
        fifo_class: &mut GPFifoClass,
    ) {
        let t0 = self.prof.then(std::time::Instant::now);
        let mut gfx = self.gfx.borrow_mut();
        let trace = self.trace;
        if !trace
            && !non_incrementing
            && !increment_once
            && start_method >= 0
            && gfx
                .threed
                .try_write_plain_increasing_batch(start_method as usize, data)
        {
            drop(gfx);
            if let Some(t) = t0 {
                ryujinx_common::performance_counter::perf_prof::record_gpu_sub0(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
            return;
        }
        let GraphicsGuards {
            threed,
            buffer_manager,
            texture_manager,
            texture_pool_cache,
            sampler_pool_cache,
        } = &mut *gfx;
        let mut fast_deps = LazyPacketDeps::new(
            self,
            buffer_manager,
            texture_manager,
            texture_pool_cache,
            sampler_pool_cache,
        );
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        for &argument in data {
            let byte_offset = method * 4;
            if trace {
                eprintln!("[gpu-method] sub=0 offset={byte_offset:#x} arg={argument:#x}");
            }
            if ThreeDClass::<R>::offset_needs_full_deps(byte_offset)
                || !threed.try_write_fast_with_deps(byte_offset, argument, &mut fast_deps)
            {
                let mut deps = fast_deps.all();
                threed.write_full_deps(byte_offset, argument, Some(fifo_class), &mut deps);
            }
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
        if threed.has_deferred_draws() {
            self.has_deferred_draws.set(true);
        }
        self.has_pending_ubo_dirty
            .set(threed.has_pending_ubo_dirty());
        drop(fast_deps);
        drop(gfx);
        if let Some(t) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_sub0(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    fn write_subchannel_batch(
        &self,
        subchannel: i32,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
        fifo_class: &mut GPFifoClass,
    ) {
        if data.is_empty() {
            return;
        }
        if subchannel == 0 {
            self.write_subchannel0_batch(
                start_method,
                non_incrementing,
                increment_once,
                data,
                fifo_class,
            );
            return;
        }
        let t0 = self.prof.then(std::time::Instant::now);
        match subchannel {
            1 => {
                self.write_subchannel1_batch(start_method, non_incrementing, increment_once, data);
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub1(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            2 => {
                self.write_subchannel2_batch(start_method, non_incrementing, increment_once, data);
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub2(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            3 => {
                self.write_subchannel3_batch(start_method, non_incrementing, increment_once, data);
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub3(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            4 => {
                self.write_subchannel4_batch(start_method, non_incrementing, increment_once, data);
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub4(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn write_subchannel(
        &self,
        subchannel: i32,
        byte_offset: i32,
        argument: i32,
        fifo_class: &mut GPFifoClass,
    ) {
        if self.trace {
            eprintln!("[gpu-method] sub={subchannel} offset={byte_offset:#x} arg={argument:#x}");
        }
        match subchannel {
            0 => {
                let t0 = self.prof.then(std::time::Instant::now);
                if ThreeDClass::<R>::offset_needs_full_deps(byte_offset) {
                    self.with_threed_and_deps(|td, deps| {
                        td.write_full_deps(byte_offset, argument, Some(fifo_class), deps);
                    });
                } else {
                    let mut gfx = self.gfx.borrow_mut();
                    let GraphicsGuards {
                        threed,
                        buffer_manager,
                        texture_manager,
                        texture_pool_cache,
                        sampler_pool_cache,
                    } = &mut *gfx;
                    let mut fast_deps = LazyPacketDeps::new(
                        self,
                        buffer_manager,
                        texture_manager,
                        texture_pool_cache,
                        sampler_pool_cache,
                    );
                    let handled =
                        threed.try_write_fast_with_deps(byte_offset, argument, &mut fast_deps);
                    debug_assert!(handled);
                    self.has_pending_ubo_dirty
                        .set(threed.has_pending_ubo_dirty());
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub0(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            1 => {
                let t0 = self.prof.then(std::time::Instant::now);
                let is_inline_data = byte_offset
                    == crate::engine::inline_to_memory::inline_to_memory_class::offsets::LOAD_INLINE_DATA;
                if is_inline_data {
                    self.flush_ubo_dirty();
                }
                let mut compute = self.compute.borrow_mut();
                let action = if is_inline_data {
                    self.channel
                        .context
                        .note_guest_barrier(GuestBarrier::EngineSwitch);
                    self.with_shared_caches(|sc| {
                        compute.write_with_caches(
                            byte_offset,
                            argument,
                            &mut sc.buffer_cache,
                            &mut sc.texture_cache,
                        )
                    })
                } else {
                    compute.write(byte_offset, argument)
                };
                drop(compute);
                self.dispatch_compute_action(action);
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub1(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            2 => {
                let t0 = self.prof.then(std::time::Instant::now);
                let is_inline_data = byte_offset
                    == crate::engine::inline_to_memory::inline_to_memory_class::offsets::LOAD_INLINE_DATA;
                if is_inline_data {
                    self.flush_ubo_dirty();
                }
                let mut i2m = self.i2m.borrow_mut();
                if is_inline_data {
                    self.channel
                        .context
                        .note_guest_barrier(GuestBarrier::EngineSwitch);
                    self.with_shared_caches(|sc| {
                        i2m.write_with_caches(
                            byte_offset,
                            argument,
                            &mut sc.buffer_cache,
                            &mut sc.texture_cache,
                        );
                    });
                } else {
                    i2m.write(byte_offset, argument);
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub2(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            3 => {
                let t0 = self.prof.then(std::time::Instant::now);
                if byte_offset == TWOD_LAUNCH_OFFSET {
                    self.flush_ubo_dirty();
                }
                let mut twod = self.twod.borrow_mut();
                if byte_offset == TWOD_LAUNCH_OFFSET {
                    self.with_shared_caches(|sc| {
                        launch_twod_blit(
                            self.channel,
                            &mut twod,
                            argument,
                            &mut sc.buffer_cache,
                            &mut sc.texture_cache,
                        );
                    });
                } else {
                    twod.write_initial_register(byte_offset, argument);
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub3(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            4 => {
                let t0 = self.prof.then(std::time::Instant::now);
                if byte_offset == crate::engine::dma::dma_class::LAUNCH_DMA_OFFSET
                    && DmaClass::<R>::has_data_transfer(argument)
                {
                    self.perform_deferred_draws();
                    self.refresh_modified_textures();
                    self.flush_ubo_dirty();
                    self.channel
                        .context
                        .note_guest_barrier(GuestBarrier::EngineSwitch);
                    let mut dma = self.dma.borrow_mut();
                    self.with_shared_caches(|sc| {
                        dma.write_with_caches(
                            byte_offset,
                            argument,
                            &mut sc.buffer_cache,
                            &mut sc.texture_cache,
                        );
                    });
                } else {
                    // No more than a register write, or a semaphore release.
                    self.dma.borrow_mut().write(byte_offset, argument);
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub4(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            _ => {}
        }
    }

    fn load_inline_data(&self, subchannel: i32, data: &[i32]) {
        self.flush_ubo_dirty();
        if subchannel != 0 {
            self.channel
                .context
                .note_guest_barrier(GuestBarrier::EngineSwitch);
        }
        self.with_shared_caches(|sc| {
            let (bc, tc) = (&mut sc.buffer_cache, &mut sc.texture_cache);
            match subchannel {
                0 => self
                    .gfx
                    .borrow_mut()
                    .threed
                    .load_inline_data_with_caches(data, bc, tc),
                1 => self
                    .compute
                    .borrow_mut()
                    .load_inline_data_with_caches(data, bc, tc),
                _ => self
                    .i2m
                    .borrow_mut()
                    .load_inline_data_with_caches(data, bc, tc),
            }
        });
    }

    fn constant_buffer_update(&self, data: &[i32]) {
        let t0 = self.prof.then(std::time::Instant::now);
        let mut gfx = self.gfx.borrow_mut();
        self.with_shared_caches(|sc| {
            gfx.threed.constant_buffer_update_bulk(
                data,
                &self.channel.memory_manager,
                &mut sc.buffer_cache,
            );
        });
        self.has_pending_ubo_dirty
            .set(gfx.threed.has_pending_ubo_dirty());
        if let Some(t) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_ubo(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    #[inline]
    fn flush_ubo_dirty(&self) {
        if !self.has_pending_ubo_dirty.get() {
            return;
        }
        self.has_pending_ubo_dirty.set(false);
        let mut gfx = self.gfx.borrow_mut();
        if !gfx.threed.has_pending_ubo_dirty() {
            return;
        }
        let t0 = self.prof.then(std::time::Instant::now);
        self.with_shared_caches(|sc| {
            gfx.threed
                .flush_ubo_dirty(&self.channel.memory_manager, &mut sc.buffer_cache);
        });
        if let Some(t) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_ubo(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    #[inline]
    fn end_command_buffer(&self) {
        if !self.defer_ubo_flush {
            self.flush_ubo_dirty();
        }
    }

    #[inline]
    fn perform_deferred_draws(&self) {
        if !self.has_deferred_draws.get() {
            return;
        }
        self.has_deferred_draws.set(false);
        self.with_threed_and_deps(|td, deps| {
            if td.has_deferred_draws() {
                td.perform_deferred_draws(deps);
            }
        });
    }

    fn set_shadow_ram_control(&self, control: i32) {
        self.gfx.borrow_mut().threed.set_shadow_ram_control(control);
    }

    fn set_ampere_mode(&self, enabled: bool) {
        self.channel.context.set_ampere_mode(enabled);
        self.gfx.borrow_mut().threed.set_ampere_mode(enabled);
    }

    fn force_all_dirty(&self) {
        let mut gfx = self.gfx.borrow_mut();
        gfx.threed.force_state_dirty();
        gfx.buffer_manager.rebind();
        gfx.texture_manager.rebind();
    }

    fn execute_pending_sub0_macro_and_continue(
        &self,
        macro_index: usize,
        rest_va: u64,
        rest_args: &[i32],
        tail_gpu_va: u64,
        tail_words: &[i32],
        fifo_class: &mut GPFifoClass,
        allow_inline_macros: bool,
    ) -> PacketBurst {
        if self.trace || !fifo_class.is_pending_fast_sub0_hle(macro_index) {
            self.execute_macro_slice(0, macro_index, rest_va, rest_args, fifo_class);
            self.perform_deferred_draws();
            return PacketBurst::default();
        }
        let t0 = self.prof.then(std::time::Instant::now);
        let mut ubo_ns = 0u64;
        let mut macro_ns = 0u64;
        let burst = {
            let mut gfx = self.gfx.borrow_mut();
            let GraphicsGuards {
                threed,
                buffer_manager,
                texture_manager,
                texture_pool_cache,
                sampler_pool_cache,
            } = &mut *gfx;
            let mut fast_deps = LazyPacketDeps::new(
                self,
                buffer_manager,
                texture_manager,
                texture_pool_cache,
                sampler_pool_cache,
            );
            let shadow_mode = threed.shadow_ram_control();
            let mut local_dirty = 0u64;
            let handled = fifo_class.execute_pending_hle_slice_with_mme2(
                macro_index,
                rest_va,
                rest_args,
                |hle_fn, arg0, arg0_va, args, shared| {
                    let ok = crate::engine::mme::macro_hle::try_execute_inline_sub0_hle(
                        hle_fn,
                        crate::engine::mme::FifoWord::new(arg0_va, arg0),
                        args,
                        threed,
                        shared,
                        &mut fast_deps,
                        shadow_mode,
                        &mut local_dirty,
                    );
                    if !ok {
                        threed.flush_plain_dirty(core::mem::take(&mut local_dirty));
                        crate::engine::mme::macro_hle::execute_with_mme2_args(
                            hle_fn,
                            crate::engine::mme::FifoWord::new(arg0_va, arg0),
                            args,
                            threed,
                            &mut fast_deps.all(),
                            shared,
                        );
                    }
                },
            );
            debug_assert!(handled, "is_pending_fast_sub0_hle guarantees HLE execution");
            threed.flush_plain_dirty(local_dirty);
            if threed.has_deferred_draws() {
                threed.perform_deferred_draws(&mut fast_deps.all());
            }
            if let Some(t) = t0 {
                macro_ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
            }
            let burst = if let Some(&first) = tail_words.first() {
                if ThreeDClass::<R>::can_start_packet_burst(first)
                    || ThreeDClass::<R>::can_start_inline_fifo_burst(first, fifo_class)
                    || (allow_inline_macros
                        && ThreeDClass::<R>::can_start_inline_macro_burst(tail_words, fifo_class))
                {
                    threed.write_packets_with_deps_va(
                        tail_gpu_va,
                        tail_words,
                        &mut fast_deps,
                        Some(fifo_class),
                        allow_inline_macros,
                        self.prof.then_some(&mut ubo_ns),
                    )
                } else {
                    PacketBurst::default()
                }
            } else {
                PacketBurst::default()
            };
            if threed.has_deferred_draws() {
                self.has_deferred_draws.set(true);
            }
            self.has_pending_ubo_dirty
                .set(threed.has_pending_ubo_dirty());
            burst
        };
        if let Some(t) = t0 {
            let total_ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
            ryujinx_common::performance_counter::perf_prof::record_gpu_macro(macro_ns);
            if burst.consumed != 0 {
                if ubo_ns != 0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_ubo(ubo_ns);
                }
                ryujinx_common::performance_counter::perf_prof::record_gpu_sub0(
                    total_ns.saturating_sub(macro_ns).saturating_sub(ubo_ns),
                );
            }
        }
        burst
    }

    fn execute_macro_slice(
        &self,
        subchannel: i32,
        macro_index: usize,
        rest_va: u64,
        rest_args: &[i32],
        fifo_class: &mut GPFifoClass,
    ) {
        if subchannel == 1 {
            if self.trace {
                let snapshot = fifo_class.macro_snapshot(macro_index, 8);
                eprintln!("[gpu-macro] sub=1 index={macro_index:#x} snapshot={snapshot:x?}");
            }
            let t0 = self.prof.then(std::time::Instant::now);
            let handled = fifo_class.execute_pending_hle_slice_with_mme2(
                macro_index,
                rest_va,
                rest_args,
                |hle_fn, arg0, arg0_va, args, shared| {
                    if crate::engine::mme::macro_hle::try_execute_dram_only_args(
                        hle_fn, arg0, args, shared,
                    ) {
                        return;
                    }
                    if hle_fn == crate::engine::mme::MacroHleFunctionName::AmpereDispatchInlineQmd {
                        self.dispatch_compute(|compute, deps| {
                            compute.load_and_dispatch_inline_qmd_args(arg0, args, shared, deps);
                        });
                        shared.clear_indirect_grid();
                        return;
                    }
                    if hle_fn
                        == crate::engine::mme::MacroHleFunctionName::AmpereComputePatchAndScheduleQmd
                    {
                        self.dispatch_compute(|compute, deps| {
                            compute.patch_and_schedule_qmd_args(arg0, args, shared, deps);
                        });
                        shared.clear_indirect_grid();
                        return;
                    }
                    if hle_fn == crate::engine::mme::MacroHleFunctionName::SetComputeIndirectGrid {
                        self.set_compute_indirect_grid_args(arg0, arg0_va, args, shared);
                        return;
                    }
                    if hle_fn
                        == crate::engine::mme::MacroHleFunctionName::AmpereComputeUploadInlineUbo
                    {
                        self.flush_ubo_dirty();
                        self.channel
                            .context
                            .note_guest_barrier(GuestBarrier::EngineSwitch);
                        let mut compute = self.compute.borrow_mut();
                        self.with_shared_caches(|sc| {
                            let dst_va = compute.upload_inline_ubo_args(
                                arg0,
                                args,
                                shared,
                                &mut sc.buffer_cache,
                                &mut sc.texture_cache,
                            );
                            if let Some(grid_va) = shared.indirect_grid_gpu_va() {
                                if dst_va != 0 {
                                    sc.buffer_cache.copy_buffer_gpu_va(
                                        &self.channel.memory_manager,
                                        grid_va,
                                        dst_va.wrapping_add(4),
                                        12,
                                    );
                                }
                            }
                        });
                    }
                },
            );
            if handled {
                if let Some(t) = t0 {
                    let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    ryujinx_common::performance_counter::perf_prof::record_gpu_m_sub1(ns);
                    ryujinx_common::performance_counter::perf_prof::record_gpu_macro(ns);
                }
                return;
            }
            if !rest_args.is_empty() {
                fifo_class.mme_push_arguments(macro_index, rest_va, rest_args);
            }
            self.execute_macro(1, macro_index, fifo_class);
            return;
        }
        if subchannel != 0 {
            if !rest_args.is_empty() {
                fifo_class.mme_push_arguments(macro_index, rest_va, rest_args);
            }
            self.execute_macro(subchannel, macro_index, fifo_class);
            return;
        }
        if self.trace {
            let snapshot = fifo_class.macro_snapshot(macro_index, 8);
            eprintln!("[gpu-macro] sub=0 index={macro_index:#x} snapshot={snapshot:x?}");
        }
        let t0 = self.prof.then(std::time::Instant::now);
        if !fifo_class.execute_pending_hle_slice_with_mme2(
            macro_index,
            rest_va,
            rest_args,
            |hle_fn, arg0, arg0_va, args, shared| {
                self.execute_sub0_hle_args(hle_fn, arg0, arg0_va, args, shared);
            },
        ) {
            let diag_t0 = crate::engine::gpfifo::gpfifo_processor::sub0_diag::enabled()
                .then(std::time::Instant::now);
            self.with_lazy_threed_macro_target(|target| {
                fifo_class.call_mme_slice_with_context(
                    macro_index,
                    rest_va,
                    rest_args,
                    target,
                    Some(&self.channel.memory_manager),
                    Some(self.channel.context.synchronization()),
                );
            });
            if let Some(t) = diag_t0 {
                crate::engine::gpfifo::gpfifo_processor::sub0_diag::record_outer_non_hle(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
        }
        if let Some(t) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_macro(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    fn execute_macro(&self, subchannel: i32, macro_index: usize, fifo_class: &mut GPFifoClass) {
        if self.trace {
            let snapshot = fifo_class.macro_snapshot(macro_index, 8);
            eprintln!("[gpu-macro] sub={subchannel} index={macro_index:#x} snapshot={snapshot:x?}");
        }
        let t0 = self.prof.then(std::time::Instant::now);
        match subchannel {
            0 => {
                if !fifo_class.execute_pending_hle_with_mme2(
                    macro_index,
                    |hle_fn, arg0, arg0_va, fifo, shared| {
                        let mut args = crate::engine::mme::macro_hle::MacroArgs::from_fifo(fifo);
                        self.execute_sub0_hle_args(hle_fn, arg0, arg0_va, &mut args, shared);
                    },
                ) {
                    let diag_t0 = crate::engine::gpfifo::gpfifo_processor::sub0_diag::enabled()
                        .then(std::time::Instant::now);
                    self.with_lazy_threed_macro_target(|target| {
                        fifo_class.call_mme_with_context(
                            macro_index,
                            target,
                            Some(&self.channel.memory_manager),
                            Some(self.channel.context.synchronization()),
                        );
                    });
                    if let Some(t) = diag_t0 {
                        crate::engine::gpfifo::gpfifo_processor::sub0_diag::record_outer_non_hle(
                            u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                        );
                    }
                }
            }
            1 => {
                let handled = fifo_class.execute_pending_hle_with_mme2(
                    macro_index,
                    |hle_fn, arg0, arg0_va, fifo, shared| {
                        if crate::engine::mme::macro_hle::try_execute_dram_only(
                            hle_fn, arg0, fifo, shared,
                        ) {
                            return;
                        }
                        if hle_fn
                            == crate::engine::mme::MacroHleFunctionName::AmpereDispatchInlineQmd
                        {
                            self.dispatch_compute(|compute, deps| {
                                compute.load_and_dispatch_inline_qmd(arg0, fifo, shared, deps);
                            });
                            shared.clear_indirect_grid();
                            return;
                        }
                        if hle_fn
                            == crate::engine::mme::MacroHleFunctionName::AmpereComputePatchAndScheduleQmd
                        {
                            self.dispatch_compute(|compute, deps| {
                                compute.patch_and_schedule_qmd(arg0, fifo, shared, deps);
                            });
                            shared.clear_indirect_grid();
                            return;
                        }
                        if hle_fn == crate::engine::mme::MacroHleFunctionName::SetComputeIndirectGrid
                        {
                            self.set_compute_indirect_grid(arg0, arg0_va, fifo, shared);
                            return;
                        }
                        if hle_fn
                            == crate::engine::mme::MacroHleFunctionName::AmpereComputeUploadInlineUbo
                        {
                            self.flush_ubo_dirty();
                            self.channel
                                .context
                                .note_guest_barrier(GuestBarrier::EngineSwitch);
                            let mut compute = self.compute.borrow_mut();
                            self.with_shared_caches(|sc| {
                                let dst_va = compute.upload_inline_ubo(
                                    arg0,
                                    fifo,
                                    shared,
                                    &mut sc.buffer_cache,
                                    &mut sc.texture_cache,
                                );
                                if let Some(grid_va) = shared.indirect_grid_gpu_va() {
                                    if dst_va != 0 {
                                        sc.buffer_cache.copy_buffer_gpu_va(
                                            &self.channel.memory_manager,
                                            grid_va,
                                            dst_va.wrapping_add(4),
                                            12,
                                        );
                                    }
                                }
                            });
                        }
                    },
                );
                if !handled {
                    self.perform_deferred_draws();
                    self.flush_ubo_dirty();
                    let indirect_grid_gpu_va = fifo_class.mme2_shared().indirect_grid_gpu_va();
                    let is_indirect_ubo_macro = indirect_grid_gpu_va.is_some()
                        && fifo_class.is_ampere_compute_indirect_ubo_macro(macro_index);
                    let dispatched = {
                        let mut compute = self.compute.borrow_mut();
                        let mut gfx_guard = self.gfx.borrow_mut();
                        let gfx = &mut *gfx_guard;
                        let mut sc_opt = self.shared_caches.borrow_mut();
                        let sc =
                            sc_opt.get_or_insert_with(|| SharedCacheGuards::lock(self.channel));
                        sc.drain_if_pending();
                        let mut target = ComputeMacroTarget {
                            compute: &mut compute,
                            deps: StateUpdaterDeps {
                                context: &self.channel.context,
                                memory_manager: &self.channel.memory_manager,
                                physical_memory: &self.channel.physical_memory,
                                buffer_manager: &mut gfx.buffer_manager,
                                buffer_cache: &mut sc.buffer_cache,
                                texture_manager: &mut gfx.texture_manager,
                                texture_cache: &mut sc.texture_cache,
                                texture_pool_cache: &mut gfx.texture_pool_cache,
                                sampler_pool_cache: &mut gfx.sampler_pool_cache,
                                shader_cache: &mut sc.shader_cache,
                                support_buffer_updater: &mut sc.support_buffer_updater,
                                guest_writes: &self.channel.guest_writes,
                            },
                            dispatched: false,
                            indirect_grid_gpu_va,
                        };
                        fifo_class.call_mme_with_context(
                            macro_index,
                            &mut target,
                            Some(&self.channel.memory_manager),
                            Some(self.channel.context.synchronization()),
                        );
                        if is_indirect_ubo_macro {
                            if let Some(grid_va) = indirect_grid_gpu_va {
                                let (hi, lo) = (
                                    target.compute.read(0x0188) as u32,
                                    target.compute.read(0x018C) as u32,
                                );
                                let dst_va = ((u64::from(hi & 0x1_FFFF)) << 32) | u64::from(lo);
                                if dst_va != 0 {
                                    target.deps.buffer_cache.copy_buffer_gpu_va(
                                        target.deps.memory_manager,
                                        grid_va,
                                        dst_va.wrapping_add(4),
                                        12,
                                    );
                                }
                            }
                        }
                        target.dispatched
                    };
                    if dispatched {
                        fifo_class.mme2_shared_mut().clear_indirect_grid();
                        self.gfx.borrow_mut().threed.notify_compute_dispatch();
                    }
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_m_sub1(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            3 => {
                self.flush_ubo_dirty();
                let mut twod = self.twod.borrow_mut();
                self.with_shared_caches(|sc| {
                    let mut target = TwodMacroTarget {
                        channel: self.channel,
                        twod: &mut twod,
                        buffer_cache: &mut sc.buffer_cache,
                        texture_cache: &mut sc.texture_cache,
                    };
                    fifo_class.call_mme_with_context(
                        macro_index,
                        &mut target,
                        Some(&self.channel.memory_manager),
                        Some(self.channel.context.synchronization()),
                    );
                });
            }
            _ => {}
        }
        if let Some(t) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_macro(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// FifoProcessor
// ---------------------------------------------------------------------------

impl<R: Renderer + 'static> FifoSession for LockedChannelContext<'_, R>
where
    R::Program: 'static,
{
    fn process_yieldable(
        &self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        force_first_sem: bool,
    ) -> Option<usize> {
        if let Some(proc) = self.processor.borrow_mut().as_deref_mut() {
            proc.process_yieldable(base_gpu_va, command_buffer, self, force_first_sem)
        } else {
            self.channel.channel.process_command_buffer_yieldable(
                base_gpu_va,
                command_buffer,
                self,
                force_first_sem,
            )
        }
    }

    fn process_batch(&self, feed: &mut dyn FifoEntryFeed) {
        let mut on_sub = |submission| self.begin_submission(submission);
        let mut on_rel = || self.release_shared();
        let mut clean = |va: u64, byte_len: usize| self.try_is_clean_pushbuffer(va, byte_len);
        if let Some(proc) = self.processor.borrow_mut().as_deref_mut() {
            proc.process_batch_yieldable(feed, self, &mut on_sub, &mut on_rel, &mut clean);
        } else {
            self.channel
                .channel
                .processor_mut()
                .process_batch_yieldable(feed, self, &mut on_sub, &mut on_rel, &mut clean);
        }
    }

    fn begin_submission(&self, submission: SubmissionSerial) {
        self.flush_ubo_dirty();
        self.channel.guest_writes.begin_submission(submission);
        if self.channel.guest_writes.note_submission_begun(submission) {
            self.channel
                .context
                .note_guest_barrier(GuestBarrier::Submission);
            self.channel
                .guest_writes
                .advance_sequence(&self.channel.context);
        }
    }

    fn release_shared(&self) {
        self.release_shared_caches();
    }
}

impl<R: Renderer + 'static> FifoProcessor for ChannelProcessorContext<R>
where
    R::Program: 'static,
{
    fn memory_manager(&self) -> &MemoryManager {
        &self.memory_manager
    }

    fn force_all_dirty(&self) {
        // C# `GPFifoDevice.DispatchCalls` channel switch:
        // `entry.Processor.ForceAllDirty()`.
        self.channel.force_all_dirty(self);
    }

    fn process(&self, base_gpu_va: u64, command_buffer: &[i32]) {
        // C# `GPFifoDevice.DispatchCalls`:
        // `entry.Processor.Process(entry.EntryAddress, words)`.
        self.context.note_guest_barrier(GuestBarrier::Submission);
        self.guest_writes.invalidate();
        self.context.advance_sequence();
        let locked = LockedChannelContext::new_session(self);
        locked.process_typed(base_gpu_va, command_buffer);
    }

    fn process_yieldable(
        &self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        force_first_sem: bool,
    ) -> Option<usize> {
        FifoSession::process_yieldable(
            &LockedChannelContext::new_session(self),
            base_gpu_va,
            command_buffer,
            force_first_sem,
        )
    }

    fn with_session(&self, run: &mut dyn FnMut(&dyn FifoSession)) {
        run(&LockedChannelContext::new_session(self));
    }

    fn is_waiting_on_syncpoint(&self) -> bool {
        self.channel
            .processor()
            .is_waiting_on_syncpoint(self.context.synchronization())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::dma::dma_class_state::DmaClassState;
    use crate::engine::gpfifo::SecOp;
    use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
    use crate::engine::threed::threed_class_state::ThreedClassState;
    use crate::engine::types::GpuVa;
    use crate::graphics_config::GraphicsConfig;
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use crate::memory::{BufferStage, PhysicalMemory, PteKind};
    use crate::null_renderer::NullRenderer;
    use ryujinx_common::configuration::DirtyHacks;

    // -- Pushbuffer word builders (`CompressedMethod` encoding) --

    /// Builds a compressed-method header word:
    /// `(sec_op << 29) | (count << 16) | (subchannel << 13) | method`.
    fn method_header(sec_op: SecOp, subchannel: i32, method: i32, count: i32) -> i32 {
        (((sec_op as u32) << 29)
            | ((count as u32 & 0x1FFF) << 16)
            | ((subchannel as u32 & 0x7) << 13)
            | (method as u32 & 0xFFF)) as i32
    }

    fn inc_method(subchannel: i32, method: i32, count: i32) -> i32 {
        method_header(SecOp::IncMethod, subchannel, method, count)
    }

    fn non_inc_method(subchannel: i32, method: i32, count: i32) -> i32 {
        method_header(SecOp::NonIncMethod, subchannel, method, count)
    }

    /// Converts a state-struct byte offset to a FIFO method (word) offset.
    fn method_of(byte_offset: usize) -> i32 {
        i32::try_from(byte_offset / 4).expect("method offset fits i32")
    }

    /// Encodes a `GpEntry` for a pushbuffer at `va` with `word_count` words.
    fn gp_entry(va: u64, word_count: u32) -> u64 {
        assert_eq!(va & 3, 0, "pushbuffer must be word aligned");
        let entry0 = va & 0xFFFF_FFFF;
        let entry1 = ((va >> 32) & 0xFF) | (u64::from(word_count) << 10);
        entry0 | (entry1 << 32)
    }

    // -- Harness --

    /// GPU VA base of the identity-style mapping (VA = PA + `VA_BASE`).
    const VA_BASE: u64 = 0x10000;
    /// Size of the mapped/backed region.
    const MEM_SIZE: u64 = 0x40000;
    /// GPU VA at which pushbuffers are written.
    const PUSHBUF_VA: u64 = VA_BASE + 0x8000;

    struct Harness {
        context: Arc<GpuContext<NullRenderer>>,
        device: Arc<GPFifoDevice>,
        proc_ctx: Arc<ChannelProcessorContext<NullRenderer>>,
        mm: Arc<MemoryManager>,
    }

    impl Harness {
        /// Builds the full production stack over a `Vec`-backed guest memory:
        /// `CpuMemoryBackend -> PhysicalMemory -> MemoryManager ->
        /// GpuContext<NullRenderer> + GpuChannel + ChannelProcessorContext`.
        fn new() -> Self {
            let phys = Arc::new(make_test_physical_memory(MEM_SIZE as usize));
            let mm = MemoryManager::new(Box::new(Arc::<PhysicalMemory>::clone(&phys)));
            mm.map(0, VA_BASE, MEM_SIZE, PteKind::Pitch);
            let mm = Arc::new(mm);

            let context = Arc::new(GpuContext::new(
                NullRenderer,
                GraphicsConfig::default(),
                DirtyHacks::default(),
            ));
            // The dispatching thread is the GPU thread (populates host
            // capabilities, exactly like the C# GPU main thread).
            context.set_gpu_thread();

            let device = Arc::new(GPFifoDevice::new());
            let channel = Arc::new(GpuChannel::new(Arc::clone(&device)));
            let proc_ctx =
                ChannelProcessorContext::new(Arc::clone(&context), channel, Arc::clone(&mm), phys);

            Self {
                context,
                device,
                proc_ctx,
                mm,
            }
        }

        /// Writes `words` at [`PUSHBUF_VA`], pushes a matching `GpEntry`
        /// through `GPFifoDevice::push_entries`, and dispatches.
        fn run_pushbuffer(&self, words: &[i32]) {
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            self.mm.write(PUSHBUF_VA, &bytes);

            let entry = gp_entry(PUSHBUF_VA, u32::try_from(words.len()).expect("word count"));
            let processor: Arc<dyn FifoProcessor> =
                Arc::<ChannelProcessorContext<NullRenderer>>::clone(&self.proc_ctx);
            self.device.push_entries(processor, &[entry]);
            assert!(self.device.wait_for_commands());
            self.device
                .dispatch_calls(&|| self.context.run_deferred_actions());
        }

        fn read_u32(&self, va: u64) -> u32 {
            let bytes = self.mm.get_span(va, 4, false);
            u32::from_le_bytes(bytes.try_into().expect("4 bytes"))
        }

        /// Writes a register without the invalidation that comes with a submission,
        /// through either of the two contexts.
        fn write_register(&self, locked: bool, subchannel: i32, offset: usize, value: u32) {
            let (offset, value) = (offset as i32, value as i32);
            let mut fifo = GPFifoClass::new();
            if locked {
                LockedChannelContext::new(&self.proc_ctx)
                    .write_subchannel(subchannel, offset, value, &mut fifo);
            } else {
                self.proc_ctx
                    .write_subchannel(subchannel, offset, value, &mut fifo);
            }
        }

        fn write_dma_copy(&self, locked: bool, src_va: u64, dst_va: u64, size: u32) {
            for (offset, value) in dma_copy_registers(src_va, dst_va, size) {
                self.write_register(locked, 4, offset, value);
            }
        }

        /// What is done ahead of a BDA shader. Returns the sequence number of the
        /// last search of all buffers, which is the current one if that is now.
        fn search_bda_buffers(&self) -> i32 {
            self.proc_ctx
                .guest_writes
                .prepare_bda_sync(&self.context, &self.proc_ctx.buffer_cache.lock())
        }

        /// Whether everything since the search at `searched` was recorded.
        fn journal_covers(&self, searched: i32) -> bool {
            // Tells `searched` apart from the current sequence number.
            self.proc_ctx.guest_writes.advance_sequence(&self.context);
            self.search_bda_buffers() == searched
        }
    }

    /// Registers of a linear 1D copy, ending with its launch.
    fn dma_copy_registers(src_va: u64, dst_va: u64, size: u32) -> [(usize, u32); 7] {
        [
            (
                core::mem::offset_of!(DmaClassState, offset_in_upper),
                (src_va >> 32) as u32,
            ),
            (
                core::mem::offset_of!(DmaClassState, offset_in_lower),
                src_va as u32,
            ),
            (
                core::mem::offset_of!(DmaClassState, offset_out_upper),
                (dst_va >> 32) as u32,
            ),
            (
                core::mem::offset_of!(DmaClassState, offset_out_lower),
                dst_va as u32,
            ),
            (core::mem::offset_of!(DmaClassState, line_length_in), size),
            (core::mem::offset_of!(DmaClassState, line_count), 1),
            (
                core::mem::offset_of!(DmaClassState, launch_dma),
                2 | (1 << 7) | (1 << 8), // NonPipelined | SrcLinear | DstLinear
            ),
        ]
    }

    // -- (a) GPFIFO-class SyncpointAction increment --

    /// The exact host increment-command-buffer word sequence
    /// (C# `NvHostChannelDeviceFile.CreateIncrementCommandBuffer`):
    /// `0x2001001C, 0` writes `SyncpointA` (payload 0), `0x2001001D,
    /// (id << 8) | 1` writes `SyncpointB` with the `Incr` operation.
    #[test]
    fn gpfifo_syncpoint_increment_words_increment_syncpoint() {
        let h = Harness::new();
        let id = 9_u32;

        // Verify the magic words against the ported encoding before use.
        assert_eq!(inc_method(0, 0x1C, 1), 0x2001001C_u32 as i32);
        assert_eq!(inc_method(0, 0x1D, 1), 0x2001001D_u32 as i32);

        // The counters must be observable through the shared Arc taken
        // *before* dispatch (Step 0.3: one `SynchronizationManager` shared by
        // reference between HLE and the GPU context).
        let shared = h.context.synchronization_arc();
        assert_eq!(shared.get_syncpoint_value(id), 0);

        h.run_pushbuffer(&[
            0x2001001C_u32 as i32,
            0,
            0x2001001D_u32 as i32,
            ((id << 8) | 1) as i32,
        ]);

        assert_eq!(shared.get_syncpoint_value(id), 1);
        assert_eq!(h.context.synchronization().get_syncpoint_value(id), 1);
    }

    /// Advancing the sequence via `ProcessorContext::advance_sequence` (used by
    /// `SyncpointbAction::Increment`) must be covered by `GuestWriteJournal` on
    /// both `ChannelProcessorContext` and `LockedChannelContext`, whereas
    /// `note_cpu_sync` still invalidates it.
    #[test]
    fn gpfifo_syncpoint_increment_keeps_guest_write_journal() {
        let syncpt_words = [
            0x2001001C_u32 as i32,
            0,
            0x2001001D_u32 as i32,
            ((12_u32 << 8) | 1) as i32,
        ];
        for locked in [false, true] {
            let h = Harness::new();
            let searched = h.search_bda_buffers();
            let seq_before = h.context.sequence_number();

            if locked {
                let ctx = LockedChannelContext::new(&h.proc_ctx);
                h.proc_ctx
                    .channel
                    .process_command_buffer_typed(PUSHBUF_VA, &syncpt_words, &ctx);
            } else {
                h.proc_ctx.channel.process_command_buffer_typed(
                    PUSHBUF_VA,
                    &syncpt_words,
                    &*h.proc_ctx,
                );
            }

            assert_eq!(h.context.synchronization().get_syncpoint_value(12), 1);
            assert_eq!(h.context.sequence_number(), seq_before);
            assert!(h.journal_covers(searched), "locked={locked}");

            // A CPU sync (e.g. after waiting on a syncpoint or semaphore)
            // still invalidates the journal before advancing the sequence.
            if locked {
                let ctx = LockedChannelContext::new(&h.proc_ctx);
                ctx.note_cpu_sync();
                ctx.advance_sequence();
            } else {
                h.proc_ctx.note_cpu_sync();
                h.proc_ctx.advance_sequence();
            }
            assert!(!h.journal_covers(searched), "locked={locked}");
        }
    }

    /// Waiting for another channel does not have all buffers searched again, whereas
    /// waiting for the CPU does.
    #[test]
    fn gpfifo_syncpoint_waits_for_channels_keep_guest_write_journal() {
        const ID: u32 = 12;
        let increment = (ID << 8) | 1;
        for locked in [false, true] {
            let h = Harness::new();
            let run = |payload: u32, operation: u32| {
                let words = [
                    0x2001001C_u32 as i32,
                    payload as i32,
                    0x2001001D_u32 as i32,
                    operation as i32,
                ];
                let channel = &h.proc_ctx.channel;
                if locked {
                    let ctx = LockedChannelContext::new(&h.proc_ctx);
                    channel.process_command_buffer_typed(PUSHBUF_VA, &words, &ctx);
                } else {
                    channel.process_command_buffer_typed(PUSHBUF_VA, &words, &*h.proc_ctx);
                }
            };
            run(0, increment);
            run(1, ID << 8);

            let searched = h.search_bda_buffers();
            run(0, increment);
            run(2, ID << 8);
            assert!(h.journal_covers(searched), "channel, locked={locked}");

            h.context.synchronization().increment_syncpoint(ID);
            assert!(h.journal_covers(searched), "locked={locked}");
            run(3, ID << 8);
            assert!(!h.journal_covers(searched), "CPU, locked={locked}");
        }
    }

    /// Releasing a semaphore is a write like any other. Acquiring one has the GPU see
    /// everything the CPU did before that, but only if it was the one to release it.
    #[test]
    fn gpfifo_semaphores_released_by_channels_keep_guest_write_journal() {
        let sem_va = VA_BASE + 0x100;
        // Each writes 7, or keeps it that way.
        let release = 2;
        let reduction = 16 | (1 << 27) | (1 << 24);
        let acquire = 1;
        for locked in [false, true] {
            let h = Harness::new();
            let run = |payload: u32, operation: i32| {
                let words = [
                    inc_method(0, 0x4, 4),
                    (sem_va >> 32) as i32,
                    (sem_va & 0xFFFF_FFFF) as i32,
                    payload as i32,
                    operation,
                ];
                let channel = &h.proc_ctx.channel;
                if locked {
                    let ctx = LockedChannelContext::new(&h.proc_ctx);
                    channel.process_command_buffer_typed(PUSHBUF_VA, &words, &ctx);
                } else {
                    channel.process_command_buffer_typed(PUSHBUF_VA, &words, &*h.proc_ctx);
                }
                assert_eq!(h.read_u32(sem_va), payload);
            };

            let searched = h.search_bda_buffers();
            run(7, release);
            assert!(h.journal_covers(searched), "release, locked={locked}");
            run(7, reduction);
            assert!(h.journal_covers(searched), "reduction, locked={locked}");
            run(7, acquire);
            assert!(h.journal_covers(searched), "channel, locked={locked}");

            h.mm.write(sem_va, &8u32.to_le_bytes());
            assert!(h.journal_covers(searched), "locked={locked}");
            run(8, acquire);
            assert!(!h.journal_covers(searched), "CPU, locked={locked}");
        }
    }

    /// What was written by a semaphore release reaches the buffers that shaders can
    /// access through their device address without another search.
    #[test]
    fn gpfifo_semaphore_release_is_uploaded_to_exposed_buffers() {
        let h = Harness::new();
        let sem_va = VA_BASE + 0x100;
        let sem_pa = h.mm.translate(sem_va);
        let buffer = {
            let mut cache = h.proc_ctx.buffer_cache.lock();
            cache.create_buffer(sem_pa & !0xFFF, 0x1000, crate::memory::BufferStage::None);
            let buffer = cache.find_buffer_arc(sem_pa & !0xFFF, 0x1000);
            let buffer = buffer.expect("buffer");
            cache.expose_buffer_to_bda(&buffer);
            buffer
        };
        let searched = h.search_bda_buffers();
        h.proc_ctx
            .buffer_cache
            .lock()
            .synchronize_bda_buffers(searched);
        assert!(!buffer.has_pending_cpu_sync());

        let words = [
            inc_method(0, 0x4, 4),
            (sem_va >> 32) as i32,
            (sem_va & 0xFFFF_FFFF) as i32,
            7,
            2 | (1 << 24),
        ];
        h.proc_ctx
            .channel
            .process_command_buffer_typed(PUSHBUF_VA, &words, &*h.proc_ctx);
        assert!(buffer.has_pending_cpu_sync());

        h.proc_ctx.guest_writes.advance_sequence(&h.context);
        assert_eq!(h.search_bda_buffers(), searched);
        assert!(!buffer.has_pending_cpu_sync());
    }

    /// Only submissions the guest made since the last search have all buffers searched
    /// again.
    #[test]
    fn queued_submissions_keep_guest_write_journal() {
        let h = Harness::new();
        let queued = SubmissionSerial::next();
        let searched = h.search_bda_buffers();
        let seq_before = h.context.sequence_number();
        let barrier_before = h.context.guest_barrier_generation();
        let pool_barrier_before = h.context.guest_pool_barrier_gen();
        LockedChannelContext::new(&h.proc_ctx).begin_submission(queued);
        let seq_after_first = h.context.sequence_number();
        let barrier_after_first = h.context.guest_barrier_generation();
        let pool_barrier_after_first = h.context.guest_pool_barrier_gen();
        assert_ne!(
            seq_after_first, seq_before,
            "new submission must advance sequence once for volatile buffer syncs",
        );
        assert_ne!(
            barrier_after_first, barrier_before,
            "new submission must fire GuestBarrier::Submission once",
        );
        assert_ne!(
            pool_barrier_after_first, pool_barrier_before,
            "new submission must advance guest_pool_barrier_gen once",
        );
        // Repeating the same submission (multi-entry GPFIFO chunks of one
        // submission) must not advance sequence or pool barrier generations again.
        LockedChannelContext::new(&h.proc_ctx).begin_submission(queued);
        assert_eq!(h.context.sequence_number(), seq_after_first);
        assert_eq!(h.context.guest_barrier_generation(), barrier_after_first);
        assert_eq!(h.context.guest_pool_barrier_gen(), pool_barrier_after_first);
        assert!(h.journal_covers(searched));

        h.run_pushbuffer(&[]);
        assert!(!h.journal_covers(searched));
    }

    /// What has shaders see earlier writes through raw addresses, and what does not.
    #[test]
    fn waits_and_other_engines_are_guest_barriers() {
        use crate::engine::compute::compute_class_state::ComputeClassState;

        for locked in [false, true] {
            let h = Harness::new();
            let is_barrier = |what: &dyn Fn(&dyn ProcessorContext)| {
                let before = h.context.guest_barrier_generation();
                if locked {
                    what(&LockedChannelContext::new(&h.proc_ctx));
                } else {
                    what(&*h.proc_ctx);
                }
                h.context.guest_barrier_generation() != before
            };

            assert!(is_barrier(&|ctx| ctx.pipeline_barrier()), "{locked}");
            assert!(
                is_barrier(&|ctx| ctx.pipeline_command_buffer_barrier()),
                "{locked}"
            );
            assert!(is_barrier(&|ctx| ctx.advance_sequence()), "{locked}");
            assert!(is_barrier(&|ctx| ctx.note_cpu_sync()), "{locked}");
            assert!(is_barrier(&|ctx| ctx.note_syncpoint_wait(3)), "{locked}");
            assert!(
                is_barrier(&|ctx| ctx.note_semaphore_acquire(VA_BASE, 0)),
                "{locked}"
            );

            // Uploads by other engines, and dispatches (of an empty QMD).
            assert!(is_barrier(&|ctx| ctx.load_inline_data(1, &[0])), "{locked}");
            assert!(is_barrier(&|ctx| ctx.load_inline_data(2, &[0])), "{locked}");
            let write = |subchannel: i32, offset: usize, value: u32| {
                is_barrier(&|ctx| {
                    let mut fifo = GPFifoClass::new();
                    ctx.write_subchannel(subchannel, offset as i32, value as i32, &mut fifo);
                })
            };
            let inline_data =
                crate::engine::inline_to_memory::inline_to_memory_class::offsets::LOAD_INLINE_DATA;
            assert!(write(1, inline_data as usize, 0), "{locked}");
            assert!(write(2, inline_data as usize, 0), "{locked}");
            for (offset, value) in twod_copy_registers(VA_BASE + 0x1000, VA_BASE + 0x2000) {
                assert!(!write(3, offset, value), "{locked}");
            }
            assert!(write(3, TWOD_LAUNCH_OFFSET as usize, 0), "{locked}");
            let copy = dma_copy_registers(VA_BASE + 0x1000, VA_BASE + 0x2000, 32);
            let is_launch: Vec<bool> = copy
                .iter()
                .map(|&(offset, value)| write(4, offset, value))
                .collect();
            assert_eq!(
                is_launch,
                [false, false, false, false, false, false, true],
                "{locked}"
            );
            let qmd = core::mem::offset_of!(ComputeClassState, send_pcas_a);
            let dispatch = core::mem::offset_of!(ComputeClassState, send_signaling_pcas_b);
            assert!(!write(1, qmd, ((VA_BASE + 0x3000) >> 8) as u32), "{locked}");
            assert!(write(1, dispatch, 0), "{locked}");

            // What the engine for draws writes itself is up to the guest to make visible.
            assert!(
                !is_barrier(&|ctx| ctx.load_inline_data(0, &[0])),
                "{locked}"
            );
            let ub = core::mem::offset_of!(ThreedClassState, uniform_buffer_state);
            assert!(!write(0, ub, 0x100), "{locked}");
            assert!(!write(0, ub + 8, (VA_BASE + 0x1000) as u32), "{locked}");
            assert!(
                !is_barrier(&|ctx| ctx.constant_buffer_update(&[1, 2])),
                "{locked}"
            );
            assert!(!is_barrier(&|ctx| ctx.flush_ubo_dirty()), "{locked}");
        }

        let h = Harness::new();
        let before = h.context.guest_barrier_generation();
        h.run_pushbuffer(&[0]);
        assert_ne!(h.context.guest_barrier_generation(), before, "submission");
    }

    /// Backends may defer what engines and the guest CPU write to buffers of the guest,
    /// but not what the emulator writes to its own.
    #[test]
    fn uploads_to_guest_buffers_are_told_apart_from_others() {
        use crate::gpu_context::tests::{BufferCall, make_test_gpu_context, take_buffer_calls};
        use ryujinx_graphics_gal::BackendRenderer as _;

        let context = Arc::new(make_test_gpu_context());
        let ops = RendererBufferOps(Arc::clone(&context));
        let _ = take_buffer_calls();
        ops.set_buffer_data(BufferHandle::from_raw(1), 0, &[0]);
        ops.set_buffer_data_cpu_sync(BufferHandle::from_raw(1), 0, &[0]);
        context
            .renderer()
            .set_buffer_data(BufferHandle::from_raw(2), 0, &[0]);
        assert_eq!(
            take_buffer_calls(),
            [
                BufferCall::EngineWrite,
                BufferCall::CpuWrite,
                BufferCall::HostWrite,
            ]
        );
    }

    // -- (b) GPFIFO-class Semaphored release --

    /// GPFIFO `SemaphoreA..D` (methods 0x4..0x7): a `Release` operation with
    /// 4-byte size writes the payload to the semaphore GPU VA
    /// (C# `GPFifoClass.Semaphored`).
    #[test]
    fn gpfifo_semaphored_release_writes_payload_to_memory() {
        let h = Harness::new();
        let sem_va = VA_BASE + 0x100;
        let payload = 0x0BAD_F00D_i32;

        h.run_pushbuffer(&[
            inc_method(0, 0x4, 4),
            (sem_va >> 32) as i32,         // SemaphoreA: address bits 39:32
            (sem_va & 0xFFFF_FFFF) as i32, // SemaphoreB: address bits 31:0
            payload,                       // SemaphoreC: payload
            2 | (1 << 24),                 // SemaphoreD: Release, 4-byte size
        ]);

        assert_eq!(h.read_u32(sem_va), payload as u32);
    }

    /// GPFIFO `SyncpointA/B` wait: the channel yields instead of blocking the GPU
    /// thread, and picks up right after the wait once the syncpoint got there.
    #[test]
    fn gpfifo_syncpoint_wait_yields_until_incremented() {
        let h = Harness::new();
        let id = 9_u32;
        let sem_va = VA_BASE + 0x180;
        let payload = 0x0BAD_CAFE_i32;

        let start = std::time::Instant::now();
        h.run_pushbuffer(&[
            inc_method(0, 0x1C, 2),
            1,                // SyncpointA: threshold
            (id << 8) as i32, // SyncpointB: wait
            inc_method(0, 0x4, 4),
            (sem_va >> 32) as i32,
            (sem_va & 0xFFFF_FFFF) as i32,
            payload,
            2 | (1 << 24), // SemaphoreD: Release, 4-byte size
        ]);
        assert!(
            start.elapsed() < std::time::Duration::from_millis(900),
            "must not sit out the wait timeout"
        );
        assert_eq!(h.read_u32(sem_va), 0, "still waiting");

        h.context.synchronization().increment_syncpoint(id);
        assert!(h.device.wait_for_commands());
        h.device
            .dispatch_calls(&|| h.context.run_deferred_actions());
        assert_eq!(h.read_u32(sem_va), payload as u32);
    }

    // -- (c) Maxwell3D SemaphoreControl release --

    /// 3D-class `SemaphoreAddress`/`SemaphorePayload`/`SemaphoreControl`
    /// (subchannel 0): a `Release` control write lands the 4-byte payload at
    /// the semaphore address (C# `ThreedClass.Write` -> `SemaphoreUpdater`).
    #[test]
    fn threed_semaphore_release_writes_payload_to_memory() {
        let h = Harness::new();
        let sem_va = VA_BASE + 0x200;
        let payload = 0x1234_5678_i32;

        let addr = core::mem::offset_of!(ThreedClassState, semaphore_address);
        // The four registers are contiguous: GpuVa{high, low}, payload, control.
        assert_eq!(
            core::mem::offset_of!(ThreedClassState, semaphore_payload),
            addr + 8
        );
        assert_eq!(
            core::mem::offset_of!(ThreedClassState, semaphore_control),
            addr + 12
        );
        assert_eq!(core::mem::offset_of!(GpuVa, high), 0);

        h.run_pushbuffer(&[
            inc_method(0, method_of(addr), 4),
            (sem_va >> 32) as i32,         // SemaphoreAddress.high
            (sem_va & 0xFFFF_FFFF) as i32, // SemaphoreAddress.low
            payload,                       // SemaphorePayload
            0,                             // SemaphoreControl: op 0 = Release
        ]);

        assert_eq!(h.read_u32(sem_va), payload as u32);
    }

    // -- (d) Maxwell3D SyncpointAction --

    /// 3D-class `SyncpointAction` (subchannel 0) increments the syncpoint in
    /// the argument's low 16 bits (C# `ThreedClass.IncrementSyncpoint`).
    #[test]
    fn threed_syncpoint_action_increments_syncpoint() {
        let h = Harness::new();
        let id = 11_i32;

        let method = method_of(core::mem::offset_of!(ThreedClassState, syncpoint_action));
        h.run_pushbuffer(&[inc_method(0, method, 1), id]);

        assert_eq!(
            h.context.synchronization().get_syncpoint_value(id as u32),
            1
        );
    }

    // -- (e) DMA class copy on subchannel 4 --

    /// Subchannel-4 methods reach the `DmaClass`: program a small linear
    /// buffer-to-buffer copy and launch it (C# `DmaClass.LaunchDma`
    /// -> `DmaCopy`), then verify the copied bytes through the memory
    /// manager.
    #[test]
    fn dma_subchannel_copies_buffer_to_buffer() {
        let h = Harness::new();
        let src_va = VA_BASE + 0x300;
        let dst_va = VA_BASE + 0x400;
        let data = [0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44];
        h.mm.write(src_va, &data);

        // offset_in_upper..line_count are contiguous registers.
        let base = core::mem::offset_of!(DmaClassState, offset_in_upper);
        assert_eq!(
            core::mem::offset_of!(DmaClassState, line_count),
            base + 7 * 4
        );

        h.run_pushbuffer(&[
            inc_method(4, method_of(base), 8),
            (src_va >> 32) as i32,         // offset_in_upper
            (src_va & 0xFFFF_FFFF) as i32, // offset_in_lower
            (dst_va >> 32) as i32,         // offset_out_upper
            (dst_va & 0xFFFF_FFFF) as i32, // offset_out_lower
            0,                             // pitch_in
            0,                             // pitch_out
            data.len() as i32,             // line_length_in
            1,                             // line_count
            inc_method(
                4,
                method_of(core::mem::offset_of!(DmaClassState, launch_dma)),
                1,
            ),
            2 | (1 << 7) | (1 << 8), // NonPipelined | SrcLinear | DstLinear (1D copy)
        ]);

        assert_eq!(h.mm.get_span(dst_va, data.len(), false), data);
    }

    /// A 1D copy between ranges that are contiguous in GPU VA space only, with the
    /// source and destination split up at different offsets.
    #[test]
    fn dma_1d_copy_follows_scattered_pages() {
        let h = Harness::new();
        let (src_va, dst_va) = (0x10_0000_u64, 0x20_0000_u64);
        for (page, (src_pa, dst_pa)) in [(0x20000, 0x30000), (0x24000, 0x34000), (0x22000, 0x32000)]
            .into_iter()
            .enumerate()
        {
            let offset = page as u64 * 0x1000;
            h.mm.map(src_pa, src_va + offset, 0x1000, PteKind::Pitch);
            h.mm.map(dst_pa, dst_va + offset, 0x1000, PteKind::Pitch);
        }
        let data: Vec<u8> = (0..0x3000_u32)
            .map(|i| (i.wrapping_mul(0x9E37_79B1) >> 24) as u8)
            .collect();
        h.mm.write(src_va, &data);

        let (from, to, size) = (0x800_usize, 0xC00_u64, 0x1800_usize);
        h.write_dma_copy(false, src_va + from as u64, dst_va + to, size as u32);

        assert_eq!(
            h.mm.get_span(dst_va + to, size, false),
            data[from..from + size]
        );
        assert_eq!(h.mm.get_span(dst_va + to - 4, 4, false), [0; 4]);
        assert_eq!(h.mm.get_span(dst_va + to + size as u64, 4, false), [0; 4]);
    }

    /// Launching nothing but a semaphore release neither copies nor needs any of
    /// the shared caches, and the write is known to the journal.
    #[test]
    fn dma_semaphore_release_is_recorded_without_locking_caches() {
        for locked in [false, true] {
            let h = Harness::new();
            let sem_va = VA_BASE + 0x600;
            let searched = h.search_bda_buffers();
            let sequence = h.context.sequence_number();

            for (offset, value) in [
                (
                    core::mem::offset_of!(DmaClassState, set_semaphore_b),
                    sem_va as u32,
                ),
                (
                    core::mem::offset_of!(DmaClassState, set_semaphore_payload),
                    0x1234_5678,
                ),
                // ReleaseOneWordSemaphore, without a data transfer.
                (core::mem::offset_of!(DmaClassState, launch_dma), 1 << 3),
            ] {
                h.write_register(locked, 4, offset, value);
            }
            assert_eq!(h.read_u32(sem_va), 0x1234_5678);
            assert_eq!(h.context.sequence_number(), sequence);
            assert!(h.journal_covers(searched), "locked={locked}");

            let ctx = LockedChannelContext::new(&h.proc_ctx);
            ctx.write_subchannel(
                4,
                core::mem::offset_of!(DmaClassState, launch_dma) as i32,
                1 << 3,
                &mut GPFifoClass::new(),
            );
            assert!(ctx.shared_caches.borrow().is_none());
        }
    }

    /// Copies between host buffers leave nothing behind that would have to be
    /// uploaded.
    #[test]
    fn dma_buffer_copy_keeps_the_journal() {
        for locked in [false, true] {
            let h = Harness::new();
            h.mm.write(VA_BASE + 0x300, &[0xA5; 16]);
            let searched = h.search_bda_buffers();
            h.write_dma_copy(locked, VA_BASE + 0x300, VA_BASE + 0x400, 16);
            assert_eq!(h.mm.get_span(VA_BASE + 0x400, 16, false), [0xA5; 16]);
            assert!(h.journal_covers(searched), "locked={locked}");
        }
    }

    // -- 2D class on subchannel 3 --

    /// Registers of a copy between whole 4x2 RGBA8 linear textures.
    fn twod_copy_registers(src_va: u64, dst_va: u64) -> Vec<(usize, u32)> {
        let format = ColorFormat::R8G8B8A8Unorm as u32;
        vec![
            (
                core::mem::offset_of!(TwodClassState, set_dst_format),
                format,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_dst_memory_layout),
                1,
            ),
            (core::mem::offset_of!(TwodClassState, set_dst_depth), 1),
            (core::mem::offset_of!(TwodClassState, set_dst_pitch), 16),
            (core::mem::offset_of!(TwodClassState, set_dst_width), 4),
            (core::mem::offset_of!(TwodClassState, set_dst_height), 2),
            (
                core::mem::offset_of!(TwodClassState, set_dst_offset_lower),
                dst_va as u32,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_src_format),
                format,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_src_memory_layout),
                1,
            ),
            (core::mem::offset_of!(TwodClassState, set_src_depth), 1),
            (core::mem::offset_of!(TwodClassState, set_src_pitch), 16),
            (core::mem::offset_of!(TwodClassState, set_src_width), 4),
            (core::mem::offset_of!(TwodClassState, set_src_height), 2),
            (
                core::mem::offset_of!(TwodClassState, set_src_offset_lower),
                src_va as u32,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_du_dx_int),
                1,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_dv_dy_int),
                1,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_dst_width),
                4,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_dst_height),
                2,
            ),
        ]
    }

    /// Only launching a blit does more than store a register, and only one that is
    /// done in guest memory concerns buffers.
    #[test]
    fn twod_registers_keep_the_journal_and_direct_copies_are_recorded() {
        for locked in [false, true] {
            let h = Harness::new();
            let (src_va, dst_va) = (VA_BASE + 0x1000, VA_BASE + 0x2000);
            let pattern: Vec<u8> = (1..=32).collect();
            h.mm.write(src_va, &pattern);
            let searched = h.search_bda_buffers();
            let sequence = h.context.sequence_number();

            for (offset, value) in twod_copy_registers(src_va, dst_va) {
                h.write_register(locked, 3, offset, value);
            }
            assert_eq!(h.context.sequence_number(), sequence);
            assert!(h.journal_covers(searched), "locked={locked}");

            let sequence = h.context.sequence_number();
            h.write_register(locked, 3, TWOD_LAUNCH_OFFSET as usize, 0);
            assert_eq!(h.mm.get_span(dst_va, 32, false), pattern);
            assert_eq!(h.context.sequence_number(), sequence);
            assert!(h.journal_covers(searched), "locked={locked}");

            // With the channels swapped, this has to be done by the GPU.
            h.write_register(
                locked,
                3,
                core::mem::offset_of!(TwodClassState, set_dst_format),
                ColorFormat::B8G8R8A8Unorm as u32,
            );
            let sequence = h.context.sequence_number();
            h.write_register(locked, 3, TWOD_LAUNCH_OFFSET as usize, 0);
            assert_eq!(h.context.sequence_number(), sequence);
            assert!(h.journal_covers(searched), "locked={locked}");
        }
    }

    #[test]
    fn twod_guest_write_range_covers_whole_texture_copies_only() {
        let h = Harness::new();
        let mut twod = h.proc_ctx.twod.lock();
        let set = |twod: &mut TwodClass<NullRenderer>, offset: usize, value: u32| {
            twod.write_initial_register(offset as i32, value as i32);
        };
        for (offset, value) in twod_copy_registers(0x1000, 0x2000) {
            set(&mut twod, offset, value);
        }
        assert_eq!(twod_guest_write_range(&twod), Some((0x2000, 32)));

        for (offset, value, restore) in [
            (
                core::mem::offset_of!(TwodClassState, set_dst_format),
                ColorFormat::B8G8R8A8Unorm as u32,
                ColorFormat::R8G8B8A8Unorm as u32,
            ),
            (core::mem::offset_of!(TwodClassState, set_dst_pitch), 32, 16),
            (core::mem::offset_of!(TwodClassState, set_src_height), 4, 2),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_dst_x0),
                1,
                0,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_dst_height),
                1,
                2,
            ),
            // Block linear into linear.
            (
                core::mem::offset_of!(TwodClassState, set_src_memory_layout),
                0,
                1,
            ),
        ] {
            set(&mut twod, offset, value);
            assert_eq!(twod_guest_write_range(&twod), None, "offset={offset:#x}");
            set(&mut twod, offset, restore);
        }

        // Block linear: whole GOBs, and blocks of two of them (1 << 4).
        for (offset, value) in [
            (
                core::mem::offset_of!(TwodClassState, set_src_memory_layout),
                0,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_dst_memory_layout),
                0,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_src_block_size),
                0x10,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_dst_block_size),
                0x10,
            ),
        ] {
            set(&mut twod, offset, value);
        }
        assert_eq!(twod_guest_write_range(&twod), Some((0x2000, 0x400)));
    }

    // -- Shared caches across subchannels --

    /// Going back and forth between engines does not let go of the shared caches,
    /// while anything that may wait for another thread does.
    #[test]
    fn shared_caches_stay_locked_across_subchannels() {
        use crate::engine::compute::compute_class_state::ComputeClassState;

        let h = Harness::new();
        let (src_va, dst_va) = (VA_BASE + 0x1000, VA_BASE + 0x2000);
        h.mm.write(src_va, &[0x5A; 32]);

        let ctx = LockedChannelContext::new(&h.proc_ctx);
        let mut fifo = GPFifoClass::new();
        let mut write = |subchannel, offset: usize, value: u32| {
            ctx.write_subchannel(subchannel, offset as i32, value as i32, &mut fifo);
        };

        // No QMD, so that the dispatch ends right after having locked everything.
        let dispatch = core::mem::offset_of!(ComputeClassState, send_signaling_pcas_b);
        write(1, dispatch, 0);
        assert!(ctx.shared_caches.borrow().is_some());

        for (offset, value) in twod_copy_registers(src_va, dst_va) {
            write(3, offset, value);
        }
        write(3, TWOD_LAUNCH_OFFSET as usize, 0);
        assert!(ctx.shared_caches.borrow().is_some());

        for (offset, value) in dma_copy_registers(dst_va, dst_va + 0x1000, 32) {
            write(4, offset, value);
        }
        write(1, dispatch, 0);
        ctx.load_inline_data(0, &[0]);
        ctx.load_inline_data(1, &[0]);
        ctx.load_inline_data(2, &[0]);
        assert!(ctx.shared_caches.borrow().is_some());
        assert_eq!(h.mm.get_span(dst_va + 0x1000, 32, false), [0x5A; 32]);

        let _ = ctx.synchronization();
        assert!(ctx.shared_caches.borrow().is_none());
    }

    // -- MME reads of memory written by the GPU --

    #[test]
    fn mme_flush_windows_are_small_and_stay_within_the_buffer() {
        // Within a page: that page.
        assert_eq!(
            mme_ssbo_flush_window(0x5010, 0x5018, 0, 0x100_0000),
            (0x5000, 0x6000)
        );
        // Up to its very end, which does not reach into the next one.
        assert_eq!(
            mme_ssbo_flush_window(0x5FF0, 0x6000, 0, 0x100_0000),
            (0x5000, 0x6000)
        );
        // Crossing pages: only the cache lines that are read.
        assert_eq!(
            mme_ssbo_flush_window(0x5FFC, 0x6004, 0, 0x100_0000),
            (0x5FC0, 0x6040)
        );
        // Clamped to the buffer.
        assert_eq!(
            mme_ssbo_flush_window(0x5110, 0x5114, 0x5100, 0x5200),
            (0x5100, 0x5200)
        );

        assert_eq!(
            mme_bda_flush_window(0x2_5010, 0x2_5018, 0, 0x100_0000),
            (0x2_0000, 0x3_0000)
        );
        assert_eq!(
            mme_bda_flush_window(0x2_FFFC, 0x3_0004, 0, 0x100_0000),
            (0x2_0000, 0x4_0000)
        );
        assert_eq!(
            mme_bda_flush_window(0x2_5010, 0x2_5018, 0x2_4000, 0x2_8000),
            (0x2_4000, 0x2_8000)
        );
    }

    /// Reading a few words of a buffer written by a shader reads back what surrounds
    /// them instead of the whole buffer.
    #[test]
    fn mme_read_flushes_only_part_of_a_modified_buffer() {
        let h = Harness::new();
        // Next to each other in GPU VA space only.
        let scattered_va = 0x10_0000;
        h.mm.map(0x18000, scattered_va, 0x1000, PteKind::Pitch);
        h.mm.map(0x1C000, scattered_va + 0x1000, 0x1000, PteKind::Pitch);

        let mut guards = h.proc_ctx.lock_deps();
        let mut deps = guards.deps();
        deps.buffer_cache
            .create_buffer(0x10000, 0x20000, BufferStage::Compute);
        let buf = deps
            .buffer_cache
            .find_buffer_arc(0x10000, 0x20000)
            .expect("buffer");
        buf.signal_modified(0x10000, 0x20000, BufferStage::Compute);
        h.context.bump_gpu_write_epoch();

        let mut shared = crate::engine::mme::Mme2SharedState::new();
        sync_mme_dma_read(&mut deps, VA_BASE + 0x14010, 8, &mut shared);
        assert!(!buf.is_modified(0x14000, 0x1000));
        assert!(buf.is_modified(0x13FFC, 4));
        assert!(buf.is_modified(0x15000, 4));
        assert_eq!(shared.flushed_pa_ranges, [(0x14000, 0x15000)]);

        // A neighbor is up to date already.
        sync_mme_dma_read(&mut deps, VA_BASE + 0x14800, 4, &mut shared);
        assert_eq!(shared.flushed_pa_ranges.len(), 1);

        // Elsewhere, in the same epoch, and crossing pages.
        sync_mme_dma_read(&mut deps, VA_BASE + 0x16FFC, 8, &mut shared);
        assert!(!buf.is_modified(0x16FC0, 0x80));
        assert!(buf.is_modified(0x16FBC, 4));
        assert!(buf.is_modified(0x17040, 4));

        // Both halves are read back wherever they are.
        sync_mme_dma_read(&mut deps, scattered_va + 0xFFC, 8, &mut shared);
        assert!(!buf.is_modified(0x18FFC, 4));
        assert!(buf.is_modified(0x19000, 4));
        assert!(!buf.is_modified(0x1C000, 4));
    }

    /// Buffers that a BDA shader may have written are read back in blocks, once per
    /// dispatch of such a shader, and only if it could reach them at all.
    #[test]
    fn mme_read_flushes_blocks_of_exposed_buffers_once_per_bda_epoch() {
        let h = Harness::new();
        let mut guards = h.proc_ctx.lock_deps();
        let mut deps = guards.deps();
        deps.buffer_cache
            .create_buffer(0x10000, 0x28000, BufferStage::Compute);
        let buf = deps
            .buffer_cache
            .find_buffer_arc(0x10000, 0x28000)
            .expect("buffer");
        // Only what the guest did not write is read back along with what is needed.
        buf.synchronize_memory(0x10000, 0x28000);
        assert!(!buf.has_dirty());

        let mut shared = crate::engine::mme::Mme2SharedState::new();
        h.context.bump_bda_write_epoch();
        sync_mme_dma_read(&mut deps, VA_BASE + 0x12010, 4, &mut shared);
        assert_eq!(shared.flushed_pa_ranges, [] as [(u64, u64); 0]);
        assert_eq!(shared.synced_bda_write_epoch, h.context.bda_write_epoch());

        deps.buffer_cache.expose_buffer_to_bda(&buf);
        h.context.bump_bda_write_epoch();
        for (pa, blocks) in [(0x12010, 1), (0x1F000, 1), (0x20004, 2), (0x30004, 3)] {
            sync_mme_dma_read(&mut deps, VA_BASE + pa, 4, &mut shared);
            assert_eq!(shared.flushed_pa_ranges.len(), blocks, "pa={pa:#x}");
        }
        assert_eq!(
            shared.flushed_pa_ranges,
            [(0x10000, 0x20000), (0x20000, 0x30000), (0x30000, 0x38000)]
        );
        assert!(!buf.may_hold_bda_writes_for(0x10000, 0x28000));

        // Other shaders do not write through BDA.
        h.context.bump_gpu_write_epoch();
        sync_mme_dma_read(&mut deps, VA_BASE + 0x12010, 4, &mut shared);
        assert_eq!(shared.flushed_pa_ranges, [] as [(u64, u64); 0]);

        h.context.bump_bda_write_epoch();
        sync_mme_dma_read(&mut deps, VA_BASE + 0x20004, 4, &mut shared);
        assert_eq!(shared.flushed_pa_ranges, [(0x20000, 0x30000)]);
        assert!(!buf.may_hold_bda_writes_for(0x20000, 0x10000));
        assert!(buf.may_hold_bda_writes_for(0x1F000, 4));
        assert!(buf.may_hold_bda_writes_for(0x30000, 4));
    }

    /// Creates an up to date compute buffer that shaders get the address of.
    fn make_exposed_buffer(
        deps: &mut StateUpdaterDeps<'_, NullRenderer>,
        pa: u64,
        size: u64,
    ) -> Arc<crate::memory::buffer::Buffer> {
        deps.buffer_cache
            .create_buffer(pa, size, BufferStage::Compute);
        let buf = deps.buffer_cache.find_buffer_arc(pa, size).expect("buffer");
        buf.synchronize_memory(pa, size);
        deps.buffer_cache.expose_buffer_to_bda(&buf);
        buf
    }

    /// What one buffer was read back for does not tell anything about the others.
    #[test]
    fn mme_read_flushes_every_exposed_buffer_it_reads_from() {
        let h = Harness::new();
        let mut guards = h.proc_ctx.lock_deps();
        let mut deps = guards.deps();
        let first = make_exposed_buffer(&mut deps, 0x10000, 0x8000);
        let second = make_exposed_buffer(&mut deps, 0x20000, 0x8000);

        let mut shared = crate::engine::mme::Mme2SharedState::new();
        h.context.bump_bda_write_epoch();
        sync_mme_dma_read(&mut deps, VA_BASE + 0x12010, 4, &mut shared);
        assert!(!first.may_hold_bda_writes_for(0x12010, 4));
        assert!(second.may_hold_bda_writes_for(0x22010, 4));

        sync_mme_dma_read(&mut deps, VA_BASE + 0x22010, 4, &mut shared);
        assert!(!second.may_hold_bda_writes_for(0x22010, 4));
        assert_eq!(
            shared.flushed_pa_ranges,
            [(0x10000, 0x18000), (0x20000, 0x28000)]
        );
    }

    /// The CPU may have written to other parts of the buffer.
    #[test]
    fn mme_read_flushes_exposed_buffers_that_are_dirty_elsewhere() {
        let h = Harness::new();
        let mut guards = h.proc_ctx.lock_deps();
        let mut deps = guards.deps();
        let buf = make_exposed_buffer(&mut deps, 0x10000, 0x8000);
        h.context.bump_bda_write_epoch();
        deps.buffer_cache
            .force_dirty_gpu_va(deps.memory_manager, VA_BASE + 0x16000, 16);
        assert!(buf.has_dirty());
        assert!(buf.may_hold_bda_writes_for(0x12010, 4));

        let mut shared = crate::engine::mme::Mme2SharedState::new();
        sync_mme_dma_read(&mut deps, VA_BASE + 0x12010, 4, &mut shared);
        assert!(!buf.may_hold_bda_writes_for(0x12010, 4));
        // What the CPU wrote is still to be uploaded.
        assert!(buf.has_dirty());
    }

    /// Draws, transform feedback and copies do not start a new epoch.
    #[test]
    fn mme_read_flushes_writes_that_came_without_an_epoch() {
        let h = Harness::new();
        let mut guards = h.proc_ctx.lock_deps();
        let mut deps = guards.deps();
        deps.buffer_cache
            .create_buffer(0x10000, 0x8000, BufferStage::Compute);
        let buf = deps
            .buffer_cache
            .find_buffer_arc(0x10000, 0x8000)
            .expect("buffer");

        let mut shared = crate::engine::mme::Mme2SharedState::new();
        for _ in 0..3 {
            buf.signal_modified(0x12000, 0x1000, BufferStage::Compute);
            sync_mme_dma_read(&mut deps, VA_BASE + 0x12010, 4, &mut shared);
            assert!(!buf.is_modified(0x12010, 4));
            assert_eq!(shared.flushed_pa_ranges, [(0x12000, 0x13000)]);
        }
    }

    /// Guest memory does not have the grid if a shader wrote it through its address.
    #[test]
    fn indirect_grids_in_exposed_buffers_are_modified_after_raw_writes() {
        let h = Harness::new();
        let mut guards = h.proc_ctx.lock_deps();
        let mut deps = guards.deps();
        let _ = make_exposed_buffer(&mut deps, 0x10000, 0x8000);
        let is_modified = |deps: &StateUpdaterDeps<'_, NullRenderer>, pa| {
            is_indirect_grid_modified(&h.mm, deps.buffer_cache, VA_BASE + pa)
        };
        assert!(!is_modified(&deps, 0x12010));

        h.context.bump_bda_write_epoch();
        assert!(is_modified(&deps, 0x12010));
        assert!(!is_modified(&deps, 0x22010), "there is no buffer");

        let mut shared = crate::engine::mme::Mme2SharedState::new();
        sync_mme_dma_read(&mut deps, VA_BASE + 0x12010, 12, &mut shared);
        assert!(!is_modified(&deps, 0x12010));
    }

    /// Waiting for raw writes to memory without a buffer takes a new sync only if there
    /// was none since the last of them.
    #[test]
    fn mme_read_waits_for_the_sync_that_covers_the_last_bda_write() {
        let h = Harness::new();
        let mut guards = h.proc_ctx.lock_deps();
        let mut deps = guards.deps();
        let mut shared = crate::engine::mme::Mme2SharedState::new();
        let mut syncs_of_read = || {
            let before = h.context.sync_number();
            sync_mme_dma_read(&mut deps, VA_BASE + 0x12010, 4, &mut shared);
            assert_eq!(shared.synced_bda_write_epoch, h.context.bda_write_epoch());
            h.context.sync_number() - before
        };
        h.context.create_host_sync_if_needed(HostSyncFlags::FORCE);
        assert_eq!(syncs_of_read(), 0, "nobody wrote");

        h.context.bump_bda_write_epoch();
        assert_eq!(syncs_of_read(), 1, "may not be submitted yet");
        assert_eq!(syncs_of_read(), 0);

        h.context.bump_bda_write_epoch();
        h.context.create_host_sync_if_needed(HostSyncFlags::FORCE);
        assert_eq!(syncs_of_read(), 0, "covered already");

        h.context.bump_bda_write_epoch();
        h.context.create_host_sync_if_needed(HostSyncFlags::FORCE);
        h.context.bump_bda_write_epoch();
        assert_eq!(syncs_of_read(), 1, "only the first write is covered");
    }

    // -- MME macro execution on subchannel 0 --

    /// Loads a one-instruction macro through the GPFIFO MME RAM registers and
    /// invokes it on subchannel 0 (methods >= 0xE00). The macro sets the
    /// method address from its first argument and sends the fetched second
    /// argument to it -- targeting `SyncpointAction`, so a successful
    /// interpreter round trip is observable as a syncpoint increment
    /// (C# `GPFifoClass.MmeStart`/`MmePushArgument`/`CallMme` with `_3dClass`
    /// as the target state).
    #[test]
    fn macro_on_subchannel_0_executes_against_threed() {
        let h = Harness::new();
        let id = 23_i32;
        let target_method = method_of(core::mem::offset_of!(ThreedClassState, syncpoint_action));

        // AddImmediate(R1 + 0) with assignment op 6
        // (MoveAndSetMaddrThenFetchAndSend) and the exit flag: sets the
        // method address from arg0, then sends the fetched FIFO argument.
        let instruction: i32 = 1 | (6 << 4) | 0x80 | (2 << 8) | (1 << 11);

        h.run_pushbuffer(&[
            // LoadMmeInstructionRamPointer (byte 0x114 -> method 0x45) = 0.
            inc_method(0, 0x45, 1),
            0,
            // LoadMmeInstructionRam (method 0x46): program + delay padding.
            non_inc_method(0, 0x46, 4),
            instruction,
            0,
            0,
            0,
            // LoadMmeStartAddressRamPointer (method 0x47) = 0.
            inc_method(0, 0x47, 1),
            0,
            // LoadMmeStartAddressRam (method 0x48): macro 0 starts at word 0.
            inc_method(0, 0x48, 1),
            0,
            // Invoke macro 0: 0xE00 (MmeStart, arg0 = target method) then
            // 0xE01 (MmePushArgument = syncpoint id; last call -> execute).
            inc_method(0, 0xE00, 2),
            target_method,
            id,
        ]);

        assert_eq!(
            h.context.synchronization().get_syncpoint_value(id as u32),
            1,
            "macro interpreter must send SyncpointAction to the 3D engine",
        );
    }

    /// Macros invoked on subchannels other than 0/3 are ignored (C#
    /// `GPFifoProcessor.Send` selects `null` state and skips execution).
    /// A macro that runs often enough to be compiled, on the actual engine.
    #[test]
    fn hot_macro_keeps_working_on_the_3d_engine() {
        const CALLS: i32 = 150;
        let h = Harness::new();
        let id = 24_i32;
        let target_method = method_of(core::mem::offset_of!(ThreedClassState, syncpoint_action));
        let scratch = 0x3400 / 4;

        let set_method = |imm: i32| 1 | (2 << 4) | (imm << 14);
        let send_r1 = 1 | (4 << 4) | (1 << 11);
        let mut words = vec![inc_method(0, 0x45, 1), 0, non_inc_method(0, 0x46, 6)];
        words.extend([
            // Scratch register = R1, then the syncpoint action = the argument.
            set_method(scratch),
            send_r1,
            set_method(target_method),
            1 | (3 << 4) | 0x80 | (1 << 8), // R1 = fetch, send zero
            send_r1,
            0,
        ]);
        words.extend([inc_method(0, 0x47, 2), 0, 0]);
        for call in 0..CALLS {
            words.extend([inc_method(0, 0xE00, 2), call, id]);
        }
        h.run_pushbuffer(&words);

        let threed = h.proc_ctx.threed.lock();
        assert_eq!(threed.read(scratch * 4), CALLS - 1);
        let synchronization = h.context.synchronization();
        assert_eq!(synchronization.get_syncpoint_value(id as u32), CALLS as u32);
        assert_eq!(synchronization.get_syncpoint_value(0), CALLS as u32);
    }

    /// Draws of the macros for indirect draws, whose parameters are `memory` in guest
    /// memory but `fetched` in the FIFO, as they were fetched without a flush.
    fn run_indirect_hle(
        name: crate::engine::mme::MacroHleFunctionName,
        topology: i32,
        (fetched, memory): ([i32; 4], [i32; 4]),
        written_by_gpu: bool,
    ) -> Vec<crate::null_renderer::recording::PipelineCall> {
        use crate::engine::mme::{FifoWord, MacroHleFunctionName};
        use crate::null_renderer::recording::{self, PipelineCall};

        let h = Harness::new();
        let va = VA_BASE + 0x2000;
        h.mm.write(va, &memory.map(i32::to_le_bytes).concat());
        if written_by_gpu {
            let address = h.mm.translate(va);
            let mut buffer_cache = h.proc_ctx.buffer_cache.lock();
            buffer_cache.create_buffer(address, 16, BufferStage::Compute);
            buffer_cache.get_buffer(address, 16, BufferStage::Compute, true);
        }

        let mut fifo: std::collections::VecDeque<FifoWord> = (va..)
            .step_by(4)
            .zip(fetched)
            .map(|(va, word)| FifoWord::new(va, word))
            .collect();
        let first_argument = if name == MacroHleFunctionName::AmpereDrawMeshTasksIndirect {
            fifo.pop_front().unwrap()
        } else {
            FifoWord::new(u64::MAX, topology)
        };

        let mut threed = h.proc_ctx.threed.lock();
        threed.set_ampere_mode(true);
        let mut guards = h.proc_ctx.lock_deps();
        let mut shared = crate::engine::mme::Mme2SharedState::new();
        let _ = recording::take();
        crate::engine::mme::macro_hle::execute_with_mme2(
            name,
            first_argument,
            &mut fifo,
            &mut threed,
            &mut guards.deps(),
            &mut shared,
        );
        recording::take()
            .into_iter()
            .filter(|call| matches!(call, PipelineCall::Draw { .. }))
            .collect()
    }

    #[test]
    fn indirect_draws_use_what_the_gpu_wrote() {
        use crate::engine::mme::MacroHleFunctionName;
        use crate::null_renderer::recording::PipelineCall;

        let params = ([3, 2, 7, 9], [6, 4, 1, 5]);
        let draw = |[vertex_count, instance_count, first_vertex, first_instance]: [i32; 4]| {
            vec![PipelineCall::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            }]
        };

        let name = MacroHleFunctionName::AmpereDrawArraysIndirect;
        // What was fetched is fine unless the GPU wrote it.
        assert_eq!(run_indirect_hle(name, 4, params, false), draw(params.0));
        assert_eq!(
            run_indirect_hle(name, 4, ([3, 0, 7, 9], params.1), false),
            []
        );
        // The host reads the buffer itself, and the null renderer does not record that.
        assert_eq!(run_indirect_hle(name, 4, params, true), []);
        // It can not do so for line loops.
        assert_eq!(run_indirect_hle(name, 2, params, true), draw(params.1));

        let name = MacroHleFunctionName::AmpereDrawMeshTasksIndirect;
        assert_eq!(
            run_indirect_hle(name, 0, params, false),
            draw([3, 1, 2, 0]),
            "count, first"
        );
        assert_eq!(run_indirect_hle(name, 0, params, true), draw([6, 1, 4, 0]));
    }

    #[test]
    fn macro_on_invalid_subchannel_is_ignored() {
        let h = Harness::new();
        // ImmdDataMethod on subchannel 4 at a macro offset: must not panic
        // and must not touch any engine.
        h.run_pushbuffer(&[method_header(SecOp::ImmdDataMethod, 4, 0xE00, 5)]);
    }

    // -- Fast inline-to-memory path (subchannel 2) --

    /// The GPFIFO fast-i2m path (`NonIncMethod` on `LoadInlineData`) routes a
    /// block of words to the standalone inline-to-memory engine, which copies
    /// them into guest memory (C# `GPFifoProcessor.TryFastI2mBufferUpdate` ->
    /// `InlineToMemoryClass`).
    #[test]
    fn i2m_inline_data_lands_in_guest_memory() {
        let h = Harness::new();
        let dst_va = VA_BASE + 0x500;

        use crate::engine::inline_to_memory::inline_to_memory_class_state::InlineToMemoryClassState;
        let line_length = method_of(core::mem::offset_of!(
            InlineToMemoryClassState,
            line_length_in
        ));
        let offset_out_upper = method_of(core::mem::offset_of!(
            InlineToMemoryClassState,
            offset_out_upper
        ));
        let launch = method_of(core::mem::offset_of!(InlineToMemoryClassState, launch_dma));
        // LoadInlineData must be the fast-path method offset 0x6D.
        assert_eq!(
            method_of(core::mem::offset_of!(
                InlineToMemoryClassState,
                load_inline_data
            )),
            0x6D
        );

        h.run_pushbuffer(&[
            inc_method(2, line_length, 2),
            8, // line_length_in
            1, // line_count
            inc_method(2, offset_out_upper, 2),
            (dst_va >> 32) as i32,
            (dst_va & 0xFFFF_FFFF) as i32,
            inc_method(2, launch, 1),
            1, // linear layout
            non_inc_method(2, 0x6D, 2),
            0x44332211,
            0x08070605_i32,
        ]);

        assert_eq!(
            h.mm.get_span(dst_va, 8, false),
            vec![0x11, 0x22, 0x33, 0x44, 0x05, 0x06, 0x07, 0x08],
        );
    }

    // -- Pushbuffer-driven draw (subchannel 0 full path) --

    /// A guest-style draw sequence through the production stack: pushbuffer
    /// words program the vertex-draw registers, then `DrawBegin`/`DrawEnd`.
    /// The writes flow guest registers -> dirty tracking -> `StateUpdater` ->
    /// GAL pipeline; the recording `NullPipeline` proves the draw and its
    /// topology reached the backend.
    #[test]
    fn pushbuffer_draw_reaches_the_backend_pipeline() {
        use crate::engine::threed::state_structs::VertexBufferDrawState;
        use crate::null_renderer::recording::{self, PipelineCall};
        use ryujinx_graphics_gal::PrimitiveTopology;

        let h = Harness::new();

        let vbds = core::mem::offset_of!(ThreedClassState, vertex_buffer_draw_state);
        let first = method_of(vbds + core::mem::offset_of!(VertexBufferDrawState, first));
        let draw_begin = method_of(core::mem::offset_of!(ThreedClassState, draw_begin));
        let draw_end = method_of(core::mem::offset_of!(ThreedClassState, draw_end));

        let _ = recording::take();
        h.run_pushbuffer(&[
            // VertexBufferDrawState: first = 0, count = 3.
            inc_method(0, first, 2),
            0,
            3,
            // DrawBegin: Triangles.
            inc_method(0, draw_begin, 1),
            4,
            // DrawEnd.
            inc_method(0, draw_end, 1),
            0,
        ]);

        let calls = recording::take();
        assert!(
            calls.contains(&PipelineCall::SetPrimitiveTopology(
                PrimitiveTopology::Triangles
            )),
            "DrawBegin programmed the host topology: {calls:?}",
        );
        assert!(
            calls.contains(&PipelineCall::Draw {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }),
            "the pushbuffer-driven DrawEnd reached the backend pipeline: {calls:?}",
        );
    }

    /// A pushbuffer-driven clear on subchannel 0: the `Clear` register write
    /// runs the full C# clear sequence and the color clear reaches the
    /// pipeline.
    #[test]
    fn pushbuffer_clear_reaches_the_backend_pipeline() {
        use crate::null_renderer::recording::{self, PipelineCall};

        let h = Harness::new();

        let clear = method_of(core::mem::offset_of!(ThreedClassState, clear));

        let _ = recording::take();
        // Component mask 0xf, target 0.
        h.run_pushbuffer(&[inc_method(0, clear, 1), 0xf << 2]);

        let calls = recording::take();
        assert!(
            calls.iter().any(|call| matches!(
                call,
                PipelineCall::ClearColor {
                    index: 0,
                    component_mask: 0xf,
                    ..
                }
            )),
            "the pushbuffer-driven clear reached the backend pipeline: {calls:?}",
        );
    }

    // -- Inline UBO bind / update inside LockedChannelContext::write_subchannel0_packets --

    /// What a burst returns that did not have to stop for another channel.
    const fn consumed(consumed: usize) -> PacketBurst {
        PacketBurst {
            consumed,
            released: false,
        }
    }

    /// Several draws with register writes, clears and semaphore releases between them are
    /// made by a single `write_subchannel0_packets` pass, with the same result as if each
    /// method had been written on its own.
    #[test]
    fn locked_write_subchannel0_packets_makes_draws_matching_write_subchannel() {
        use crate::engine::threed::state_structs::VertexBufferDrawState;
        use crate::null_renderer::recording::{self, PipelineCall};

        let method = |offset: usize| method_of(offset);
        let draw_state = core::mem::offset_of!(ThreedClassState, vertex_buffer_draw_state);
        let first = method(draw_state + core::mem::offset_of!(VertexBufferDrawState, first));
        let draw_begin = method(core::mem::offset_of!(ThreedClassState, draw_begin));
        let draw_end = method(core::mem::offset_of!(ThreedClassState, draw_end));
        let draw_arrays = method(core::mem::offset_of!(
            ThreedClassState,
            draw_vertex_array_begin_end_instance_first
        ));
        let rt_mask = method(core::mem::offset_of!(ThreedClassState, rt_color_mask));
        let semaphore = method(core::mem::offset_of!(ThreedClassState, semaphore_address));
        let clear = method(core::mem::offset_of!(ThreedClassState, clear));
        let instanced = method(core::mem::offset_of!(
            ThreedClassState,
            vertex_buffer_instanced
        ));
        let vertex_buffer = method(core::mem::offset_of!(ThreedClassState, vertex_buffer_state));

        let semaphore_va = VA_BASE + 0x200;
        let ampere_va = VA_BASE + 0x300;
        let vertex_va = VA_BASE + 0x400;
        // Each packet writes to increasing methods.
        let packets: &[(i32, &[i32])] = &[
            (first, &[0, 3]),
            (draw_begin, &[4]),
            (rt_mask, &[0x1111, 0x0011]),
            (draw_end, &[0]),
            // Ends a draw and begins the next one, which only the count changes for.
            (draw_begin, &[4]),
            (first + 1, &[30]),
            (draw_end, &[0, 5]),
            (
                semaphore,
                &[(semaphore_va >> 32) as i32, semaphore_va as i32, 0x77, 0],
            ),
            (
                0x56,
                &[0x99, 0, ampere_va as i32, (ampere_va >> 32) as i32, 0],
            ),
            (draw_end, &[0]),
            (clear, &[0xf << 2]),
            // Triangles, 9 vertices starting at 1.
            (draw_arrays, &[(4 << 28) | (9 << 16) | 1]),
            // Instances, which are only drawn once their number is known.
            (instanced, &[1]),
            (
                vertex_buffer,
                &[
                    (1 << 12) | 16,
                    (vertex_va >> 32) as i32,
                    vertex_va as i32,
                    1,
                ],
            ),
            (draw_begin, &[4]),
            (draw_end, &[0]),
            (draw_begin, &[4 | (1 << 26)]),
            (draw_end, &[0]),
            (draw_begin, &[4]),
            (draw_end, &[0]),
        ];
        let words: Vec<i32> = packets
            .iter()
            .flat_map(|&(method, data)| {
                let header = inc_method(0, method, data.len() as i32);
                std::iter::once(header).chain(data.iter().copied())
            })
            .collect();

        let fast = Harness::new();
        let slow = Harness::new();
        let _ = recording::take();
        {
            let context = LockedChannelContext::new(&fast.proc_ctx);
            assert_eq!(
                context.write_subchannel0_packets(&words, &mut GPFifoClass::new()),
                consumed(words.len())
            );
            context.perform_deferred_draws();
        }
        let fast_calls = recording::take();
        {
            let context = LockedChannelContext::new(&slow.proc_ctx);
            let mut fifo = GPFifoClass::new();
            for &(method, data) in packets {
                for (index, &value) in data.iter().enumerate() {
                    context.write_subchannel(0, (method + index as i32) * 4, value, &mut fifo);
                }
            }
            context.perform_deferred_draws();
        }
        let slow_calls = recording::take();
        assert_eq!(fast_calls, slow_calls);

        let draws: Vec<_> = fast_calls
            .iter()
            .filter_map(|call| match call {
                PipelineCall::Draw {
                    vertex_count,
                    instance_count,
                    first_vertex,
                    ..
                } => Some((*vertex_count, *instance_count, *first_vertex)),
                _ => None,
            })
            .collect();
        assert_eq!(
            draws,
            [
                (3, 1, 0),
                (30, 1, 0),
                (30, 1, 0),
                (9, 1, 1),
                (30, 2, 0),
                (30, 1, 0)
            ]
        );
        for h in [&fast, &slow] {
            assert_eq!(h.read_u32(semaphore_va), 0x77);
            assert_eq!(h.read_u32(ampere_va), 0x99);
        }
        let fast_td = fast.proc_ctx.threed.lock();
        let slow_td = slow.proc_ctx.threed.lock();
        for offset in (0..core::mem::size_of::<ThreedClassState>() as i32).step_by(4) {
            assert_eq!(fast_td.read(offset), slow_td.read(offset), "{offset:#x}");
        }
    }

    /// A blocked channel has to go on as soon as its semaphore is released, even if the
    /// same burst of packets goes on to overwrite it.
    #[test]
    fn bursts_stop_for_channels_that_wait_for_a_semaphore() {
        let h = Harness::new();
        let other = ChannelProcessorContext::new(
            Arc::clone(&h.context),
            Arc::new(GpuChannel::new(Arc::clone(&h.device))),
            Arc::clone(&h.mm),
            Arc::clone(&h.proc_ctx.physical_memory),
        );
        let semaphore = VA_BASE + 0x200;
        let seen = VA_BASE + 0x240;
        let high = |va: u64| (va >> 32) as i32;
        let low = |va: u64| va as i32;

        let push = |processor: &Arc<ChannelProcessorContext<NullRenderer>>, words: Vec<i32>| {
            let processor: Arc<dyn FifoProcessor> =
                Arc::<ChannelProcessorContext<NullRenderer>>::clone(processor);
            h.device.push_host_command_buffer(processor, words);
        };
        // Waits for each of the values, and copies the semaphore right after that.
        let copy = method_of(core::mem::offset_of!(DmaClassState, offset_in_upper));
        let launch = method_of(core::mem::offset_of!(DmaClassState, launch_dma));
        push(
            &other,
            [1, 2, 3]
                .into_iter()
                .flat_map(|value| {
                    let target = seen + value as u64 * 4;
                    [
                        inc_method(0, 0x10 / 4, 4),
                        high(semaphore),
                        low(semaphore),
                        value,
                        1, // Acquire if equal
                        inc_method(4, copy, 8),
                        high(semaphore),
                        low(semaphore),
                        high(target),
                        low(target),
                        0,
                        0,
                        4, // line_length_in
                        1, // line_count
                        inc_method(4, launch, 1),
                        2 | (1 << 7) | (1 << 8), // Linear copy
                    ]
                })
                .collect(),
        );
        let address = method_of(core::mem::offset_of!(ThreedClassState, semaphore_address));
        let rt_mask = method_of(core::mem::offset_of!(ThreedClassState, rt_color_mask));
        push(
            &h.proc_ctx,
            [1, 2, 3, 4]
                .into_iter()
                .flat_map(|value| {
                    [
                        inc_method(0, address, 4),
                        high(semaphore),
                        low(semaphore),
                        value,
                        1 << 28, // Release of 4 bytes
                        inc_method(0, rt_mask, 1),
                        value,
                    ]
                })
                .collect(),
        );

        while h.device.wait_for_commands() {
            h.device
                .dispatch_calls(&|| h.context.run_deferred_actions());
        }
        // It would have been overwritten if the channel only went on after the timeout.
        for value in 1..=3 {
            let address = seen + u64::from(value) * 4;
            assert_eq!(h.read_u32(address), value, "acquire of {value}");
        }
        assert_eq!(h.read_u32(semaphore), 4);
    }

    /// A multi-packet subchannel-0 burst interleaving ordinary register writes,
    /// inline `UNIFORM_BUFFER_UPDATE_DATA`, and `UNIFORM_BUFFER_BIND_*` across
    /// shader stages executes in a single `write_subchannel0_packets` pass and
    /// leaves `BufferManager`, `ThreedClassState`, and guest UBO memory
    /// identical to per-method `write_subchannel` dispatch.
    #[test]
    fn locked_write_subchannel0_packets_inlines_ubo_binds_matching_write_subchannel() {
        let fast = Harness::new();
        let slow = Harness::new();

        let ub = method_of(core::mem::offset_of!(
            ThreedClassState,
            uniform_buffer_state
        ));
        let ubo_data = method_of(core::mem::offset_of!(
            ThreedClassState,
            uniform_buffer_update_data
        ));
        let bind_vs = method_of(core::mem::offset_of!(
            ThreedClassState,
            uniform_buffer_bind_vertex
        ));
        let bind_gs = method_of(core::mem::offset_of!(
            ThreedClassState,
            uniform_buffer_bind_geometry
        ));
        let bind_fs = method_of(core::mem::offset_of!(
            ThreedClassState,
            uniform_buffer_bind_fragment
        ));
        let rt_mask = method_of(core::mem::offset_of!(ThreedClassState, rt_color_mask));
        let syncpoint = method_of(core::mem::offset_of!(ThreedClassState, syncpoint_action));

        let va_a = VA_BASE + 0x1000;
        let va_b = VA_BASE + 0x2000;

        let fast_ctx = LockedChannelContext::new(&fast.proc_ctx);
        // Plain-only burst must stay lazy and not lock shared caches.
        let mut fast_fifo = GPFifoClass::new();
        let plain_burst = [inc_method(0, rt_mask, 2), 0x0F, 0x05];
        assert_eq!(
            fast_ctx.write_subchannel0_packets(&plain_burst, &mut fast_fifo),
            consumed(plain_burst.len())
        );
        assert!(fast_ctx.shared_caches.borrow().is_none());

        let mut slow_fifo = GPFifoClass::new();
        slow.proc_ctx
            .write_subchannel(0, rt_mask * 4, 0x0F, &mut slow_fifo);
        slow.proc_ctx
            .write_subchannel(0, (rt_mask + 1) * 4, 0x05, &mut slow_fifo);

        // Interleaved plain writes + inline CB update + UBO binds + trailing
        // SyncpointAction.
        let setup_words = [
            inc_method(0, ub, 4),
            0x100,
            (va_a >> 32) as i32,
            va_a as i32,
            0,
            non_inc_method(0, ubo_data, 2),
            0x1122_3344,
            0x5566_7788,
            method_header(SecOp::ImmdDataMethod, 0, bind_vs, 0x21),
            inc_method(0, rt_mask + 2, 1),
            0x0A,
            inc_method(0, ub, 3),
            0x200,
            (va_b >> 32) as i32,
            va_b as i32,
            inc_method(0, bind_fs, 1),
            0x31,
            non_inc_method(0, bind_gs, 2),
            0x41,
            0x51,
        ];
        let mut full_words = setup_words.to_vec();
        full_words.extend_from_slice(&[inc_method(0, syncpoint, 1), 4]);

        // Single pass must consume every setup word and stop right before SyncpointAction.
        assert_eq!(
            fast_ctx.write_subchannel0_packets(&full_words, &mut fast_fifo),
            consumed(setup_words.len())
        );
        assert!(fast_ctx.shared_caches.borrow().is_some());
        fast_ctx.flush_ubo_dirty();
        drop(fast_ctx);

        // Reference per-method dispatch on `slow`.
        for (off, val) in [
            (ub, 0x100),
            (ub + 1, (va_a >> 32) as i32),
            (ub + 2, va_a as i32),
            (ub + 3, 0),
        ] {
            slow.proc_ctx
                .write_subchannel(0, off * 4, val, &mut slow_fifo);
        }
        slow.proc_ctx
            .constant_buffer_update(&[0x1122_3344, 0x5566_7788]);
        for (off, val) in [
            (bind_vs, 0x21),
            (rt_mask + 2, 0x0A),
            (ub, 0x200),
            (ub + 1, (va_b >> 32) as i32),
            (ub + 2, va_b as i32),
            (bind_fs, 0x31),
            (bind_gs, 0x41),
            (bind_gs, 0x51),
        ] {
            slow.proc_ctx
                .write_subchannel(0, off * 4, val, &mut slow_fifo);
        }
        slow.proc_ctx.flush_ubo_dirty();

        // Compare ThreedClassState registers, BufferManager bindings, and guest UBO memory.
        let fast_td = fast.proc_ctx.threed.lock();
        let slow_td = slow.proc_ctx.threed.lock();
        let reg_count = core::mem::size_of::<ThreedClassState>() / 4;
        for reg in 0..reg_count {
            assert_eq!(
                fast_td.read((reg * 4) as i32),
                slow_td.read((reg * 4) as i32),
                "register {reg:#x} mismatch",
            );
        }
        drop(fast_td);
        drop(slow_td);

        let fast_bm = fast.proc_ctx.buffer_manager.lock();
        let slow_bm = slow.proc_ctx.buffer_manager.lock();
        for stage in 0..5 {
            assert_eq!(
                fast_bm.get_graphics_uniform_buffer_use_mask(stage),
                slow_bm.get_graphics_uniform_buffer_use_mask(stage),
                "stage {stage} UBO use mask mismatch",
            );
            for slot in 0..crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
                assert_eq!(
                    fast_bm.get_graphics_uniform_buffer_address(stage, slot),
                    slow_bm.get_graphics_uniform_buffer_address(stage, slot),
                    "stage {stage} slot {slot} UBO addr mismatch",
                );
            }
        }
        assert_ne!(
            fast_bm.get_graphics_uniform_buffer_use_mask(0) & (1 << 2),
            0
        );
        assert_ne!(
            fast_bm.get_graphics_uniform_buffer_use_mask(4) & (1 << 3),
            0
        );
        assert_eq!(
            fast.mm.get_span(va_a, 8, false),
            slow.mm.get_span(va_a, 8, false)
        );
        assert_eq!(
            fast.mm.get_span(va_a, 8, false),
            [0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55]
        );
    }

    /// Even while a deferred instanced draw is pending, an interleaved
    /// subchannel-0 burst with `UNIFORM_BUFFER_BIND_*` and register writes
    /// executes in a single `write_subchannel0_packets` pass with identical
    /// `BufferManager`, `ThreedClassState`, and deferred-draw behavior to
    /// per-method `write_subchannel`.
    #[test]
    fn locked_write_subchannel0_packets_with_deferred_draw_pending_matches_write_subchannel() {
        use crate::engine::threed::state_structs::{VertexBufferDrawState, VertexBufferState};
        use crate::null_renderer::recording::{self, PipelineCall};

        let fast = Harness::new();
        let slow = Harness::new();

        let vb_inst = method_of(core::mem::offset_of!(
            ThreedClassState,
            vertex_buffer_instanced
        ));
        let vb_state = method_of(core::mem::offset_of!(ThreedClassState, vertex_buffer_state));
        let vb_end = method_of(core::mem::offset_of!(
            ThreedClassState,
            vertex_buffer_end_address
        ));
        let vbds = core::mem::offset_of!(ThreedClassState, vertex_buffer_draw_state);
        let first = method_of(vbds + core::mem::offset_of!(VertexBufferDrawState, first));
        let draw_begin = method_of(core::mem::offset_of!(ThreedClassState, draw_begin));
        let draw_end = method_of(core::mem::offset_of!(ThreedClassState, draw_end));
        let ub = method_of(core::mem::offset_of!(
            ThreedClassState,
            uniform_buffer_state
        ));
        let bind_vs = method_of(core::mem::offset_of!(
            ThreedClassState,
            uniform_buffer_bind_vertex
        ));
        let bind_fs = method_of(core::mem::offset_of!(
            ThreedClassState,
            uniform_buffer_bind_fragment
        ));
        let rt_mask = method_of(core::mem::offset_of!(ThreedClassState, rt_color_mask));

        assert_eq!(core::mem::offset_of!(VertexBufferState, control), 0);
        assert_eq!(core::mem::offset_of!(VertexBufferState, divisor), 12);

        let vb_va = VA_BASE + 0x400;
        let vb_end_va = vb_va + 0xFF;
        let arm_deferred = [
            inc_method(0, vb_inst, 1),
            1,
            inc_method(0, vb_state, 4),
            (1 << 12) | 16, // enable | stride=16
            (vb_va >> 32) as i32,
            vb_va as i32,
            1, // divisor=1 -> instanced draw!
            inc_method(0, vb_end, 2),
            (vb_end_va >> 32) as i32,
            vb_end_va as i32,
            inc_method(0, first, 2),
            0,
            6,
            inc_method(0, draw_begin, 1),
            4,
            inc_method(0, draw_end, 1),
            0,
        ];

        // Arm an identical pending deferred instanced draw on both harnesses.
        let _ = recording::take();
        fast.run_pushbuffer(&arm_deferred);
        slow.run_pushbuffer(&arm_deferred);
        assert!(fast.proc_ctx.threed.lock().has_deferred_draws());
        assert!(slow.proc_ctx.threed.lock().has_deferred_draws());

        let ubo_va = VA_BASE + 0x3000;
        let burst = [
            inc_method(0, rt_mask, 1),
            0x0C,
            inc_method(0, ub, 3),
            0x100,
            (ubo_va >> 32) as i32,
            ubo_va as i32,
            method_header(SecOp::ImmdDataMethod, 0, bind_vs, 0x11),
            inc_method(0, bind_fs, 1),
            0x21,
            inc_method(0, rt_mask + 1, 1),
            0x03,
        ];

        // Fast path: one `write_subchannel0_packets` pass.
        {
            let fast_ctx = LockedChannelContext::new(&fast.proc_ctx);
            assert_eq!(
                fast_ctx.write_subchannel0_packets(&burst, &mut GPFifoClass::new()),
                consumed(burst.len())
            );
        }

        // Reference path: per-method `write_subchannel`.
        let mut fifo = GPFifoClass::new();
        for (off, val) in [
            (rt_mask, 0x0C),
            (ub, 0x100),
            (ub + 1, (ubo_va >> 32) as i32),
            (ub + 2, ubo_va as i32),
            (bind_vs, 0x11),
            (bind_fs, 0x21),
            (rt_mask + 1, 0x03),
        ] {
            slow.proc_ctx.write_subchannel(0, off * 4, val, &mut fifo);
        }

        // Both still hold the pending deferred draw and identical register/UBO state.
        {
            let fast_td = fast.proc_ctx.threed.lock();
            let slow_td = slow.proc_ctx.threed.lock();
            assert!(fast_td.has_deferred_draws());
            assert!(slow_td.has_deferred_draws());
            let reg_count = core::mem::size_of::<ThreedClassState>() / 4;
            for reg in 0..reg_count {
                assert_eq!(
                    fast_td.read((reg * 4) as i32),
                    slow_td.read((reg * 4) as i32),
                    "register {reg:#x} mismatch",
                );
            }
        }
        {
            let fast_bm = fast.proc_ctx.buffer_manager.lock();
            let slow_bm = slow.proc_ctx.buffer_manager.lock();
            for stage in 0..5 {
                assert_eq!(
                    fast_bm.get_graphics_uniform_buffer_use_mask(stage),
                    slow_bm.get_graphics_uniform_buffer_use_mask(stage),
                );
                for slot in 0..crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
                    assert_eq!(
                        fast_bm.get_graphics_uniform_buffer_address(stage, slot),
                        slow_bm.get_graphics_uniform_buffer_address(stage, slot),
                    );
                }
            }
        }

        // Draining the deferred draw on each produces the exact same host draw.
        let _ = recording::take();
        LockedChannelContext::new(&fast.proc_ctx).perform_deferred_draws();
        let fast_calls = recording::take();
        slow.proc_ctx.perform_deferred_draws();
        let slow_calls = recording::take();
        assert!(
            fast_calls.contains(&PipelineCall::Draw {
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }),
            "fast deferred draw emitted: {fast_calls:?}"
        );
        assert_eq!(fast_calls, slow_calls);
    }

    /// `LockedChannelContext::write_subchannel0_batch` lazily borrows buffer
    /// deps for `UNIFORM_BUFFER_BIND_*` and adds the others for a full-deps
    /// register (`DrawBegin`/`DrawEnd`) in the same batch without hitting a
    /// `RefCell` double-borrow panic.
    #[test]
    fn locked_write_subchannel0_batch_extends_lazy_deps_for_full_deps_write() {
        let h = Harness::new();
        let ub = method_of(core::mem::offset_of!(
            ThreedClassState,
            uniform_buffer_state
        ));
        let bind_vs = method_of(core::mem::offset_of!(
            ThreedClassState,
            uniform_buffer_bind_vertex
        ));
        let draw_end = method_of(core::mem::offset_of!(ThreedClassState, draw_end));

        let ctx = LockedChannelContext::new(&h.proc_ctx);
        let mut fifo = GPFifoClass::new();
        let ubo_va = VA_BASE + 0x1000;
        ctx.write_subchannel0_batch(
            ub,
            false,
            false,
            &[0x100, (ubo_va >> 32) as i32, ubo_va as i32],
            &mut fifo,
        );
        // Bind UBO via batch (borrows LazyPacketDeps), then transition to a
        // full-deps register (`draw_end` -> `draw_begin`) in another batch.
        ctx.write_subchannel0_batch(bind_vs, true, false, &[0x11, 0x21], &mut fifo);
        // `draw_end` (0x1614) is immediately followed by `draw_begin` (0x1618);
        // start at `draw_end - 1` (plain) -> `draw_end` (full deps) -> `draw_begin` (full deps).
        ctx.write_subchannel0_batch(draw_end - 1, false, false, &[0, 0, 4], &mut fifo);
        // Directly verify that `LazyPacketDeps` can switch between both kinds, and
        // drops all `RefMut`s so `with_threed_and_deps` can borrow cleanly while
        // shared caches stay locked.
        {
            let mut gfx = ctx.gfx.borrow_mut();
            let GraphicsGuards {
                buffer_manager,
                texture_manager,
                texture_pool_cache,
                sampler_pool_cache,
                ..
            } = &mut *gfx;
            let mut fast_deps = LazyPacketDeps::new(
                &ctx,
                buffer_manager,
                texture_manager,
                texture_pool_cache,
                sampler_pool_cache,
            );
            let _ = fast_deps.get();
            assert!(fast_deps.full().is_some());
            let _ = fast_deps.get();
            drop(fast_deps);
            drop(gfx);
            ctx.with_threed_and_deps(|td, deps| {
                td.write(draw_end * 4, 0, Some(&mut fifo), deps);
            });
            assert!(ctx.shared_caches.borrow().is_some());
        }
        drop(ctx);

        let bm = h.proc_ctx.buffer_manager.lock();
        assert_ne!(bm.get_graphics_uniform_buffer_use_mask(0) & (1 << 1), 0);
        assert_ne!(bm.get_graphics_uniform_buffer_use_mask(0) & (1 << 2), 0);
    }

    // -- Trait-object requirements --

    #[test]
    fn context_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ChannelProcessorContext<NullRenderer>>();
    }

    // -- Wave 12C release-mode micro-benchmark (run with `--ignored --nocapture`) --

    /// Encodes one 96-bit Ampere `MMEv2` VLIW instruction (unconditional, ALU1 idle).
    #[allow(clippy::too_many_arguments)]
    fn bench_mme2_inst(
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
        let bits: u128 = u128::from(end_next)
            | (u128::from(REG_ZERO) << 5)
            | (u128::from(alu0_op) << 10)
            | (u128::from(alu0_dst) << 15)
            | (u128::from(alu0_src0) << 20)
            | (u128::from(alu0_src1) << 25)
            | (u128::from(imm0) << 30)
            | (u128::from(REG_ZERO) << 51)
            | (u128::from(REG_ZERO) << 56)
            | (u128::from(REG_ZERO) << 61)
            | (u128::from(imm1) << 66)
            | (u128::from(out0_mthd) << 82)
            | (u128::from(out0_emit) << 85);
        [
            (bits >> 64) as u32 as i32,
            (bits >> 32) as u32 as i32,
            bits as u32 as i32,
        ]
    }

    /// Loads raw macro words into GPFIFO macro RAM at `start_pos` and binds `slot`.
    fn bench_load_macro(
        h: &Harness,
        locked: &LockedChannelContext<'_, NullRenderer>,
        slot: i32,
        start_pos: i32,
        words: &[i32],
    ) {
        let mut pb = Vec::with_capacity(words.len() + 8);
        // LOAD_MME_INSTRUCTION_RAM_POINTER (0x114 -> method 0x45)
        pb.push(inc_method(0, 0x114 / 4, 1));
        pb.push(start_pos);
        // LOAD_MME_INSTRUCTION_RAM (0x118 -> method 0x46), NonInc
        pb.push(non_inc_method(0, 0x118 / 4, words.len() as i32));
        pb.extend_from_slice(words);
        // LOAD_MME_START_ADDRESS_RAM_POINTER (0x11C -> 0x47) + RAM (0x120 -> 0x48)
        pb.push(inc_method(0, 0x11C / 4, 2));
        pb.push(slot);
        pb.push(start_pos);
        h.proc_ctx
            .channel
            .process_command_buffer_typed(PUSHBUF_VA, &pb, locked);
    }

    #[test]
    #[ignore = "micro-benchmark; run in release mode with --ignored --nocapture"]
    fn bench_w12c_sub0_and_mme_streams() {
        use crate::engine::SetMmeShadowRamControlMode;
        use crate::engine::threed::state_structs::VertexBufferDrawState;
        use std::time::Instant;

        let one_inc =
            |sub: i32, method: i32, count: i32| method_header(SecOp::OneInc, sub, method, count);
        let immd = |sub: i32, method: i32, val: i32| {
            method_header(SecOp::ImmdDataMethod, sub, method, val)
        };

        // ------------------------------------------------------------------
        // Benchmark 1: BotW-style Switch 1 sub0 mixed register/UBO/VB_ELEMENT stream
        // ------------------------------------------------------------------
        {
            let h = Harness::new();
            let locked = LockedChannelContext::new(&h.proc_ctx);
            locked.set_shadow_ram_control(SetMmeShadowRamControlMode::MethodTrackWithFilter as i32);

            let vb = method_of(core::mem::offset_of!(ThreedClassState, vertex_buffer_state));
            let vp = method_of(core::mem::offset_of!(ThreedClassState, viewport_transform));
            let sc = method_of(core::mem::offset_of!(ThreedClassState, scissor_state));
            let rt_mask = method_of(core::mem::offset_of!(ThreedClassState, rt_color_mask));
            let ub = method_of(core::mem::offset_of!(
                ThreedClassState,
                uniform_buffer_state
            ));
            let ubo_data = method_of(core::mem::offset_of!(
                ThreedClassState,
                uniform_buffer_update_data
            ));
            let bind_vs = method_of(core::mem::offset_of!(
                ThreedClassState,
                uniform_buffer_bind_vertex
            ));
            let bind_fs = method_of(core::mem::offset_of!(
                ThreedClassState,
                uniform_buffer_bind_fragment
            ));
            let blend_common =
                method_of(core::mem::offset_of!(ThreedClassState, blend_enable_common));
            let depth_en = method_of(core::mem::offset_of!(ThreedClassState, depth_test_enable));
            let depth_wr = method_of(core::mem::offset_of!(ThreedClassState, depth_write_enable));
            let cull_en = method_of(core::mem::offset_of!(ThreedClassState, face_state));
            let vb_u16 = method_of(core::mem::offset_of!(ThreedClassState, vb_element_u16));

            let va0 = VA_BASE + 0x1000;
            let va1 = VA_BASE + 0x2000;
            let mut pb = Vec::new();
            for draw in 0..100i32 {
                let va = if (draw & 1) == 0 { va0 } else { va1 };
                // 4-word VB state (alternating to test both changing & redundant writes).
                pb.extend_from_slice(&[
                    inc_method(0, vb, 4),
                    (1 << 12) | 32,
                    (va >> 32) as i32,
                    (va + ((draw & 3) as u64) * 64) as i32,
                    0,
                ]);
                // 6-word viewport (mostly redundant).
                pb.extend_from_slice(&[
                    inc_method(0, vp, 6),
                    0x4420_0000_u32 as i32,
                    0x43B4_0000_u32 as i32,
                    0x3F00_0000_u32 as i32,
                    0x4420_0000_u32 as i32,
                    0x43B4_0000_u32 as i32,
                    0x3F00_0000_u32 as i32,
                ]);
                // 4-word scissor + RT mask + Immd toggles.
                pb.extend_from_slice(&[
                    inc_method(0, sc, 4),
                    1,
                    0,
                    1280,
                    720,
                    inc_method(0, rt_mask, 4),
                    0x1111,
                    0x1111,
                    0x1111,
                    0x1111,
                    immd(0, depth_en, 1),
                    immd(0, depth_wr, draw & 1),
                    immd(0, cull_en, 1),
                    immd(0, blend_common, draw & 1),
                ]);
                // Inline UBO update + VS/FS UBO binds.
                pb.extend_from_slice(&[
                    inc_method(0, ub, 4),
                    0x200,
                    (va >> 32) as i32,
                    va as i32,
                    0,
                    non_inc_method(0, ubo_data, 8),
                    draw,
                    draw + 1,
                    draw + 2,
                    draw + 3,
                    0x3F80_0000,
                    0,
                    0,
                    0x3F80_0000,
                    immd(0, bind_vs, 0x31),
                    immd(0, bind_fs, 0x41),
                ]);
                // Inline index stream burst on every 4th draw.
                if (draw & 3) == 0 {
                    pb.extend_from_slice(&[
                        non_inc_method(0, vb_u16, 6),
                        0x0001_0000,
                        0x0003_0002,
                        0x0005_0004,
                        0x0007_0006,
                        0x0009_0008,
                        0x000B_000A,
                    ]);
                }
            }

            // Warm up.
            for _ in 0..20 {
                h.proc_ctx
                    .channel
                    .process_command_buffer_typed(PUSHBUF_VA, &pb, &locked);
            }
            let iters = 2_000usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                h.proc_ctx
                    .channel
                    .process_command_buffer_typed(PUSHBUF_VA, &pb, &locked);
            }
            let dt = t0.elapsed();
            let total_draws = (iters * 100) as f64;
            let total_words = (iters * pb.len()) as f64;
            eprintln!(
                "[bench-w12c] sub0_botw_stream: {:.2}ms ({:.1} ns/draw, {:.2} ns/word, {} words)",
                dt.as_secs_f64() * 1e3,
                dt.as_nanos() as f64 / total_draws,
                dt.as_nanos() as f64 / total_words,
                iters * pb.len(),
            );
        }

        // ------------------------------------------------------------------
        // Benchmark 2: MKW-style Switch 2 Ampere sub0 + root-table + MME2 HLEs
        // ------------------------------------------------------------------
        {
            let h = Harness::new();
            let locked = LockedChannelContext::new(&h.proc_ctx);
            // Switch channel to Ampere (`0xC797`) via SetObject (`0x00`).
            h.proc_ctx.channel.process_command_buffer_typed(
                PUSHBUF_VA,
                &[inc_method(0, 0, 1), 0xC797],
                &locked,
            );
            locked.set_shadow_ram_control(SetMmeShadowRamControlMode::MethodTrackWithFilter as i32);

            // Real NVN2 HLE macro code (matches AMPERE_TABLE hashes).
            const SLOT_01_BIND_UBO: &[u32] = &[
                0x00000003, 0x1d200000, 0x31c28300, 0x00000003, 0x1d100000, 0x31c18300, 0x00000023,
                0x18c02001, 0xf45c6700, 0x00000003, 0x18c00148, 0x0b900300, 0x00001203, 0x18c00510,
                0x0ba0c300, 0x00000003, 0x18c00120, 0x0810c300, 0x00000003, 0x002f8000, 0x72100300,
                0x00000003, 0x18c00000, 0x061c7f00, 0x00000003, 0x18c00000, 0x040c7f00, 0x0000003f,
                0x18c00400, 0x345c6700, 0x00386383, 0x18c000a3, 0x058c4300, 0x20200003, 0x03c00040,
                0x058c4300, 0x00000003, 0x18c00000, 0xf2400300, 0x00042413, 0x18c00318, 0x0bac4301,
                0x00200007, 0x18c004e0, 0x01ac4300, 0x00000003, 0x18c00000, 0x318c0301, 0x00000003,
                0x18c00000, 0x318c0300,
            ];
            const SLOT_0E_UPD_UB: &[u32] = &[
                0x0000150f, 0x1907814f, 0x39908300, 0x00000003, 0x18c00000, 0x3010fb00, 0x10586383,
                0x00c00046, 0x038c4301, 0x00200003, 0x18c008c0, 0x038c4300,
            ];
            const SLOT_04_BIND_SHADER: &[u32] = &[
                0x00000003, 0x5c110001, 0x31c00300, 0x00000003, 0x1c400140, 0x32228300, 0x00000000,
                0x1a0a4000, 0x70507b00, 0x00000003, 0x18c02400, 0x008c7700, 0x00001407, 0x2220014b,
                0x31907b00, 0x0000140f, 0x22100140, 0xb2218300, 0x00000003, 0x1d300000, 0x31c38300,
                0x00000001, 0x05c7c000, 0x31c28300, 0x00000003, 0x18c00000, 0x0e4c7f00, 0x00000003,
                0x18c00000, 0x0c3c7f00, 0x00000000, 0x20030000, 0x0a2c7f00, 0x00000003, 0x18c02400,
                0x300c7700, 0x00046017, 0x18c0041e, 0x0bac4300, 0x20208c00, 0xf8c40046, 0x0f8c4300,
                0x0c206383, 0x18c0003a, 0x4b8c4300, 0x01400003, 0x18c00000, 0x718c0300, 0x20208c00,
                0xd8c40046, 0x0d8c4300, 0x00042413, 0x18c0031f, 0x0bac4300, 0x00a00003, 0x18c00004,
                0x718c0300, 0x0004200f, 0x18c0041e, 0x0bac4300, 0x00200003, 0x18c00048, 0x0b8c4300,
                0x00042003, 0x18c0041e, 0x0bac4301, 0x00200007, 0x18c0041e, 0x0bac4300, 0x00000003,
                0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
            ];
            const SLOT_34_DRAM1: &[u32] = &[
                0x00000003, 0x18c00000, 0x3bcc7f01, 0x00000003, 0x18c00000, 0x318c0300,
            ];
            const SLOT_46_NOOP: &[u32] = &[
                0x00000003, 0x18c00000, 0x31cc0301, 0x00000003, 0x18c00000, 0x318c0300,
            ];
            const SLOT_4B_VATTRIBS: &[u32] = &[
                0x00000003, 0x1a0f8153, 0x31c10300, 0x00000103, 0x18c00e90, 0x31b00300, 0x00185160,
                0x41088000, 0xb02c5f00, 0x40600003, 0x18c00000, 0x318c0300, 0x00001530, 0x59c7e400,
                0x301c6f00, 0x00000003, 0x18c00000, 0xb01c5f00, 0x20200003, 0x00c00000, 0x300c0300,
                0x00000003, 0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
            ];
            const SLOT_17_BLEND_SWIZZLE: &[u32] = &[
                0x0d145387, 0x18c00538, 0x31c00300, 0x20200230, 0x18c40021, 0x018c4300, 0x20200200,
                0x18c40022, 0x018c4300, 0x00540250, 0x18c40559, 0xb18c0300, 0x20200260, 0x18c40027,
                0x018c4301, 0x00200003, 0x18c00024, 0x018c4300,
            ];

            let to_i32 = |s: &[u32]| -> Vec<i32> { s.iter().map(|&w| w as i32).collect() };
            let mut pos = 0i32;
            for &(slot, words) in &[
                (0x01, SLOT_01_BIND_UBO),
                (0x0E, SLOT_0E_UPD_UB),
                (0x04, SLOT_04_BIND_SHADER),
                (0x34, SLOT_34_DRAM1),
                (0x46, SLOT_46_NOOP),
                (0x4B, SLOT_4B_VATTRIBS),
                (0x17, SLOT_17_BLEND_SWIZZLE),
            ] {
                let w = to_i32(words);
                bench_load_macro(&h, &locked, slot, pos, &w);
                pos += (words.len() / 3) as i32;
            }
            // Seed MME2 DRAM for slot 0x0e / 0x04 (`0x52c` enable mask, `0x53c`, `0x543`).
            let va = VA_BASE + 0x1000;
            h.proc_ctx.channel.process_command_buffer_typed(
                PUSHBUF_VA,
                &[
                    one_inc(0, 0xE00 + 0x34 * 2, 2),
                    0x52C,
                    0xFF,
                    one_inc(0, 0xE00 + 0x34 * 2, 2),
                    0x53C,
                    (va >> 8) as i32,
                    one_inc(0, 0xE00 + 0x34 * 2, 2),
                    0x543,
                    0x400,
                ],
                &locked,
            );

            let rt_sel = 0x0504 / 4;
            let rt_mask = method_of(core::mem::offset_of!(ThreedClassState, rt_color_mask));
            let depth_en = method_of(core::mem::offset_of!(ThreedClassState, depth_test_enable));
            let packed_hi_sz = ((0x200u32) << 12) | ((va >> 32) as u32 & 0xFF);

            let mut pb = Vec::new();
            for draw in 0..80i32 {
                // Plain sub0 burst + Ampere root-table OneInc (16 words!).
                pb.extend_from_slice(&[
                    inc_method(0, rt_mask, 2),
                    0x1111,
                    0x1111,
                    immd(0, depth_en, draw & 1),
                    one_inc(0, rt_sel, 17),
                    0x0000,
                ]);
                for w in 0..16i32 {
                    pb.push(draw.wrapping_add(w));
                }
                // Ampere report semaphore payload/addr regs (`0x56..=0x59`).
                pb.extend_from_slice(&[
                    inc_method(0, 0x56, 4),
                    draw,
                    0,
                    (VA_BASE + 0x3000) as i32,
                    ((VA_BASE + 0x3000) >> 32) as i32,
                ]);
                // Hot MME2 HLE macro calls interleaved with sub0 packets.
                pb.extend_from_slice(&[
                    // slot 0x01: AmpereBindUniformBuffer (VS slot 2, FS slot 3)
                    one_inc(0, 0xE02, 4),
                    0,
                    2,
                    va as i32,
                    packed_hi_sz as i32,
                    one_inc(0, 0xE02, 4),
                    4,
                    3,
                    (va + 0x400) as i32,
                    packed_hi_sz as i32,
                    // slot 0x0e: AmpereUpdateUniformBufferState (Immd!)
                    immd(0, 0xE00 + 0x0E * 2, 0),
                    // slot 0x04: AmpereBindShaderProgram (cache hit on 3/4 calls)
                    one_inc(0, 0xE00 + 0x04 * 2, 5),
                    0,
                    1 + (draw / 4),
                    (va >> 8) as i32,
                    (va >> 8) as i32,
                    0x0000_0001,
                    // slot 0x4b: AmpereSetVertexAttribs (4 pairs = 8 regs)
                    one_inc(0, 0xE00 + 0x4B * 2, 9),
                    4,
                    0x0200_0000,
                    0x0200_000C,
                    0x0200_0018,
                    0x0200_0024,
                    0x0200_0030,
                    0x0200_003C,
                    0x0200_0048,
                    0x0200_0054,
                    // slot 0x17: AmpereSetBlendSwizzle (Immd)
                    immd(0, 0xE00 + 0x17 * 2, 0x1234),
                    // slot 0x34: AmpereWriteDram1
                    one_inc(0, 0xE00 + 0x34 * 2, 2),
                    0x550,
                    draw,
                    // slot 0x46: NoOp
                    immd(0, 0xE00 + 0x46 * 2, 0),
                ]);
            }

            for _ in 0..20 {
                h.proc_ctx
                    .channel
                    .process_command_buffer_typed(PUSHBUF_VA, &pb, &locked);
            }
            let iters = 1_500usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                h.proc_ctx
                    .channel
                    .process_command_buffer_typed(PUSHBUF_VA, &pb, &locked);
            }
            let dt = t0.elapsed();
            let total_draws = (iters * 80) as f64;
            eprintln!(
                "[bench-w12c] mkw_ampere_sub0_and_hle: {:.2}ms ({:.1} ns/iter-bundle)",
                dt.as_secs_f64() * 1e3,
                dt.as_nanos() as f64 / total_draws,
            );
        }

        // ------------------------------------------------------------------
        // Benchmark 3: Hot JIT MME1 macro (ReadScratchCompareExit + SendAt)
        // ------------------------------------------------------------------
        {
            let h = Harness::new();
            let locked = LockedChannelContext::new(&h.proc_ctx);
            locked.set_shadow_ram_control(SetMmeShadowRamControlMode::MethodTrackWithFilter as i32);

            let imm_op = |alu: u32, assign: u32, dst: u32, a: u32, imm: i32| -> i32 {
                ((alu | (assign << 4) | (dst << 8) | (a << 11)) | ((imm as u32) << 14)) as i32
            };
            let reg_op = |op: u32, assign: u32, dst: u32, a: u32, b: u32| -> i32 {
                (assign << 4 | dst << 8 | a << 11 | b << 14 | op << 17) as i32
            };
            let branch = |on_not_zero: bool, no_delay: bool, reg: u32, dist: i32| -> i32 {
                ((7 | (u32::from(on_not_zero) << 4) | (u32::from(no_delay) << 5) | (reg << 11))
                    | ((dist as u32) << 14)) as i32
            };
            let nop = imm_op(1, 1, 0, 0, 0);
            let scratch_m = method_of(core::mem::offset_of!(
                ThreedClassState,
                set_mme_shadow_scratch
            ));
            let rt_mask_m = method_of(core::mem::offset_of!(ThreedClassState, rt_color_mask));

            // Macro in slot 0x10:
            //   r4 = fetch(); r5 = fetch(); r6 = fetch();
            //   r2 = Read(scratch[0])
            //   r3 = r2 ^ r1 (arg0)
            //   if r3 == 0 -> jump to exit (+7)
            //   scratch[0] = r1; write rt_color_mask[0..3] = r4, r5, r6
            let code = [
                imm_op(1, 0, 4, 0, 0),                     // 0: fetch r4
                imm_op(1, 0, 5, 0, 0),                     // 1: fetch r5
                imm_op(1, 0, 6, 0, 0),                     // 2: fetch r6
                imm_op(5, 1, 2, 0, scratch_m),             // 3: r2 = read(scratch)
                reg_op(8, 1, 3, 2, 1),                     // 4: r3 = r2 ^ r1
                branch(false, true, 3, 8),                 // 5: if r3 == 0 -> 13 (exit)
                imm_op(1, 2, 0, 0, scratch_m),             // 6: maddr = scratch
                imm_op(1, 4, 0, 1, 0),                     // 7: send r1
                imm_op(1, 2, 0, 0, rt_mask_m | (1 << 12)), // 8: maddr = rt_mask, incr=1
                imm_op(1, 4, 0, 4, 0),                     // 9: send r4
                imm_op(1, 4, 0, 5, 0),                     // 10: send r5
                imm_op(1, 4, 0, 6, 0) | 0x80,              // 11: send r6 + exit
                nop,                                       // 12: delay slot
                nop | 0x80,                                // 13: early exit
                nop,
                nop,
            ];
            bench_load_macro(&h, &locked, 0x10, 0, &code);

            // 80 calls/pb: 75% cache hit (same key), 25% cache miss (writes 4 regs).
            let mut pb = Vec::new();
            for i in 0..80i32 {
                let key = (i / 4) + 1;
                pb.extend_from_slice(&[one_inc(0, 0xE00 + 0x10 * 2, 4), key, i, i + 1, i + 2]);
            }
            // Warm past JIT_THRESHOLD (64 calls).
            for _ in 0..4 {
                h.proc_ctx
                    .channel
                    .process_command_buffer_typed(PUSHBUF_VA, &pb, &locked);
            }
            let iters = 2_500usize; // 200,000 macro calls
            let t0 = Instant::now();
            for _ in 0..iters {
                h.proc_ctx
                    .channel
                    .process_command_buffer_typed(PUSHBUF_VA, &pb, &locked);
            }
            let dt = t0.elapsed();
            let total_calls = (iters * 80) as f64;
            eprintln!(
                "[bench-w12c] mme1_jit_scratch_cmp: {:.2}ms ({:.1} ns/call, {} calls)",
                dt.as_secs_f64() * 1e3,
                dt.as_nanos() as f64 / total_calls,
                iters * 80,
            );
        }

        // ------------------------------------------------------------------
        // Benchmark 4: Hot JIT MME2 macro (StarFox slot 0x4c-style: 8 insts, 9 args)
        // ------------------------------------------------------------------
        {
            let h = Harness::new();
            let locked = LockedChannelContext::new(&h.proc_ctx);
            h.proc_ctx.channel.process_command_buffer_typed(
                PUSHBUF_VA,
                &[inc_method(0, 0, 1), 0xC797],
                &locked,
            );
            locked.set_shadow_ram_control(SetMmeShadowRamControlMode::MethodTrackWithFilter as i32);

            let vp_m =
                method_of(core::mem::offset_of!(ThreedClassState, viewport_transform)) as u16;
            let sc_m = method_of(core::mem::offset_of!(ThreedClassState, scissor_state)) as u16;
            // 8-inst MME2 macro reading 9 args (`LOAD0`) + 1 `STATE` read + 8 plain emits.
            let emit_load =
                |mthd: u16, end_next: bool| bench_mme2_inst(end_next, 0, 24, 24, 24, mthd, 5, 3, 0);
            let insts = [
                emit_load(vp_m, false),
                emit_load(vp_m + 1, false),
                emit_load(vp_m + 2, false),
                emit_load(vp_m + 3, false),
                emit_load(sc_m, false),
                emit_load(sc_m + 1, false),
                // ALU0 = STATE(vp_m), emit ALU0 to sc_m + 2; then end_next
                bench_mme2_inst(true, 22, 24, 25, 24, vp_m, 6, 1, sc_m + 2),
                emit_load(sc_m + 3, false),
            ];
            let code: Vec<i32> = insts.into_iter().flatten().collect();
            bench_load_macro(&h, &locked, 0x4C, 0, &code);

            let mut pb = Vec::new();
            for i in 0..80i32 {
                pb.extend_from_slice(&[
                    one_inc(0, 0xE00 + 0x4C * 2, 9),
                    i,
                    i + 1,
                    i + 2,
                    i + 3,
                    1,
                    0,
                    1280,
                    720,
                    0,
                ]);
            }
            for _ in 0..4 {
                h.proc_ctx
                    .channel
                    .process_command_buffer_typed(PUSHBUF_VA, &pb, &locked);
            }
            let iters = 2_500usize; // 200,000 calls
            let t0 = Instant::now();
            for _ in 0..iters {
                h.proc_ctx
                    .channel
                    .process_command_buffer_typed(PUSHBUF_VA, &pb, &locked);
            }
            let dt = t0.elapsed();
            let total_calls = (iters * 80) as f64;
            eprintln!(
                "[bench-w12c] mme2_jit_slot4c_style: {:.2}ms ({:.1} ns/call, {} calls)",
                dt.as_secs_f64() * 1e3,
                dt.as_nanos() as f64 / total_calls,
                iters * 80,
            );
        }

        // ------------------------------------------------------------------
        // Benchmark 5: Direct sub0 DrawBegin / VBDS / DrawEnd stream (BotW)
        // ------------------------------------------------------------------
        {
            let h = Harness::new();
            let locked = LockedChannelContext::new(&h.proc_ctx);
            locked.set_shadow_ram_control(SetMmeShadowRamControlMode::MethodTrackWithFilter as i32);

            let vbds = core::mem::offset_of!(ThreedClassState, vertex_buffer_draw_state);
            let first = method_of(vbds + core::mem::offset_of!(VertexBufferDrawState, first));
            let draw_begin = method_of(core::mem::offset_of!(ThreedClassState, draw_begin));
            let draw_end = method_of(core::mem::offset_of!(ThreedClassState, draw_end));
            let depth_wr = method_of(core::mem::offset_of!(ThreedClassState, depth_write_enable));

            let mut pb = Vec::new();
            for i in 0..100i32 {
                pb.extend_from_slice(&[
                    immd(0, depth_wr, i & 1),
                    immd(0, draw_begin, 4),
                    inc_method(0, first, 2),
                    0,
                    3,
                    immd(0, draw_end, 0),
                ]);
            }
            for _ in 0..10 {
                h.proc_ctx
                    .channel
                    .process_command_buffer_typed(PUSHBUF_VA, &pb, &locked);
            }
            let iters = 500usize; // 50,000 draws
            let t0 = Instant::now();
            for _ in 0..iters {
                h.proc_ctx
                    .channel
                    .process_command_buffer_typed(PUSHBUF_VA, &pb, &locked);
            }
            let dt = t0.elapsed();
            let total_draws = (iters * 100) as f64;
            eprintln!(
                "[bench-w12c] sub0_direct_draws: {:.2}ms ({:.1} ns/draw, {} draws)",
                dt.as_secs_f64() * 1e3,
                dt.as_nanos() as f64 / total_draws,
                iters * 100,
            );
        }
    }

    /// Verifies that the complete-macro zero-copy slice fast path and tiered
    /// lock-free HLE dispatch match split-FIFO execution bit-for-bit across:
    /// - Tier 0 pure-DRAM & cache-hit HLEs (`shared_caches` stays unlocked),
    /// - Tier 1 ThreeD-only HLEs (`shared_caches` stays unlocked),
    /// - Tier 2 UBO/shader-bind HLEs,
    /// - Non-HLE MME1 JIT (including leftover trailing args carried across calls!)
    ///   and Non-HLE MME2 JIT (`shared_caches` stays unlocked for plain-only JIT).
    #[test]
    fn complete_macro_slice_matches_split_fifo_across_hle_tiers_and_jit() {
        use crate::engine::SetMmeShadowRamControlMode;

        let one_inc =
            |sub: i32, method: i32, count: i32| method_header(SecOp::OneInc, sub, method, count);
        let immd = |sub: i32, method: i32, val: i32| {
            method_header(SecOp::ImmdDataMethod, sub, method, val)
        };

        const SLOT_01_BIND_UBO: &[u32] = &[
            0x00000003, 0x1d200000, 0x31c28300, 0x00000003, 0x1d100000, 0x31c18300, 0x00000023,
            0x18c02001, 0xf45c6700, 0x00000003, 0x18c00148, 0x0b900300, 0x00001203, 0x18c00510,
            0x0ba0c300, 0x00000003, 0x18c00120, 0x0810c300, 0x00000003, 0x002f8000, 0x72100300,
            0x00000003, 0x18c00000, 0x061c7f00, 0x00000003, 0x18c00000, 0x040c7f00, 0x0000003f,
            0x18c00400, 0x345c6700, 0x00386383, 0x18c000a3, 0x058c4300, 0x20200003, 0x03c00040,
            0x058c4300, 0x00000003, 0x18c00000, 0xf2400300, 0x00042413, 0x18c00318, 0x0bac4301,
            0x00200007, 0x18c004e0, 0x01ac4300, 0x00000003, 0x18c00000, 0x318c0301, 0x00000003,
            0x18c00000, 0x318c0300,
        ];
        const SLOT_0E_UPD_UB: &[u32] = &[
            0x0000150f, 0x1907814f, 0x39908300, 0x00000003, 0x18c00000, 0x3010fb00, 0x10586383,
            0x00c00046, 0x038c4301, 0x00200003, 0x18c008c0, 0x038c4300,
        ];
        const SLOT_04_BIND_SHADER: &[u32] = &[
            0x00000003, 0x5c110001, 0x31c00300, 0x00000003, 0x1c400140, 0x32228300, 0x00000000,
            0x1a0a4000, 0x70507b00, 0x00000003, 0x18c02400, 0x008c7700, 0x00001407, 0x2220014b,
            0x31907b00, 0x0000140f, 0x22100140, 0xb2218300, 0x00000003, 0x1d300000, 0x31c38300,
            0x00000001, 0x05c7c000, 0x31c28300, 0x00000003, 0x18c00000, 0x0e4c7f00, 0x00000003,
            0x18c00000, 0x0c3c7f00, 0x00000000, 0x20030000, 0x0a2c7f00, 0x00000003, 0x18c02400,
            0x300c7700, 0x00046017, 0x18c0041e, 0x0bac4300, 0x20208c00, 0xf8c40046, 0x0f8c4300,
            0x0c206383, 0x18c0003a, 0x4b8c4300, 0x01400003, 0x18c00000, 0x718c0300, 0x20208c00,
            0xd8c40046, 0x0d8c4300, 0x00042413, 0x18c0031f, 0x0bac4300, 0x00a00003, 0x18c00004,
            0x718c0300, 0x0004200f, 0x18c0041e, 0x0bac4300, 0x00200003, 0x18c00048, 0x0b8c4300,
            0x00042003, 0x18c0041e, 0x0bac4301, 0x00200007, 0x18c0041e, 0x0bac4300, 0x00000003,
            0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        const SLOT_34_DRAM1: &[u32] = &[
            0x00000003, 0x18c00000, 0x3bcc7f01, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        const SLOT_46_NOOP: &[u32] = &[
            0x00000003, 0x18c00000, 0x31cc0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        const SLOT_4B_VATTRIBS: &[u32] = &[
            0x00000003, 0x1a0f8153, 0x31c10300, 0x00000103, 0x18c00e90, 0x31b00300, 0x00185160,
            0x41088000, 0xb02c5f00, 0x40600003, 0x18c00000, 0x318c0300, 0x00001530, 0x59c7e400,
            0x301c6f00, 0x00000003, 0x18c00000, 0xb01c5f00, 0x20200003, 0x00c00000, 0x300c0300,
            0x00000003, 0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        const SLOT_4D_VBUFS: &[u32] = &[
            0x00191c03, 0x1a0f8153, 0x71c10300, 0x00000003, 0x18c00000, 0xb02c5f00, 0x40600003,
            0x18c00000, 0x318c0300, 0x00000000, 0x5ac7c153, 0x44108b00, 0x00000003, 0x18c02000,
            0xf01c6f00, 0x00000003, 0x18c00000, 0xb01c5f00, 0x50a00003, 0x18c00000, 0x318c0300,
            0x00000003, 0x1a0f8153, 0xb1c10300, 0x00191c0f, 0x1c000000, 0xb02c5f00, 0x40600003,
            0x18c00000, 0x318c0300, 0x00185880, 0x41088000, 0xf02c5f00, 0x20200084, 0x18c40008,
            0x018c4300, 0x00000003, 0x18c000f0, 0x81804300, 0x00001538, 0x59c7e400, 0x301c6f00,
            0x00000003, 0x18c00000, 0xb01c5f00, 0x50a00003, 0x18c00000, 0x318c0300, 0x00000003,
            0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        const SLOT_17_BLEND_SWIZZLE: &[u32] = &[
            0x0d145387, 0x18c00538, 0x31c00300, 0x20200230, 0x18c40021, 0x018c4300, 0x20200200,
            0x18c40022, 0x018c4300, 0x00540250, 0x18c40559, 0xb18c0300, 0x20200260, 0x18c40027,
            0x018c4301, 0x00200003, 0x18c00024, 0x018c4300,
        ];
        const SLOT_2E_RT_CONTROL: &[u32] = &[
            0x00000003, 0x1c20014e, 0xb190fb00, 0x000004a3, 0x98140000, 0x31c18300, 0x000014e0,
            0x99c7c040, 0x0781c300, 0x000000a0, 0x3804014e, 0x459c7f00, 0x00000003, 0x18c02001,
            0x300c7700, 0x00000003, 0x18c02000, 0x841c6f00, 0x00018400, 0x44242000, 0xb18c6300,
            0x00000003, 0x18c01840, 0x02424300, 0x20340003, 0x03c00436, 0x304c0301, 0x00000003,
            0x18c00000, 0x318c0300,
        ];

        let method_of = |byte_off: usize| -> i32 { (byte_off / 4) as i32 };
        let vp_m = method_of(core::mem::offset_of!(ThreedClassState, viewport_transform)) as u16;
        let sc_m = method_of(core::mem::offset_of!(ThreedClassState, scissor_state)) as u16;
        let non_hle_mme2: Vec<u32> = [
            bench_mme2_inst(false, 0, 24, 24, 24, vp_m, 5, 3, 0),
            bench_mme2_inst(true, 22, 24, 25, 24, vp_m, 6, 1, sc_m),
            bench_mme2_inst(false, 0, 24, 24, 24, sc_m + 1, 5, 3, 0),
        ]
        .into_iter()
        .flatten()
        .map(|w| w as u32)
        .collect();

        let setup_ampere = || -> Harness {
            let h = Harness::new();
            let locked = LockedChannelContext::new(&h.proc_ctx);
            h.proc_ctx.channel.process_command_buffer_typed(
                PUSHBUF_VA,
                &[inc_method(0, 0, 1), 0xC797],
                &locked,
            );
            locked.set_shadow_ram_control(SetMmeShadowRamControlMode::MethodTrackWithFilter as i32);
            let mut pos = 0i32;
            for &(slot, words) in &[
                (0x01, SLOT_01_BIND_UBO),
                (0x0E, SLOT_0E_UPD_UB),
                (0x04, SLOT_04_BIND_SHADER),
                (0x34, SLOT_34_DRAM1),
                (0x46, SLOT_46_NOOP),
                (0x4B, SLOT_4B_VATTRIBS),
                (0x4D, SLOT_4D_VBUFS),
                (0x17, SLOT_17_BLEND_SWIZZLE),
                (0x2E, SLOT_2E_RT_CONTROL),
                (0x4C, &non_hle_mme2[..]),
            ] {
                let w: Vec<i32> = words.iter().map(|&x| x as i32).collect();
                bench_load_macro(&h, &locked, slot, pos, &w);
                pos += (words.len() / 3) as i32;
            }
            drop(locked);
            h
        };

        let va = VA_BASE + 0x1000;
        let packed_hi_sz = ((0x200u32) << 12) | ((va >> 32) as u32 & 0xFF);

        // Phase 1: Tier 0 + Tier 1 + Plain-only MME2 JIT (after warming past JIT_THRESHOLD=64)
        // MUST NOT lock `shared_caches`!
        let mut tier01_and_jit = vec![
            // Seed DRAM via Tier 0 `AmpereWriteDram1`
            one_inc(0, 0xE00 + 0x34 * 2, 2),
            0x52C,
            0xFF,
            one_inc(0, 0xE00 + 0x34 * 2, 2),
            0x53C,
            (va >> 8) as i32,
            one_inc(0, 0xE00 + 0x34 * 2, 2),
            0x543,
            0x400,
            one_inc(0, 0xE00 + 0x34 * 2, 2),
            0x53A,
            0x104,
            // Tier 0: NoOp
            immd(0, 0xE00 + 0x46 * 2, 0),
            // Tier 1: AmpereUpdateUniformBufferState, SetVertexAttribs (grow 3 then shrink 1),
            // SetVertexBuffers (grow 2 then shrink 1), SetBlendSwizzle, SetRtControl
            immd(0, 0xE00 + 0x0E * 2, 0),
            one_inc(0, 0xE00 + 0x4B * 2, 7),
            3,
            0x11,
            0x22,
            0x33,
            0x44,
            0x55,
            0x66,
            one_inc(0, 0xE00 + 0x4B * 2, 3),
            1,
            0xAA,
            0xBB,
            one_inc(0, 0xE00 + 0x4D * 2, 11),
            2,
            0x10,
            0x20,
            0x30,
            0x40,
            2,
            0b1011,
            0x50,
            0x60,
            0x70,
            0x80,
            one_inc(0, 0xE00 + 0x4D * 2, 7),
            1,
            0x90,
            0xA0,
            1,
            0b01,
            0xB0,
            0xC0,
            immd(0, 0xE00 + 0x17 * 2, 0x1234_5678_u32 as i32),
            one_inc(0, 0xE00 + 0x2E * 2, 2),
            0x0800_1234,
            0x0001_05AB,
        ];
        // Run non-HLE MME2 slot 0x4c 70 times to exercise both interpreter AND Cranelift JIT!
        for i in 0..70i32 {
            tier01_and_jit.extend_from_slice(&[one_inc(0, 0xE00 + 0x4C * 2, 2), 100 + i, 200 + i]);
        }

        // Phase 2: Tier 2 UBO bind + Shader bind (miss + cache hit!).
        let tier2 = vec![
            one_inc(0, 0xE02, 4),
            0,
            2,
            va as i32,
            packed_hi_sz as i32,
            one_inc(0, 0xE00 + 0x04 * 2, 5),
            0,
            0x777,
            (va >> 8) as i32,
            (va >> 8) as i32,
            0x0000_0001,
            // Second call with identical ID `0x777` takes Tier 0 cache-hit early exit!
            one_inc(0, 0xE00 + 0x04 * 2, 5),
            0,
            0x777,
            0x1111_0000,
            0x2222_0000,
            0x0000_0001,
        ];

        let h_slice = setup_ampere();
        let h_split = setup_ampere();
        {
            let l_slice = LockedChannelContext::new(&h_slice.proc_ctx);
            h_slice.proc_ctx.channel.process_command_buffer_typed(
                PUSHBUF_VA,
                &tier01_and_jit,
                &l_slice,
            );
            assert!(
                l_slice.shared_caches.borrow().is_none(),
                "Tier 0/1 HLEs and plain-only MME2 JIT must not lock shared_caches"
            );
            h_slice.proc_ctx.channel.process_command_buffer_typed(
                PUSHBUF_VA + 0x1000,
                &tier2,
                &l_slice,
            );
        }
        {
            let l_split = LockedChannelContext::new(&h_split.proc_ctx);
            for (i, w) in tier01_and_jit.iter().enumerate() {
                h_split.proc_ctx.channel.process_command_buffer_typed(
                    PUSHBUF_VA + (i as u64) * 4,
                    core::slice::from_ref(w),
                    &l_split,
                );
            }
            assert!(
                l_split.shared_caches.borrow().is_none(),
                "split-FIFO Tier 0/1 HLEs and plain-only MME2 JIT must not lock shared_caches"
            );
            for (i, w) in tier2.iter().enumerate() {
                h_split.proc_ctx.channel.process_command_buffer_typed(
                    PUSHBUF_VA + 0x1000 + (i as u64) * 4,
                    core::slice::from_ref(w),
                    &l_split,
                );
            }
        }

        // Compare full ThreeD register files and dirty state.
        let td_slice = h_slice.proc_ctx.threed.lock();
        let td_split = h_split.proc_ctx.threed.lock();
        for reg in 0..0xE00i32 {
            let off = reg * 4;
            assert_eq!(
                td_slice.read(off),
                td_split.read(off),
                "Ampere slice vs split-FIFO register mismatch at {off:#x}"
            );
        }
        drop(td_slice);
        drop(td_split);

        // Phase 3: Maxwell MME1 JIT leftover trailing argument preservation across calls!
        let h_m1_slice = Harness::new();
        let h_m1_split = Harness::new();
        let scratch_m = method_of(core::mem::offset_of!(
            ThreedClassState,
            set_mme_shadow_scratch
        ));
        let imm_op = |alu: u32, assign: u32, dst: u32, a: u32, imm: i32| -> i32 {
            ((alu | (assign << 4) | (dst << 8) | (a << 11)) | ((imm as u32) << 14)) as i32
        };
        let nop = imm_op(1, 1, 0, 0, 0);
        // Macro reads ONE trailing arg (fetches into r2), writes `r1` -> scratch[0] and `r2` -> scratch[1].
        let mme1_code = [
            imm_op(1, 0, 2, 0, 0),             // fetch r2
            imm_op(1, 2, 0, 0, scratch_m),     // maddr = scratch[0]
            imm_op(1, 4, 0, 1, 0),             // send r1
            imm_op(1, 2, 0, 0, scratch_m + 1), // maddr = scratch[1]
            imm_op(1, 4, 0, 2, 0) | 0x80,      // send r2 + exit
            nop,
            nop,
        ];
        // First call pushes 2 trailing args (`0xAAA`, `0xBBB`), consuming only `0xAAA` and
        // leaving `0xBBB` queued; second call pushes 0 trailing args (`Immd`) and MUST
        // consume leftover `0xBBB`! Run 70 pairs so both MacroCompiled AND MacroJit are tested!
        let mut m1_pb = Vec::new();
        for i in 0..70i32 {
            m1_pb.extend_from_slice(&[
                one_inc(0, 0xE00 + 0x10 * 2, 3),
                i,
                0x1000 + i,
                0x2000 + i,
                immd(0, 0xE00 + 0x10 * 2, 0x300 + i),
            ]);
        }
        for (h, split) in [(&h_m1_slice, false), (&h_m1_split, true)] {
            let locked = LockedChannelContext::new(&h.proc_ctx);
            bench_load_macro(h, &locked, 0x10, 0, &mme1_code);
            if split {
                for (i, w) in m1_pb.iter().enumerate() {
                    h.proc_ctx.channel.process_command_buffer_typed(
                        PUSHBUF_VA + (i as u64) * 4,
                        core::slice::from_ref(w),
                        &locked,
                    );
                }
            } else {
                h.proc_ctx
                    .channel
                    .process_command_buffer_typed(PUSHBUF_VA, &m1_pb, &locked);
            }
            assert!(
                locked.shared_caches.borrow().is_none(),
                "plain-only MME1 JIT (split={split}) must not lock shared_caches"
            );
        }
        let s0 = scratch_m * 4;
        let s1 = (scratch_m + 1) * 4;
        assert_eq!(h_m1_slice.proc_ctx.threed.lock().read(s0), 0x300 + 69);
        assert_eq!(h_m1_slice.proc_ctx.threed.lock().read(s1), 0x2000 + 69);
        assert_eq!(
            h_m1_slice.proc_ctx.threed.lock().read(s0),
            h_m1_split.proc_ctx.threed.lock().read(s0)
        );
        assert_eq!(
            h_m1_slice.proc_ctx.threed.lock().read(s1),
            h_m1_split.proc_ctx.threed.lock().read(s1)
        );
    }

    /// Verifies direct subchannel-0 callback methods (`DRAW_BEGIN`/`DRAW_END`,
    /// `CLEAR`, `SYNCPOINT_ACTION`, and batched `AMPERE_REPORT_SEMAPHORE_*`
    /// `0x56..=0x5a`) end-to-end through `LockedChannelContext`.
    #[test]
    fn sub0_direct_callbacks_draw_clear_syncpoint_and_ampere_report_semaphore() {
        use crate::engine::threed::state_structs::VertexBufferDrawState;
        use crate::null_renderer::recording::{self, PipelineCall};
        use ryujinx_graphics_gal::PrimitiveTopology;

        let immd = |sub: i32, method: i32, val: i32| {
            method_header(SecOp::ImmdDataMethod, sub, method, val)
        };

        let h = Harness::new();
        let locked = LockedChannelContext::new(&h.proc_ctx);
        let method_of = |byte_off: usize| -> i32 { (byte_off / 4) as i32 };
        let vbds = core::mem::offset_of!(ThreedClassState, vertex_buffer_draw_state);
        let first = method_of(vbds + core::mem::offset_of!(VertexBufferDrawState, first));
        let draw_begin = method_of(core::mem::offset_of!(ThreedClassState, draw_begin));
        let draw_end = method_of(core::mem::offset_of!(ThreedClassState, draw_end));
        let clear_m = method_of(core::mem::offset_of!(ThreedClassState, clear));
        let syncpt_m = method_of(core::mem::offset_of!(ThreedClassState, syncpoint_action));
        let sem_va = VA_BASE + 0x2800;

        let _ = recording::take();
        let pb = [
            // Direct draw
            immd(0, draw_begin, 4),
            inc_method(0, first, 2),
            0,
            3,
            immd(0, draw_end, 0),
            // Direct clear
            immd(0, clear_m, 0x03),
            // Syncpoint action (3D register: syncpoint ID in bits 0..15)
            inc_method(0, syncpt_m, 1),
            9,
            // Ampere 3D report semaphore burst (`0x56..=0x5a`, 5 words batched!)
            // payload_lo, payload_hi, addr_lo, addr_hi, execute (op=0 release, structure_size=1 four-byte)
            inc_method(0, 0x56, 5),
            0x1234_5678_u32 as i32,
            0,
            sem_va as i32,
            (sem_va >> 32) as i32,
            1 << 13,
        ];
        h.proc_ctx
            .channel
            .process_command_buffer_typed(PUSHBUF_VA, &pb, &locked);

        let calls = recording::take();
        assert!(
            calls.contains(&PipelineCall::SetPrimitiveTopology(
                PrimitiveTopology::Triangles
            )),
            "direct DRAW_BEGIN/DRAW_END must reach backend pipeline: {calls:?}"
        );
        assert_eq!(
            h.context.synchronization().get_syncpoint_value(9),
            1,
            "SYNCPOINT_ACTION must increment syncpoint 9"
        );
        assert_eq!(
            h.read_u32(sem_va),
            0x1234_5678,
            "batched AMPERE_REPORT_SEMAPHORE_* (0x56..=0x5a) must write payload to guest memory"
        );
    }

    #[test]
    fn deferred_pending_unmaps_bypass_contended_locks_and_drain_on_deps() {
        let h = Harness::new();

        // 1. Hold `buffer_cache` (simulating GPU thread inside `lock_deps()`):
        //    unmapping a live range must NOT block or deadlock, instead queueing
        //    into `pending_unmaps` and arming `reload_pools_flag`.
        h.proc_ctx.reload_pools_flag.store(false, Ordering::Release);
        {
            let _bc_guard = h.proc_ctx.buffer_cache.lock();
            h.mm.unmap(VA_BASE, 0x2000);
            assert!(!h.proc_ctx.pending_unmaps.is_empty());
            assert!(h.proc_ctx.reload_pools_flag.load(Ordering::Acquire));
        }

        // 2. Entering `lock_deps()` drains the deferred unmap immediately.
        let guards = h.proc_ctx.lock_deps();
        assert!(h.proc_ctx.pending_unmaps.is_empty());

        // 3. While `guards` are held, another unmap defers again without
        //    deadlocking, and `ChannelDepsGuards::drop()` drains it before
        //    releasing `buffer_cache`/`texture_cache`.
        h.mm.map(0, VA_BASE, 0x2000, PteKind::Pitch);
        h.mm.unmap(VA_BASE, 0x2000);
        assert!(!h.proc_ctx.pending_unmaps.is_empty());
        drop(guards);
        assert!(h.proc_ctx.pending_unmaps.is_empty());

        // 4. Even when `buffer_cache` and `texture_cache` are completely
        //    uncontended, `unmap` always defers onto `pending_unmaps` and
        //    drains immediately on the next cache lock (`lock_bc_tc`).
        h.mm.map(0, VA_BASE, 0x2000, PteKind::Pitch);
        h.mm.unmap(VA_BASE, 0x2000);
        assert!(!h.proc_ctx.pending_unmaps.is_empty());
        let _bc_tc = h.proc_ctx.lock_bc_tc();
        assert!(h.proc_ctx.pending_unmaps.is_empty());
    }

    /// A channel that is late must not apply unmaps to what came after them.
    #[test]
    fn unmaps_are_applied_once_whichever_channel_comes_first() {
        let h = Harness::new();
        let other = ChannelProcessorContext::new(
            Arc::clone(&h.context),
            Arc::new(GpuChannel::new(Arc::clone(&h.device))),
            Arc::clone(&h.mm),
            Arc::clone(&h.proc_ctx.physical_memory),
        );
        let buf = {
            let (mut buffer_cache, _) = h.proc_ctx.lock_bc_tc();
            buffer_cache.create_buffer(0x10000, 0x1000, BufferStage::Compute);
            buffer_cache
                .find_buffer_arc(0x10000, 0x1000)
                .expect("buffer")
        };
        let va = VA_BASE + 0x10000;
        buf.signal_modified(0x10000, 0x1000, BufferStage::Compute);

        for (first, second) in [(&h.proc_ctx, &other), (&other, &h.proc_ctx)] {
            for channel in [first, second] {
                channel.reload_pools_flag.store(false, Ordering::Release);
            }
            h.mm.unmap(va, 0x1000);
            h.mm.map(0x10000, va, 0x1000, PteKind::Pitch);
            let unmaps = buf.unmapped_sequence();
            for channel in [first, second] {
                assert!(channel.reload_pools_flag.load(Ordering::Acquire));
                assert!(!channel.pending_unmaps.is_empty());
            }

            drop(first.lock_deps());
            assert_eq!(buf.unmapped_sequence(), unmaps + 1);
            assert!(!buf.is_modified(0x10000, 0x1000));
            assert!(second.pending_unmaps.is_empty());

            // Written again through the new mapping.
            buf.signal_modified(0x10000, 0x1000, BufferStage::Compute);
            drop(second.lock_deps());
            assert_eq!(buf.unmapped_sequence(), unmaps + 1);
            assert!(buf.is_modified(0x10000, 0x1000));
        }
    }
}
