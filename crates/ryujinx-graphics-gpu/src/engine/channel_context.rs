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
//! Lock order: `threed` is always the outermost lock; the deps mutexes are
//! then taken in one fixed order (see `ChannelProcessorContext::lock_deps`):
//! `buffer_manager` -> `buffer_cache` -> `texture_manager` -> `texture_cache`
//! -> `texture_pool_cache` -> `sampler_pool_cache` -> `shader_cache` ->
//! `support_buffer_updater`. No code may lock `threed` while holding any deps
//! guard.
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

use parking_lot::{Mutex, MutexGuard};
use ryujinx_graphics_device::IDeviceState;
use ryujinx_graphics_gal::traits::Pipeline;
use ryujinx_graphics_gal::types::{BufferHandle, BufferRange, Capabilities};
use ryujinx_graphics_gal::{BufferAccess, Renderer};
use ryujinx_memory::range::AddressRange;

use crate::engine::compute::{ComputeClass, ComputeClassAction};
use crate::engine::dma::dma_class::DmaClass;
use crate::engine::gpfifo::gpfifo_class::GPFifoClass;
use crate::engine::gpfifo::gpfifo_device::{FifoProcessor, FifoSession};
use crate::engine::gpfifo::gpfifo_processor::ProcessorContext;
use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::engine::inline_to_memory::inline_to_memory_class::InlineToMemoryClass;
use crate::engine::threed::ThreeDClass;
use crate::engine::threed::state_updater::StateUpdaterDeps;
use crate::engine::twod::TwodClass;
use crate::gpu_channel::GpuChannel;
use crate::gpu_context::GpuContext;
use crate::image::sampler_pool_cache::SamplerPoolCache;
use crate::image::texture_cache::TextureCache;
use crate::image::texture_manager::TextureManager;
use crate::image::texture_pool_cache::TexturePoolCache;
use crate::memory::buffer::{BufferContextOps, BufferRendererOps};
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
struct RendererBufferOps<R: Renderer + 'static>(Arc<GpuContext<R>>);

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
        self.0.renderer().set_buffer_data(buffer, offset, data);
    }
    fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        self.0.renderer().get_buffer_data(buffer, offset, size)
    }
    fn get_buffer_data_synced(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        self.0
            .renderer()
            .get_buffer_data_synced(buffer, offset, size)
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
    fn frame_number(&self) -> u64 {
        self.0.frame_number()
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

    // Flush any pending GPU counter query (e.g. occlusion / samples-passed) at this VA.
    if let Some(evt) = deps.memory_manager.counter_cache().find_event(gpu_va) {
        evt.flush();
        let mut wrote_this = false;
        deps.memory_manager.flush_counter_writebacks_with(|va| {
            deps.buffer_cache
                .force_dirty_gpu_va(deps.memory_manager, va, 16);
            if va == gpu_va {
                wrote_this = true;
            }
        });
        deps.guest_writes.invalidate();
        if wrote_this {
            return;
        }
    }

    let pa = deps.memory_manager.translate(gpu_va);
    if pa == crate::memory::PTE_UNMAPPED {
        return;
    }
    let cur_epoch = deps.context.gpu_write_epoch();
    let epoch_changed = shared.synced_gpu_write_epoch != cur_epoch;
    let cur_bda_epoch = deps.context.bda_write_epoch();
    let bda_epoch_changed = shared.synced_bda_write_epoch != cur_bda_epoch;
    if epoch_changed || bda_epoch_changed {
        shared.flushed_pa_ranges.clear();
    }

    let end_pa = pa.saturating_add(byte_len);
    if !epoch_changed
        && !bda_epoch_changed
        && shared
            .flushed_pa_ranges
            .iter()
            .any(|&(s, e)| pa >= s && end_pa <= e)
    {
        return;
    }

    let diag = mme_dma_diag_enabled();
    let overlaps = deps
        .buffer_cache
        .find_physical_buffer_overlaps(pa, byte_len);
    let overlaps_len = overlaps.len();
    if !overlaps.is_empty() {
        let mut did_gpu_flush = false;
        let mut all_cpu_dirty_clean_gpu = true;
        for buf in overlaps {
            buf.copy_from_dependant_virtual_buffers();
            if buf.is_modified(pa, byte_len) {
                all_cpu_dirty_clean_gpu = false;
                let t0 = diag.then(std::time::Instant::now);
                // SSBO-written buffer: flush all GPU-modified ranges in this buffer at once.
                buf.flush_modified_range(buf.address(), buf.size());
                if let Some(t0) = t0 {
                    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    let n =
                        MME_DMA_MOD_FLUSH_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    MME_DMA_MOD_FLUSH_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
                    if n < 12 {
                        eprintln!(
                            "[diag-mme-dma] mod_flush #{n} va={gpu_va:#x} pa={pa:#x} len={byte_len} buf={:#x}+{} dt={:.2}ms",
                            buf.address(),
                            buf.size(),
                            ns as f64 / 1e6,
                        );
                    }
                }
                shared
                    .flushed_pa_ranges
                    .push((buf.address(), buf.end_address()));
                did_gpu_flush = true;
            } else if !buf.has_dirty() && bda_epoch_changed && cur_bda_epoch > 0 {
                all_cpu_dirty_clean_gpu = false;
                // Buffer may have been written via BDA (`PhysicalStorageBuffer64`)
                // through `BdaPageTable`'s priority BufferCache overlay. Flush a
                // bounded window around `pa` once per BDA epoch so 300+ consecutive
                // visibility reads share a single GPU readback.
                let (win_start, win_end) = if buf.size() <= 4 * 1024 * 1024 {
                    (buf.address(), buf.end_address())
                } else {
                    let s = pa.saturating_sub(256 * 1024).max(buf.address());
                    let e = end_pa.saturating_add(1024 * 1024).min(buf.end_address());
                    (s, e)
                };
                if win_start < win_end {
                    let t0 = diag.then(std::time::Instant::now);
                    buf.flush(win_start, win_end - win_start, deps.context.sync_number());
                    if let Some(t0) = t0 {
                        let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        let n = MME_DMA_BUF_FLUSH_CNT
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        MME_DMA_BUF_FLUSH_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
                        if n < 12 {
                            eprintln!(
                                "[diag-mme-dma] bda_buf_flush #{n} va={gpu_va:#x} pa={pa:#x} len={byte_len} win={} bda_ep={cur_bda_epoch} dt={:.2}ms",
                                win_end - win_start,
                                ns as f64 / 1e6,
                            );
                        }
                    }
                    shared.flushed_pa_ranges.push((win_start, win_end));
                    did_gpu_flush = true;
                }
            } else if !buf.has_dirty() {
                all_cpu_dirty_clean_gpu = false;
            }
        }
        if did_gpu_flush {
            shared.synced_gpu_write_epoch = cur_epoch;
            if bda_epoch_changed {
                shared.synced_bda_write_epoch = cur_bda_epoch;
            }
            return;
        }
        // Every overlapping buffer was just written by the CPU (`has_dirty()`)
        // and has no GPU-modified bytes in `[pa, pa + byte_len)`: CPU memory is
        // already authoritative, so do NOT drain the GPU queue with `wait_sync`.
        if all_cpu_dirty_clean_gpu {
            return;
        }
    }

    // No BufferCache overlap: synchronize the GPU queue ONCE per BDA-write epoch
    // so zero-copy `PhysicalStorageBuffer64` writes to host DRAM are visible.
    // Non-BDA SSBO shaders cannot write outside registered `BufferCache` ranges,
    // and dedicated 64 KiB NVN report-semaphore pools (`ReportSemaphore` /
    // `CounterCache`) are written on the GPU thread rather than via BDA shaders.
    if bda_epoch_changed && cur_bda_epoch > 0 {
        if deps.memory_manager.is_report_page(pa) {
            if epoch_changed {
                shared.synced_gpu_write_epoch = cur_epoch;
            }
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
        let sync_id = deps.context.sync_number();
        deps.context
            .create_host_sync_if_needed(HostSyncFlags::FORCE | HostSyncFlags::STRICT);
        deps.context.renderer().wait_sync(sync_id);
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
        shared.synced_gpu_write_epoch = cur_epoch;
        shared.synced_bda_write_epoch = cur_bda_epoch;
    } else if epoch_changed {
        shared.synced_gpu_write_epoch = cur_epoch;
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
        if !self.threed.try_write_fast(offset, data) {
            self.threed.write(offset, data, None, &mut self.deps);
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
}

/// [`IDeviceState`] view of the 2D engine for MME macro execution
/// (C# passes `_2dClass` as the `IDeviceState` to `GPFifoClass.CallMme`).
struct TwodMacroTarget<'a, R: Renderer + 'static> {
    twod: &'a Mutex<TwodClass<R>>,
    texture_cache: &'a Mutex<TextureCache<R>>,
    memory: &'a MemoryManager,
}

impl<R: Renderer + 'static> IDeviceState for TwodMacroTarget<'_, R> {
    fn read(&self, offset: i32) -> i32 {
        self.twod.lock().read(offset)
    }
    fn write(&mut self, offset: i32, data: i32) {
        self.twod
            .lock()
            .write(offset, data, self.memory, &mut self.texture_cache.lock());
    }
}

impl<R: Renderer + 'static> crate::engine::mme::Mme2Target for TwodMacroTarget<'_, R> {}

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
            self.compute.write_with_caches(
                offset,
                data,
                self.deps.buffer_cache,
                self.deps.texture_cache,
            )
        } else {
            self.compute.write(offset, data)
        };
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
}

/// Every channel resource of [`StateUpdaterDeps`], locked in the documented
/// order and held together so a [`StateUpdaterDeps`] view can be built from
/// the guards (the deps struct wants plain `&mut` borrows).
struct ChannelDepsGuards<'a, R: Renderer + 'static> {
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
        let dma = DmaClass::new(Arc::clone(&context), Arc::clone(&channel));

        let caches = context.get_or_create_process_caches(&physical_memory, || {
            let buffer_cache = BufferCache::new(
                Arc::new(RendererBufferOps(Arc::clone(&context))),
                Arc::clone(&physical_memory),
                Arc::new(ContextBufferOps(Arc::clone(&context))),
            );
            let texture_cache = context.get_or_create_texture_cache(&physical_memory);
            let mut shader_cache = ShaderCache::new(Arc::clone(&context), context.renderer_arc());
            shader_cache.initialize(Arc::new(std::sync::atomic::AtomicBool::new(false)));
            crate::gpu_context::ProcessGpuCaches {
                buffer_cache: Arc::new(Mutex::new(buffer_cache)),
                texture_cache,
                shader_cache: Arc::new(Mutex::new(shader_cache)),
            }
        });
        let guest_writes = GuestWriteJournal::for_buffer_cache(&caches.buffer_cache);
        threed.share_guest_writes(&guest_writes);
        compute.share_guest_writes(&guest_writes);
        i2m.share_guest_writes(Arc::clone(&guest_writes));

        // The channel pool caches: binding commits resolve the guest
        // pool-state registers into pools through these (C# `TextureManager`
        // constructs its `TexturePoolCache`/`SamplerPoolCache` the same way).
        let texture_pool_cache = TexturePoolCache::new(Arc::clone(&context));
        let sampler_pool_cache = SamplerPoolCache::new(Arc::clone(&context));
        let texture_manager = TextureManager::new();

        // Mirror C# `MemoryManager` constructor + `GpuChannel.BindMemory`:
        // notify `CounterCache`, `BufferCache`, `TextureCache`, `TexturePool`,
        // and `TextureManager` whenever GPU virtual address mappings change.
        let unmap_mm = Arc::downgrade(&memory_manager);
        let unmap_buffers = Arc::clone(&caches.buffer_cache);
        let unmap_textures = Arc::clone(&caches.texture_cache);
        let reload_pools_flag = texture_manager.reload_pools_flag();
        memory_manager.add_unmap_handler(Box::new(move |e| {
            let Some(mm) = unmap_mm.upgrade() else {
                return;
            };
            mm.counter_cache().memory_unmapped_handler(e);
            if mm.is_range_unmapped(e.address, e.size) {
                let flag = Arc::clone(&reload_pools_flag);
                e.add_remap_action(Box::new(move || {
                    flag.store(true, std::sync::atomic::Ordering::Release);
                }));
                return;
            }
            let unmapped = mm.get_physical_regions(e.address, e.size);
            {
                let bc = unmap_buffers.lock();
                for i in 0..unmapped.count() {
                    let sub = unmapped.get_sub_range(i);
                    if sub.address() != crate::memory::PTE_UNMAPPED {
                        bc.memory_unmapped_handler(sub.address(), sub.size());
                    }
                }
            }
            let affected_textures = unmap_textures.lock().memory_unmapped_handler(&unmapped);
            let flag = Arc::clone(&reload_pools_flag);
            e.add_remap_action(Box::new(move || {
                for tex in affected_textures {
                    tex.update_pool_mappings();
                }
                flag.store(true, std::sync::atomic::Ordering::Release);
            }));
        }));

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
        ChannelDepsGuards {
            context: &self.context,
            memory_manager: &self.memory_manager,
            physical_memory: &self.physical_memory,
            buffer_manager: self.buffer_manager.lock(),
            buffer_cache: self.buffer_cache.lock(),
            texture_manager: self.texture_manager.lock(),
            texture_cache: self.texture_cache.lock(),
            texture_pool_cache: self.texture_pool_cache.lock(),
            sampler_pool_cache: self.sampler_pool_cache.lock(),
            shader_cache: self.shader_cache.lock(),
            support_buffer_updater: self.context.support_buffer_updater().lock(),
            guest_writes: &self.guest_writes,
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
        self.context.advance_sequence();
    }

    fn pipeline_barrier(&self) {
        // C# `GPFifoClass.WaitForIdle`: `_context.Renderer.Pipeline.Barrier()`.
        self.context.renderer().pipeline().barrier();
    }

    fn pipeline_command_buffer_barrier(&self) {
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
        self.guest_writes.invalidate();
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
                        let mut bc = self.buffer_cache.lock();
                        let mut tc = self.texture_cache.lock();
                        compute.write_with_caches(byte_offset, argument, &mut bc, &mut tc)
                    } else {
                        compute.write(byte_offset, argument)
                    }
                };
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
                    let mut bc = self.buffer_cache.lock();
                    let mut tc = self.texture_cache.lock();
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
                self.guest_writes.invalidate();
                self.twod.lock().write(
                    byte_offset,
                    argument,
                    &self.memory_manager,
                    &mut self.texture_cache.lock(),
                );
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub3(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            4 => {
                let t0 = prof.then(std::time::Instant::now);
                if byte_offset == crate::engine::dma::dma_class::LAUNCH_DMA_OFFSET {
                    // C# `DmaClass.DmaCopy`: refresh modified textures and flush
                    // dirty UBOs/pending draws before performing DMA transfers.
                    self.perform_deferred_draws();
                    self.refresh_modified_textures();
                    self.flush_ubo_dirty();
                    self.guest_writes.invalidate();
                    let mut dma = self.dma.lock();
                    let mut bc = self.buffer_cache.lock();
                    let mut tc = self.texture_cache.lock();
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
        match subchannel {
            0 => {
                let mut threed = self.threed.lock();
                let mut bc = self.buffer_cache.lock();
                let mut tc = self.texture_cache.lock();
                threed.load_inline_data_with_caches(data, &mut bc, &mut tc);
            }
            1 => {
                let mut compute = self.compute.lock();
                let mut bc = self.buffer_cache.lock();
                let mut tc = self.texture_cache.lock();
                compute.load_inline_data_with_caches(data, &mut bc, &mut tc);
            }
            _ => {
                let mut i2m = self.i2m.lock();
                let mut bc = self.buffer_cache.lock();
                let mut tc = self.texture_cache.lock();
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
            &mut self.buffer_cache.lock(),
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
        threed.flush_ubo_dirty(&self.memory_manager, &mut self.buffer_cache.lock());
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
                                && self
                                    .buffer_cache
                                    .lock()
                                    .check_modified_gpu_va(&self.memory_manager, arg0_va, 12)
                                    .0;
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
                            arg0,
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
                        if hle_fn == crate::engine::mme::MacroHleFunctionName::SetComputeIndirectGrid
                        {
                            let gy = fifo.pop_front().unwrap_or_default();
                            let gz = fifo.pop_front().unwrap_or_default();
                            let contiguous = arg0_va != u64::MAX
                                && gy.gpu_va == arg0_va.wrapping_add(4)
                                && gz.gpu_va == arg0_va.wrapping_add(8);
                            let use_buf = contiguous
                                && self
                                    .buffer_cache
                                    .lock()
                                    .check_modified_gpu_va(&self.memory_manager, arg0_va, 12)
                                    .0;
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
                            let mut compute = self.compute.lock();
                            let mut bc = self.buffer_cache.lock();
                            let mut tc = self.texture_cache.lock();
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
            }
            3 => {
                self.guest_writes.invalidate();
                let mut target = TwodMacroTarget {
                    twod: &self.twod,
                    texture_cache: &self.texture_cache,
                    memory: &self.memory_manager,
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
/// and released before blocking syncpoints or non-3D subchannel dispatches.
struct SharedCacheGuards<'a, R: Renderer + 'static> {
    buffer_cache: MutexGuard<'a, BufferCache>,
    texture_cache: MutexGuard<'a, TextureCache<R>>,
    shader_cache: MutexGuard<'a, ShaderCache<R>>,
    support_buffer_updater: MutexGuard<'a, SupportBufferUpdater>,
}

/// Pushbuffer-scoped [`ProcessorContext`] wrapper that locks the 5 private
/// channel-owned mutexes (`threed`, `buffer_manager`, `texture_manager`,
/// `texture_pool_cache`, `sampler_pool_cache`) ONCE for the entire pushbuffer
/// and reuses lazily-acquired shared cache guards across consecutive 3D calls
/// and macros, preserving exact lock ordering on syncpoints and non-3D engines.
struct LockedChannelContext<'a, R: Renderer + 'static> {
    channel: &'a ChannelProcessorContext<R>,
    trace: bool,
    prof: bool,
    threed: std::cell::RefCell<MutexGuard<'a, ThreeDClass<R>>>,
    buffer_manager: std::cell::RefCell<MutexGuard<'a, BufferManager>>,
    texture_manager: std::cell::RefCell<MutexGuard<'a, TextureManager<R>>>,
    texture_pool_cache: std::cell::RefCell<MutexGuard<'a, TexturePoolCache<R>>>,
    sampler_pool_cache: std::cell::RefCell<MutexGuard<'a, SamplerPoolCache<R>>>,
    shared_caches: std::cell::RefCell<Option<SharedCacheGuards<'a, R>>>,
}

impl<'a, R: Renderer + 'static> LockedChannelContext<'a, R> {
    fn new(channel: &'a ChannelProcessorContext<R>) -> Self {
        static METHOD_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace =
            *METHOD_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some());
        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        Self {
            channel,
            trace,
            prof,
            threed: std::cell::RefCell::new(channel.threed.lock()),
            buffer_manager: std::cell::RefCell::new(channel.buffer_manager.lock()),
            texture_manager: std::cell::RefCell::new(channel.texture_manager.lock()),
            texture_pool_cache: std::cell::RefCell::new(channel.texture_pool_cache.lock()),
            sampler_pool_cache: std::cell::RefCell::new(channel.sampler_pool_cache.lock()),
            shared_caches: std::cell::RefCell::new(None),
        }
    }

    #[inline]
    fn release_shared_caches(&self) {
        self.shared_caches.borrow_mut().take();
    }

    fn with_threed_and_deps<F, T>(&self, f: F) -> T
    where
        F: FnOnce(&mut ThreeDClass<R>, &mut StateUpdaterDeps<'_, R>) -> T,
    {
        let mut threed = self.threed.borrow_mut();
        let mut bm = self.buffer_manager.borrow_mut();
        let mut tm = self.texture_manager.borrow_mut();
        let mut tpc = self.texture_pool_cache.borrow_mut();
        let mut spc = self.sampler_pool_cache.borrow_mut();
        let mut sc_opt = self.shared_caches.borrow_mut();
        let sc = sc_opt.get_or_insert_with(|| SharedCacheGuards {
            buffer_cache: self.channel.buffer_cache.lock(),
            texture_cache: self.channel.texture_cache.lock(),
            shader_cache: self.channel.shader_cache.lock(),
            support_buffer_updater: self.channel.context.support_buffer_updater().lock(),
        });
        let mut deps = StateUpdaterDeps {
            context: &self.channel.context,
            memory_manager: &self.channel.memory_manager,
            physical_memory: &self.channel.physical_memory,
            buffer_manager: &mut bm,
            buffer_cache: &mut sc.buffer_cache,
            texture_manager: &mut tm,
            texture_cache: &mut sc.texture_cache,
            texture_pool_cache: &mut tpc,
            sampler_pool_cache: &mut spc,
            shader_cache: &mut sc.shader_cache,
            support_buffer_updater: &mut sc.support_buffer_updater,
            guest_writes: &self.channel.guest_writes,
        };
        f(&mut threed, &mut deps)
    }

    fn with_deps<F, T>(&self, f: F) -> T
    where
        F: FnOnce(&mut StateUpdaterDeps<'_, R>) -> T,
    {
        let mut bm = self.buffer_manager.borrow_mut();
        let mut tm = self.texture_manager.borrow_mut();
        let mut tpc = self.texture_pool_cache.borrow_mut();
        let mut spc = self.sampler_pool_cache.borrow_mut();
        let mut sc_opt = self.shared_caches.borrow_mut();
        let sc = sc_opt.get_or_insert_with(|| SharedCacheGuards {
            buffer_cache: self.channel.buffer_cache.lock(),
            texture_cache: self.channel.texture_cache.lock(),
            shader_cache: self.channel.shader_cache.lock(),
            support_buffer_updater: self.channel.context.support_buffer_updater().lock(),
        });
        let mut deps = StateUpdaterDeps {
            context: &self.channel.context,
            memory_manager: &self.channel.memory_manager,
            physical_memory: &self.channel.physical_memory,
            buffer_manager: &mut bm,
            buffer_cache: &mut sc.buffer_cache,
            texture_manager: &mut tm,
            texture_cache: &mut sc.texture_cache,
            texture_pool_cache: &mut tpc,
            sampler_pool_cache: &mut spc,
            shader_cache: &mut sc.shader_cache,
            support_buffer_updater: &mut sc.support_buffer_updater,
            guest_writes: &self.channel.guest_writes,
        };
        f(&mut deps)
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
        self.channel.context.advance_sequence();
    }

    fn pipeline_barrier(&self) {
        self.channel.context.renderer().pipeline().barrier();
    }

    fn pipeline_command_buffer_barrier(&self) {
        self.channel
            .context
            .renderer()
            .pipeline()
            .command_buffer_barrier();
    }

    fn refresh_modified_textures(&self) {
        self.texture_manager
            .borrow_mut()
            .refresh_modified_textures();
    }

    fn set_flush_skips(&self, count: i32) {
        self.channel.channel.device().set_flush_skips(count);
    }

    fn note_cpu_sync(&self) {
        self.channel.guest_writes.invalidate();
    }

    fn wake_on_syncpoint(&self, id: u32, threshold: u32) -> Option<u64> {
        self.channel.wake_on_syncpoint(id, threshold)
    }

    #[inline]
    fn write_subchannel0_packets(&self, words: &[i32]) -> usize {
        if self.trace {
            // Keep every method visible to `RYUJINX_GPU_METHOD_TRACE`.
            return 0;
        }
        let t0 = self.prof.then(std::time::Instant::now);
        let consumed = self.threed.borrow_mut().write_packets(words);
        if consumed != 0 {
            if let Some(t) = t0 {
                ryujinx_common::performance_counter::perf_prof::record_gpu_sub0(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
        }
        consumed
    }

    #[inline]
    fn write_subchannel0_batch(
        &self,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
        fifo_class: &mut GPFifoClass,
    ) {
        let t0 = self.prof.then(std::time::Instant::now);
        let mut threed = self.threed.borrow_mut();
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        let trace = self.trace;
        for &argument in data {
            let byte_offset = method * 4;
            if trace {
                eprintln!("[gpu-method] sub=0 offset={byte_offset:#x} arg={argument:#x}");
            }
            if !threed.try_write_fast(byte_offset, argument) {
                let mut bm = self.buffer_manager.borrow_mut();
                let mut sc_opt = self.shared_caches.borrow_mut();
                let sc = sc_opt.get_or_insert_with(|| SharedCacheGuards {
                    buffer_cache: self.channel.buffer_cache.lock(),
                    texture_cache: self.channel.texture_cache.lock(),
                    shader_cache: self.channel.shader_cache.lock(),
                    support_buffer_updater: self.channel.context.support_buffer_updater().lock(),
                });
                let ubo_handled = threed.try_write_ubo_bind_fast(
                    byte_offset,
                    argument,
                    &self.channel.memory_manager,
                    &mut bm,
                    &mut sc.buffer_cache,
                );
                drop(sc_opt);
                drop(bm);
                if !ubo_handled {
                    drop(threed);
                    self.with_threed_and_deps(|td, deps| {
                        td.write(byte_offset, argument, Some(fifo_class), deps);
                    });
                    threed = self.threed.borrow_mut();
                }
            }
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
        drop(threed);
        if let Some(t) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_sub0(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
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
                let mut threed = self.threed.borrow_mut();
                if threed.try_write_fast(byte_offset, argument) {
                    drop(threed);
                } else {
                    let mut bm = self.buffer_manager.borrow_mut();
                    let mut sc_opt = self.shared_caches.borrow_mut();
                    let sc = sc_opt.get_or_insert_with(|| SharedCacheGuards {
                        buffer_cache: self.channel.buffer_cache.lock(),
                        texture_cache: self.channel.texture_cache.lock(),
                        shader_cache: self.channel.shader_cache.lock(),
                        support_buffer_updater: self
                            .channel
                            .context
                            .support_buffer_updater()
                            .lock(),
                    });
                    let ubo_handled = threed.try_write_ubo_bind_fast(
                        byte_offset,
                        argument,
                        &self.channel.memory_manager,
                        &mut bm,
                        &mut sc.buffer_cache,
                    );
                    drop(sc_opt);
                    drop(bm);
                    drop(threed);
                    if !ubo_handled {
                        self.with_threed_and_deps(|td, deps| {
                            td.write(byte_offset, argument, Some(fifo_class), deps);
                        });
                    }
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub0(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            1 => {
                let t0 = self.prof.then(std::time::Instant::now);
                self.release_shared_caches();
                let action = {
                    let mut compute = self.channel.compute.lock();
                    if byte_offset
                        == crate::engine::inline_to_memory::inline_to_memory_class::offsets::LOAD_INLINE_DATA
                    {
                        let mut bc = self.channel.buffer_cache.lock();
                        let mut tc = self.channel.texture_cache.lock();
                        compute.write_with_caches(byte_offset, argument, &mut bc, &mut tc)
                    } else {
                        compute.write(byte_offset, argument)
                    }
                };
                match action {
                    ComputeClassAction::SendSignalingPcasB => {
                        self.perform_deferred_draws();
                        self.flush_ubo_dirty();
                        self.release_shared_caches();
                        let mut compute = self.channel.compute.lock();
                        self.with_deps(|deps| {
                            compute.dispatch_compute(deps);
                        });
                        drop(compute);
                        self.threed.borrow_mut().notify_compute_dispatch();
                    }
                    ComputeClassAction::SendSignalingPcas2B(act) => {
                        self.perform_deferred_draws();
                        self.flush_ubo_dirty();
                        self.release_shared_caches();
                        let mut compute = self.channel.compute.lock();
                        self.with_deps(|deps| {
                            compute.dispatch_pcas2(act, deps);
                        });
                        drop(compute);
                        self.threed.borrow_mut().notify_compute_dispatch();
                    }
                    ComputeClassAction::DispatchInlineQmd => {
                        self.perform_deferred_draws();
                        self.flush_ubo_dirty();
                        self.release_shared_caches();
                        let mut compute = self.channel.compute.lock();
                        self.with_deps(|deps| {
                            compute.dispatch_inline_qmd(deps);
                        });
                        drop(compute);
                        self.threed.borrow_mut().notify_compute_dispatch();
                    }
                    ComputeClassAction::ReportAmpereSemaphore(arg) => {
                        self.release_shared_caches();
                        let compute = self.channel.compute.lock();
                        self.with_deps(|deps| {
                            compute.report_ampere_semaphore(arg, deps);
                        });
                    }
                    ComputeClassAction::ReportLegacySemaphore(arg) => {
                        self.release_shared_caches();
                        let compute = self.channel.compute.lock();
                        self.with_deps(|deps| {
                            compute.report_legacy_semaphore(arg, deps);
                        });
                    }
                    ComputeClassAction::None => {}
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub1(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            2 => {
                let t0 = self.prof.then(std::time::Instant::now);
                self.release_shared_caches();
                let mut i2m = self.channel.i2m.lock();
                if byte_offset
                    == crate::engine::inline_to_memory::inline_to_memory_class::offsets::LOAD_INLINE_DATA
                {
                    let mut bc = self.channel.buffer_cache.lock();
                    let mut tc = self.channel.texture_cache.lock();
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
                let t0 = self.prof.then(std::time::Instant::now);
                self.release_shared_caches();
                self.channel.guest_writes.invalidate();
                self.channel.twod.lock().write(
                    byte_offset,
                    argument,
                    &self.channel.memory_manager,
                    &mut self.channel.texture_cache.lock(),
                );
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_gpu_sub3(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            }
            4 => {
                let t0 = self.prof.then(std::time::Instant::now);
                if byte_offset == crate::engine::dma::dma_class::LAUNCH_DMA_OFFSET {
                    self.perform_deferred_draws();
                    self.refresh_modified_textures();
                    self.flush_ubo_dirty();
                    self.release_shared_caches();
                    self.channel.guest_writes.invalidate();
                    let mut dma = self.channel.dma.lock();
                    let mut bc = self.channel.buffer_cache.lock();
                    let mut tc = self.channel.texture_cache.lock();
                    dma.write_with_caches(byte_offset, argument, &mut bc, &mut tc);
                } else {
                    self.channel.dma.lock().write(byte_offset, argument);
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
        self.release_shared_caches();
        match subchannel {
            0 => {
                let mut threed = self.threed.borrow_mut();
                let mut bc = self.channel.buffer_cache.lock();
                let mut tc = self.channel.texture_cache.lock();
                threed.load_inline_data_with_caches(data, &mut bc, &mut tc);
            }
            1 => {
                let mut compute = self.channel.compute.lock();
                let mut bc = self.channel.buffer_cache.lock();
                let mut tc = self.channel.texture_cache.lock();
                compute.load_inline_data_with_caches(data, &mut bc, &mut tc);
            }
            _ => {
                let mut i2m = self.channel.i2m.lock();
                let mut bc = self.channel.buffer_cache.lock();
                let mut tc = self.channel.texture_cache.lock();
                i2m.load_inline_data_with_caches(data, &mut bc, &mut tc);
            }
        }
    }

    fn constant_buffer_update(&self, data: &[i32]) {
        let t0 = self.prof.then(std::time::Instant::now);
        let mut threed = self.threed.borrow_mut();
        let mut sc_opt = self.shared_caches.borrow_mut();
        let sc = sc_opt.get_or_insert_with(|| SharedCacheGuards {
            buffer_cache: self.channel.buffer_cache.lock(),
            texture_cache: self.channel.texture_cache.lock(),
            shader_cache: self.channel.shader_cache.lock(),
            support_buffer_updater: self.channel.context.support_buffer_updater().lock(),
        });
        threed.constant_buffer_update_bulk(
            data,
            &self.channel.memory_manager,
            &mut sc.buffer_cache,
        );
        if let Some(t) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_ubo(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    fn flush_ubo_dirty(&self) {
        let mut threed = self.threed.borrow_mut();
        if !threed.has_pending_ubo_dirty() {
            return;
        }
        let t0 = self.prof.then(std::time::Instant::now);
        let mut sc_opt = self.shared_caches.borrow_mut();
        let sc = sc_opt.get_or_insert_with(|| SharedCacheGuards {
            buffer_cache: self.channel.buffer_cache.lock(),
            texture_cache: self.channel.texture_cache.lock(),
            shader_cache: self.channel.shader_cache.lock(),
            support_buffer_updater: self.channel.context.support_buffer_updater().lock(),
        });
        threed.flush_ubo_dirty(&self.channel.memory_manager, &mut sc.buffer_cache);
        if let Some(t) = t0 {
            ryujinx_common::performance_counter::perf_prof::record_gpu_ubo(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    fn perform_deferred_draws(&self) {
        if !self.threed.borrow().has_deferred_draws() {
            return;
        }
        self.with_threed_and_deps(|td, deps| {
            td.perform_deferred_draws(deps);
        });
    }

    fn set_shadow_ram_control(&self, control: i32) {
        self.threed.borrow_mut().set_shadow_ram_control(control);
    }

    fn set_ampere_mode(&self, enabled: bool) {
        self.channel.context.set_ampere_mode(enabled);
        self.threed.borrow_mut().set_ampere_mode(enabled);
    }

    fn force_all_dirty(&self) {
        self.threed.borrow_mut().force_state_dirty();
        self.buffer_manager.borrow_mut().rebind();
        self.texture_manager.borrow_mut().rebind();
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
                            let use_buf = if contiguous {
                                let mut sc_opt = self.shared_caches.borrow_mut();
                                if let Some(sc) = sc_opt.as_mut() {
                                    sc.buffer_cache
                                        .check_modified_gpu_va(
                                            &self.channel.memory_manager,
                                            arg0_va,
                                            12,
                                        )
                                        .0
                                } else {
                                    self.channel
                                        .buffer_cache
                                        .lock()
                                        .check_modified_gpu_va(
                                            &self.channel.memory_manager,
                                            arg0_va,
                                            12,
                                        )
                                        .0
                                }
                            } else {
                                false
                            };
                            shared.set_indirect_grid(
                                use_buf.then_some(arg0_va),
                                [arg0 as u32, gy.word as u32, gz.word as u32],
                            );
                            return;
                        }
                        self.with_threed_and_deps(|td, deps| {
                            crate::engine::mme::macro_hle::execute_with_mme2(
                                hle_fn, arg0, fifo, td, deps, shared,
                            );
                        });
                    },
                ) {
                    let mut threed = self.threed.borrow_mut();
                    let mut bm = self.buffer_manager.borrow_mut();
                    let mut tm = self.texture_manager.borrow_mut();
                    let mut tpc = self.texture_pool_cache.borrow_mut();
                    let mut spc = self.sampler_pool_cache.borrow_mut();
                    let mut sc_opt = self.shared_caches.borrow_mut();
                    let sc = sc_opt.get_or_insert_with(|| SharedCacheGuards {
                        buffer_cache: self.channel.buffer_cache.lock(),
                        texture_cache: self.channel.texture_cache.lock(),
                        shader_cache: self.channel.shader_cache.lock(),
                        support_buffer_updater: self
                            .channel
                            .context
                            .support_buffer_updater()
                            .lock(),
                    });
                    let mut target = ThreedMacroTarget {
                        threed: &mut threed,
                        deps: StateUpdaterDeps {
                            context: &self.channel.context,
                            memory_manager: &self.channel.memory_manager,
                            physical_memory: &self.channel.physical_memory,
                            buffer_manager: &mut bm,
                            buffer_cache: &mut sc.buffer_cache,
                            texture_manager: &mut tm,
                            texture_cache: &mut sc.texture_cache,
                            texture_pool_cache: &mut tpc,
                            sampler_pool_cache: &mut spc,
                            shader_cache: &mut sc.shader_cache,
                            support_buffer_updater: &mut sc.support_buffer_updater,
                            guest_writes: &self.channel.guest_writes,
                        },
                    };
                    fifo_class.call_mme_with_context(
                        macro_index,
                        &mut target,
                        Some(&self.channel.memory_manager),
                        Some(self.channel.context.synchronization()),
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
                            self.release_shared_caches();
                            let mut compute = self.channel.compute.lock();
                            self.with_deps(|deps| {
                                compute.load_and_dispatch_inline_qmd(arg0, fifo, shared, deps);
                            });
                            drop(compute);
                            shared.clear_indirect_grid();
                            self.threed.borrow_mut().notify_compute_dispatch();
                            return;
                        }
                        if hle_fn == crate::engine::mme::MacroHleFunctionName::SetComputeIndirectGrid
                        {
                            let gy = fifo.pop_front().unwrap_or_default();
                            let gz = fifo.pop_front().unwrap_or_default();
                            let contiguous = arg0_va != u64::MAX
                                && gy.gpu_va == arg0_va.wrapping_add(4)
                                && gz.gpu_va == arg0_va.wrapping_add(8);
                            let use_buf = if contiguous {
                                let mut sc_opt = self.shared_caches.borrow_mut();
                                if let Some(sc) = sc_opt.as_mut() {
                                    sc.buffer_cache
                                        .check_modified_gpu_va(
                                            &self.channel.memory_manager,
                                            arg0_va,
                                            12,
                                        )
                                        .0
                                } else {
                                    self.channel
                                        .buffer_cache
                                        .lock()
                                        .check_modified_gpu_va(
                                            &self.channel.memory_manager,
                                            arg0_va,
                                            12,
                                        )
                                        .0
                                }
                            } else {
                                false
                            };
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
                            let mut compute = self.channel.compute.lock();
                            let mut sc_opt = self.shared_caches.borrow_mut();
                            if let Some(sc) = sc_opt.as_mut() {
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
                            } else {
                                let mut bc = self.channel.buffer_cache.lock();
                                let mut tc = self.channel.texture_cache.lock();
                                let dst_va =
                                    compute.upload_inline_ubo(arg0, fifo, shared, &mut bc, &mut tc);
                                if let Some(grid_va) = shared.indirect_grid_gpu_va() {
                                    if dst_va != 0 {
                                        bc.copy_buffer_gpu_va(
                                            &self.channel.memory_manager,
                                            grid_va,
                                            dst_va.wrapping_add(4),
                                            12,
                                        );
                                    }
                                }
                            }
                        }
                    },
                );
                if !handled {
                    self.perform_deferred_draws();
                    self.flush_ubo_dirty();
                    self.release_shared_caches();
                    let indirect_grid_gpu_va = fifo_class.mme2_shared().indirect_grid_gpu_va();
                    let is_indirect_ubo_macro = indirect_grid_gpu_va.is_some()
                        && fifo_class.is_ampere_compute_indirect_ubo_macro(macro_index);
                    let dispatched = {
                        let mut compute = self.channel.compute.lock();
                        let mut bm = self.buffer_manager.borrow_mut();
                        let mut tm = self.texture_manager.borrow_mut();
                        let mut tpc = self.texture_pool_cache.borrow_mut();
                        let mut spc = self.sampler_pool_cache.borrow_mut();
                        let mut sc_opt = self.shared_caches.borrow_mut();
                        let sc = sc_opt.get_or_insert_with(|| SharedCacheGuards {
                            buffer_cache: self.channel.buffer_cache.lock(),
                            texture_cache: self.channel.texture_cache.lock(),
                            shader_cache: self.channel.shader_cache.lock(),
                            support_buffer_updater: self
                                .channel
                                .context
                                .support_buffer_updater()
                                .lock(),
                        });
                        let mut target = ComputeMacroTarget {
                            compute: &mut compute,
                            deps: StateUpdaterDeps {
                                context: &self.channel.context,
                                memory_manager: &self.channel.memory_manager,
                                physical_memory: &self.channel.physical_memory,
                                buffer_manager: &mut bm,
                                buffer_cache: &mut sc.buffer_cache,
                                texture_manager: &mut tm,
                                texture_cache: &mut sc.texture_cache,
                                texture_pool_cache: &mut tpc,
                                sampler_pool_cache: &mut spc,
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
                        self.threed.borrow_mut().notify_compute_dispatch();
                    }
                }
            }
            3 => {
                self.release_shared_caches();
                self.channel.guest_writes.invalidate();
                let mut target = TwodMacroTarget {
                    twod: &self.channel.twod,
                    texture_cache: &self.channel.texture_cache,
                    memory: &self.channel.memory_manager,
                };
                fifo_class.call_mme_with_context(
                    macro_index,
                    &mut target,
                    Some(&self.channel.memory_manager),
                    Some(self.channel.context.synchronization()),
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
        self.channel.channel.process_command_buffer_yieldable(
            base_gpu_va,
            command_buffer,
            self,
            force_first_sem,
        )
    }

    fn begin_submission(&self) {
        self.channel.guest_writes.invalidate();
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
        self.guest_writes.invalidate();
        let locked = LockedChannelContext::new(self);
        self.channel
            .process_command_buffer_typed(base_gpu_va, command_buffer, &locked);
    }

    fn process_yieldable(
        &self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        force_first_sem: bool,
    ) -> Option<usize> {
        FifoSession::process_yieldable(
            &LockedChannelContext::new(self),
            base_gpu_va,
            command_buffer,
            force_first_sem,
        )
    }

    fn with_session(&self, run: &mut dyn FnMut(&dyn FifoSession)) {
        run(&LockedChannelContext::new(self));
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
    use crate::memory::{PhysicalMemory, PteKind};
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

    // -- Trait-object requirements --

    #[test]
    fn context_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ChannelProcessorContext<NullRenderer>>();
    }
}
