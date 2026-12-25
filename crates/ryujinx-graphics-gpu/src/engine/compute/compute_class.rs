// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compute engine class.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.Compute.ComputeClass`.
//!
//! Implements the full Maxwell compute engine:
//! - Register file (`ComputeClassState`) accepting every method write.
//! - Embedded inline-to-memory engine (`LaunchDma` / `LoadInlineData`).
//! - Full compute dispatch (`SendSignalingPcasB` -> [`ComputeClass::dispatch_compute`]):
//!   reads the 256-byte [`ComputeQmd`], binds valid constant buffers, compiles or
//!   retrieves the compute shader via `ShaderCache::get_compute_shader`, binds
//!   compute texture/sampler pools, resolves storage buffer descriptors from CBs
//!   (refetching the shader if storage buffer alignment changes), commits texture,
//!   image, buffer, and SupportBuffer bindings, and dispatches via
//!   `Pipeline::dispatch_compute`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use ryujinx_graphics_device::DeviceState;
use ryujinx_graphics_gal::Renderer;
use ryujinx_graphics_gal::traits::Pipeline;
use ryujinx_memory::range::AddressRange;

use super::compute_class_state::ComputeClassState;
use super::compute_qmd::ComputeQmd;
use crate::constants::{
    DRIVER_RESERVED_UNIFORM_BUFFER, MAX_UNKNOWN_STORAGE_SIZE, TOTAL_CP_UNIFORM_BUFFERS,
};
use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::engine::inline_to_memory::inline_to_memory_class::InlineToMemoryClass;
use crate::engine::inline_to_memory::inline_to_memory_class_state::InlineToMemoryClassState;
use crate::engine::mapped_size_cache::MappedSizeCache;
use crate::engine::mme::{FifoWord, Mme2SharedState, macro_hle};
use crate::engine::threed::state_updater::StateUpdaterDeps;
use crate::engine::types::SbDescriptor;
use crate::gpu_channel::GpuChannel;
use crate::gpu_context::GpuContext;
use crate::memory::memory_manager::PTE_UNMAPPED;
use crate::shader::{GpuChannelComputeState, GpuChannelPoolState, ShaderCodeAccessor};

/// Stages of an Ampere compute dispatch timed by [`DispatchDiag`].
#[derive(Clone, Copy)]
enum DispatchStage {
    /// Writing the inline QMD back to guest memory.
    QmdWrite,
    /// Assigning the QMD's constant buffers.
    ConstantBuffers,
    /// Finding (or compiling) the shader.
    Shader,
    /// Reading storage buffer descriptors and assigning them.
    StorageBuffers,
    /// Committing texture, sampler and image bindings.
    Textures,
    /// DLSS upscaler detection.
    Upscaler,
    /// Synchronizing the BDA page table.
    BdaTable,
    /// Committing buffer bindings.
    Buffers,
    /// Sending the dispatch to the renderer.
    Dispatch,
    /// Releasing the QMD's semaphores.
    Release,
}

/// Number of [`DispatchStage`]s.
const DISPATCH_STAGE_COUNT: usize = 10;

/// Where the time of Ampere compute dispatches goes (`RYUJINX_DIAG_STATS=1`).
#[derive(Default)]
struct DispatchDiag {
    /// Number of dispatches.
    dispatches: u64,
    /// Number of dispatches that use the BDA page table.
    bda_dispatches: u64,
    /// Number of those that had to search all buffers for guest writes.
    bda_searches: u64,
    /// Accumulated time of each [`DispatchStage`] in nanoseconds.
    stage_ns: [u64; DISPATCH_STAGE_COUNT],
    /// End of the previous stage, `None` while diagnostics are off.
    last: Option<std::time::Instant>,
}

impl DispatchDiag {
    /// Restarts the clock ahead of the first stage.
    #[inline]
    fn start(&mut self) {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some()) {
            self.last = Some(std::time::Instant::now());
        }
    }

    /// Attributes the time since the previous stage to `stage`.
    #[inline]
    fn end_stage(&mut self, stage: DispatchStage) {
        if let Some(last) = &mut self.last {
            let now = std::time::Instant::now();
            self.stage_ns[stage as usize] +=
                u64::try_from((now - *last).as_nanos()).unwrap_or(u64::MAX);
            *last = now;
        }
    }
}

impl Drop for DispatchDiag {
    #[allow(clippy::cast_precision_loss)]
    fn drop(&mut self) {
        if self.dispatches == 0 || self.last.is_none() {
            return;
        }
        let ms = |stage: DispatchStage| self.stage_ns[stage as usize] as f64 / 1e6;
        eprintln!(
            "[diag-compute] dispatches={} bda={} (searches={}) total={:.1}ms | qmd={:.1} cb={:.1} shader={:.1} sb={:.1} tex={:.1} upscaler={:.1} bda={:.1} buf={:.1} dispatch={:.1} release={:.1}",
            self.dispatches,
            self.bda_dispatches,
            self.bda_searches,
            self.stage_ns.iter().sum::<u64>() as f64 / 1e6,
            ms(DispatchStage::QmdWrite),
            ms(DispatchStage::ConstantBuffers),
            ms(DispatchStage::Shader),
            ms(DispatchStage::StorageBuffers),
            ms(DispatchStage::Textures),
            ms(DispatchStage::Upscaler),
            ms(DispatchStage::BdaTable),
            ms(DispatchStage::Buffers),
            ms(DispatchStage::Dispatch),
            ms(DispatchStage::Release),
        );
    }
}

/// Side effect of a compute-class register write that the caller must
/// perform (the Rust analogue of the C# class calling back into the 3D
/// engine it holds a reference to).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeClassAction {
    /// Plain state write; nothing further to do.
    None,
    /// `SendSignalingPcasB` was written: the caller must flush pending 3D
    /// work (deferred draws + queued UBO data) before the dispatch point,
    /// mirroring C# `ComputeClass.SendSignalingPcasB`.
    SendSignalingPcasB,
    /// Ampere `NVC7C0_SEND_SIGNALING_PCAS2_B` (`0x02C0`) was written with the
    /// encoded PCAS action (`SCHEDULE`, `INVALIDATE_COPY_SCHEDULE`,
    /// `DECREMENT_DEPENDENCE`, `INCREMENT_DEPENDENCE`).
    SendSignalingPcas2B(u32),
    /// Ampere `NVC7C0_LOAD_INLINE_QMD_DATA(63)` (`0x041C`) completed an inline
    /// 256-byte QMD upload (`0x0320..=0x041C`) and scheduled it.
    DispatchInlineQmd,
    /// Ampere `NVC7C0_REPORT_SEMAPHORE_EXECUTE` (`0x0168`) was written.
    ReportAmpereSemaphore(i32),
    /// Legacy/Compute `NVC7C0_SET_REPORT_SEMAPHORE_D` (`0x1B0C`) was written.
    ReportLegacySemaphore(i32),
}

/// Compute engine class.
///
/// Owns the compute register file and an embedded inline-to-memory engine
/// (mirrors C# `_i2mClass = new InlineToMemoryClass(context, channel,
/// initializeState: false)` -- the I2M registers alias the head of the
/// compute register file).
pub struct ComputeClass<R: Renderer> {
    /// Backing register state.
    state: DeviceState<ComputeClassState>,
    /// The embedded Inline-to-Memory engine, sharing this engine's register
    /// file: `LaunchDma`/`LoadInlineData` reinterpret the compute state as
    /// [`InlineToMemoryClassState`] (mirrors C# `Unsafe.As`).
    i2m: InlineToMemoryClass<R>,
    /// Ampere `QMDv3` pending dependence counters (`qmd_va -> remaining_deps`).
    pending_qmds: HashMap<u64, u32>,
    /// Unbroken sequence of `HMMA` tensor-SSBO compute shader VAs currently
    /// executing prior to a final `HMMA` color-image output pass.
    pending_hmma_tensor_chain: Vec<u64>,
    /// `HMMA` tensor-SSBO compute shader VAs verified to feed directly into an
    /// accelerated `HMMA` DLSS/DLAA color-image output pass.
    confirmed_hmma_tensor_shaders: HashSet<u64>,
    /// Input 2D color texture bound by the first pass of the active `HMMA` chain.
    pending_hmma_chain_src_color: Option<Arc<crate::image::texture::Texture<R>>>,
    /// Input 2D color texture bound by the immediately preceding non-`HMMA`
    /// compute dispatch (e.g. NVIDIA DLSS preprocess before `UNet` layers).
    last_non_hmma_color_input: Option<Arc<crate::image::texture::Texture<R>>>,
    /// Memoized mapped sizes behind storage buffer addresses.
    mapped_sizes: MappedSizeCache,
    /// Words of the inline upload in progress, kept to reuse the allocation.
    upload_words: Vec<i32>,
    /// Per-stage dispatch timing.
    diag: DispatchDiag,
}

impl<R: Renderer + 'static> ComputeClass<R> {
    /// Creates a new compute engine bound to `context` and `channel`.
    ///
    /// Mirrors C# `ComputeClass(GpuContext, GpuChannel, ThreedClass)` minus
    /// the 3D engine reference: the 3D interactions are routed through
    /// [`ComputeClassAction`] instead (see the type docs).
    pub fn new(context: Arc<GpuContext<R>>, channel: Arc<GpuChannel>) -> Self {
        Self {
            state: DeviceState::new(),
            i2m: InlineToMemoryClass::new(context, channel, false),
            pending_qmds: HashMap::new(),
            pending_hmma_tensor_chain: Vec::new(),
            confirmed_hmma_tensor_shaders: HashSet::new(),
            pending_hmma_chain_src_color: None,
            last_non_hmma_color_input: None,
            mapped_sizes: MappedSizeCache::new(),
            upload_words: Vec::new(),
            diag: DispatchDiag::default(),
        }
    }

    /// Records the inline uploads of this engine in `guest_writes` from now on.
    /// Has to be the journal of the [`StateUpdaterDeps`] used for dispatches.
    pub fn share_guest_writes(&mut self, guest_writes: &Arc<GuestWriteJournal>) {
        self.i2m.share_guest_writes(Arc::clone(guest_writes));
    }

    /// Reads a compute-class register at byte `offset`
    /// (C# `ComputeClass.Read`).
    #[must_use]
    pub fn read(&self, offset: i32) -> i32 {
        self.state.read(offset)
    }

    /// Writes a compute-class register and runs the register's side effect
    /// (C# `ComputeClass.Write` + its `RwCallback` table).
    ///
    /// Returns the action the caller must perform, if any.
    pub fn write(&mut self, offset: i32, data: i32) -> ComputeClassAction {
        self.write_inner(offset, data, None)
    }

    /// Writes a compute-class register while keeping the GPU buffer and texture
    /// caches coherent for embedded inline-to-memory transfers.
    pub fn write_with_caches(
        &mut self,
        offset: i32,
        data: i32,
        buffer_cache: &mut crate::memory::BufferCache,
        texture_cache: &mut crate::image::texture_cache::TextureCache<R>,
    ) -> ComputeClassAction {
        self.write_inner(offset, data, Some((buffer_cache, texture_cache)))
    }

    fn write_inner(
        &mut self,
        offset: i32,
        data: i32,
        caches: Option<(
            &mut crate::memory::BufferCache,
            &mut crate::image::texture_cache::TextureCache<R>,
        )>,
    ) -> ComputeClassAction {
        self.state.write(offset, data);

        use core::mem::offset_of;
        const AMPERE_REPORT_SEMAPHORE_EXECUTE: usize = 0x0168;
        const LEGACY_REPORT_SEMAPHORE_D: usize = 0x1b0c;
        const LAUNCH_DMA: usize = offset_of!(ComputeClassState, launch_dma);
        const LOAD_INLINE_DATA: usize = offset_of!(ComputeClassState, load_inline_data);
        const SEND_SIGNALING_PCAS_B: usize = offset_of!(ComputeClassState, send_signaling_pcas_b);
        const SEND_SIGNALING_PCAS2_B: usize = 0x02c0;
        const LOAD_INLINE_QMD_DATA_LAST: usize = 0x041c;

        let Ok(offset) = usize::try_from(offset) else {
            return ComputeClassAction::None;
        };
        match offset {
            AMPERE_REPORT_SEMAPHORE_EXECUTE => ComputeClassAction::ReportAmpereSemaphore(data),
            LEGACY_REPORT_SEMAPHORE_D => ComputeClassAction::ReportLegacySemaphore(data),
            LAUNCH_DMA => {
                self.launch_dma(data);
                ComputeClassAction::None
            }
            // The single-register inline-data path pushes exactly one word
            // (mirrors C# `LoadInlineData(int)` -> `_i2mClass.LoadInlineData(int)`).
            LOAD_INLINE_DATA => {
                if let Some((bc, tc)) = caches {
                    self.i2m.load_inline_data_with_caches(&[data], bc, tc);
                } else {
                    self.i2m.load_inline_data(&[data]);
                }
                ComputeClassAction::None
            }
            SEND_SIGNALING_PCAS_B => ComputeClassAction::SendSignalingPcasB,
            SEND_SIGNALING_PCAS2_B => {
                let action = (data as u32) & 0xF;
                if matches!(action, 2 | 3 | 7 | 9 | 0xA | 0xB | 0xC) {
                    ComputeClassAction::SendSignalingPcas2B(action)
                } else {
                    ComputeClassAction::None
                }
            }
            LOAD_INLINE_QMD_DATA_LAST => ComputeClassAction::DispatchInlineQmd,
            _ => ComputeClassAction::None,
        }
    }

    /// Executes an Ampere `NVC7C0_REPORT_SEMAPHORE_EXECUTE` (`0x0168`) write.
    pub fn report_ampere_semaphore(&self, argument: i32, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
    {
        let payload_lo = self.state.field::<u32>(0x0158);
        let payload_hi = self.state.field::<u32>(0x015c);
        let addr_lo = self.state.field::<u32>(0x0160);
        let addr_hi = self.state.field::<u32>(0x0164) & 0x1_FFFF;
        let gpu_va = (u64::from(addr_hi) << 32) | u64::from(addr_lo);
        crate::engine::threed::semaphore_updater::report_ampere(
            deps.context,
            deps.memory_manager,
            argument,
            gpu_va,
            payload_lo,
            payload_hi,
            deps.texture_manager.render_target_scale(),
            true,
        );
    }

    /// Executes a compute `SET_REPORT_SEMAPHORE_D` (`0x1B0C`) write (used by
    /// both Maxwell `0xB1C0` and Ampere `0xC7C0`, including Tegra Orin
    /// syncpoint shim increments at `0xF0_0000_0000 + sp_id * 0x1000`).
    pub fn report_legacy_semaphore(&self, argument: i32, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
    {
        let addr_hi = self.state.field::<u32>(0x1b00) & 0x1_FFFF;
        let addr_lo = self.state.field::<u32>(0x1b04);
        let payload = self.state.field::<u32>(0x1b08);
        let gpu_va = (u64::from(addr_hi) << 32) | u64::from(addr_lo);
        let ctrl = argument as u32;
        let operation = ctrl & 0x3;
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some()) {
            eprintln!(
                "[compute-sem] gpu_va={gpu_va:#x} payload={payload:#x} ctrl={ctrl:#x} op={operation} mapped={}",
                deps.memory_manager.is_mapped(gpu_va)
            );
        }
        if operation != 0 {
            // Only RELEASE (0) writes memory / increments syncpoints.
            return;
        }
        if let Some(sp_id) = crate::synchronization::try_decode_syncpt_shim(gpu_va) {
            deps.context.advance_sequence();
            deps.context.create_host_sync_if_needed(
                crate::synchronization::HostSyncFlags::STRICT_SYNCPOINT,
            );
            deps.context.renderer().update_counters();
            deps.memory_manager.flush_counter_writebacks();
            deps.context.synchronization().increment_syncpoint(sp_id);
            return;
        }
        if gpu_va == 0 || !deps.memory_manager.is_mapped(gpu_va) {
            return;
        }
        let one_word = ((ctrl >> 28) & 1) != 0;
        let reduction_enable = ((ctrl >> 3) & 1) != 0;
        let final_val = if reduction_enable {
            let mem: u32 = unsafe { deps.memory_manager.read_val(gpu_va, false) };
            let op = (ctrl >> 9) & 0x7;
            let signed = ((ctrl >> 17) & 0x3) == 1;
            match op {
                0 => mem.wrapping_add(payload),
                1 => {
                    if signed {
                        (mem as i32).min(payload as i32) as u32
                    } else {
                        mem.min(payload)
                    }
                }
                2 => {
                    if signed {
                        (mem as i32).max(payload as i32) as u32
                    } else {
                        mem.max(payload)
                    }
                }
                3 => {
                    if mem < payload {
                        mem.wrapping_add(1)
                    } else {
                        0
                    }
                }
                4 => {
                    if mem > 0 && mem <= payload {
                        mem.wrapping_sub(1)
                    } else {
                        payload
                    }
                }
                5 => mem & payload,
                6 => mem | payload,
                _ => mem ^ payload,
            }
        } else {
            payload
        };
        deps.context
            .create_host_sync_if_needed(crate::synchronization::HostSyncFlags::NONE);
        deps.memory_manager.mark_report_page(gpu_va);
        if one_word {
            deps.memory_manager
                .write_tracked_resource(gpu_va, &final_val.to_le_bytes());
        } else {
            let mut buf = [0u8; 16];
            buf[0..4].copy_from_slice(&final_val.to_le_bytes());
            buf[8..16].copy_from_slice(&deps.context.get_timestamp().to_le_bytes());
            deps.memory_manager.write_tracked_resource(gpu_va, &buf);
        }
        deps.context.advance_sequence();
    }

    /// Pushes a block of inline data words to the embedded inline-to-memory
    /// engine (C# `ComputeClass.LoadInlineData(ReadOnlySpan<int>)`, the
    /// GPFIFO fast inline-data path).
    pub fn load_inline_data(&mut self, data: &[i32]) {
        self.i2m.load_inline_data(data);
    }

    /// Pushes a block of inline data words to the embedded inline-to-memory
    /// engine, keeping the GPU buffer and texture caches coherent.
    pub fn load_inline_data_with_caches(
        &mut self,
        data: &[i32],
        buffer_cache: &mut crate::memory::BufferCache,
        texture_cache: &mut crate::image::texture_cache::TextureCache<R>,
    ) {
        self.i2m
            .load_inline_data_with_caches(data, buffer_cache, texture_cache);
    }

    /// Executes Ampere NVN2 `slot=0x3d`, which uploads constants ahead of a
    /// dispatch, and returns the GPU virtual address they were uploaded to.
    pub fn upload_inline_ubo(
        &mut self,
        arg0: i32,
        fifo: &mut VecDeque<FifoWord>,
        shared: &Mme2SharedState,
        buffer_cache: &mut crate::memory::BufferCache,
        texture_cache: &mut crate::image::texture_cache::TextureCache<R>,
    ) -> u64 {
        let mut words = std::mem::take(&mut self.upload_words);
        let address = macro_hle::ampere_compute_upload_inline_ubo_core(
            arg0,
            fifo,
            shared,
            |offset, value| {
                let _ = self.write(offset, value);
            },
            &mut words,
        );
        self.load_inline_data_with_caches(&words, buffer_cache, texture_cache);
        self.upload_words = words;
        address
    }

    /// Executes Ampere NVN2 `slot=0x3b`: loads an inline QMD and dispatches it like
    /// [`Self::dispatch_inline_qmd_indirect`].
    ///
    /// Same caller obligations as for [`Self::dispatch_compute`].
    pub fn load_and_dispatch_inline_qmd(
        &mut self,
        arg0: i32,
        fifo: &mut VecDeque<FifoWord>,
        shared: &Mme2SharedState,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) where
        R: 'static,
        R::Program: 'static,
    {
        let registers = macro_hle::ampere_dispatch_inline_qmd_core(arg0, fifo, shared);
        for (offset, value) in (macro_hle::INLINE_QMD_REGISTERS_START..)
            .step_by(4)
            .zip(registers)
        {
            self.state.write(offset, value);
        }
        self.dispatch_inline_qmd_indirect(shared.indirect_grid_gpu_va(), deps);
    }

    /// Launches the inline-to-memory DMA copy, the side effect of a
    /// `LaunchDma` register write (C# `ComputeClass.LaunchDma`).
    ///
    /// The compute register file is reinterpreted as the inline-to-memory
    /// register file -- the C# `Unsafe.As<ComputeClassState,
    /// InlineToMemoryClassState>` -- and handed to the embedded engine.
    fn launch_dma(&mut self, argument: i32) {
        // Compile-time guard for the reinterpret: the I2M register view must
        // fit entirely within the compute register file it aliases.
        const _: () = assert!(
            core::mem::size_of::<InlineToMemoryClassState>()
                <= core::mem::size_of::<ComputeClassState>(),
        );
        let i2m_state = self.state.field::<InlineToMemoryClassState>(0);
        self.i2m.launch_dma_from_state(&i2m_state, argument);
    }

    /// Executes the full Maxwell compute dispatch for `SendSignalingPcasB`,
    /// mirroring C# `ComputeClass.SendSignalingPcasB` (`ComputeClass.cs:102-206`).
    ///
    /// Caller must run `perform_deferred_draws()` and `flush_ubo_dirty()` before
    /// calling this, and `notify_compute_dispatch()` on the 3D engine after.
    pub fn dispatch_compute(&mut self, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
        R::Program: 'static,
    {
        use core::mem::offset_of;
        let read_u32 = |off: usize| self.state.field::<u32>(off);
        let mut qmd_va = u64::from(read_u32(offset_of!(ComputeClassState, send_pcas_a))) << 8;
        let mut chain_steps = 0usize;
        while qmd_va != 0 && chain_steps < 64 {
            chain_steps += 1;
            if deps.memory_manager.translate(qmd_va) == PTE_UNMAPPED {
                return;
            }
            // SAFETY: `ComputeQmd` is a `#[repr(C)]` array of 64 `i32` words (all bit patterns valid).
            let qmd: ComputeQmd =
                unsafe { deps.memory_manager.read_val::<ComputeQmd>(qmd_va, true) };
            self.dispatch_single_qmd(&qmd, deps);

            if qmd.dependent_qmd_schedule_enable() && qmd.dependent_qmd_pointer() != 0 {
                qmd_va = u64::from(qmd.dependent_qmd_pointer() as u32) << 8;
            } else {
                break;
            }
        }
    }

    /// Executes an Ampere `NVC7C0_LOAD_INLINE_QMD_DATA(0..63)` (`0x0320..=0x041C`)
    /// inline QMD dispatch, optionally writing the 256-byte QMD back to
    /// `SET_INLINE_QMD_ADDRESS_A/B` (`0x0318`/`0x031C`) when mapped.
    pub fn dispatch_inline_qmd(&mut self, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
        R::Program: 'static,
    {
        self.dispatch_inline_qmd_indirect(None, deps);
    }

    /// Like [`Self::dispatch_inline_qmd`], optionally executing the root QMD
    /// via GPU-driven `vkCmdDispatchIndirect` from a 12-byte GPU-written
    /// `[grid_x, grid_y, grid_z]` buffer at `indirect_grid_gpu_va` (installed by
    /// Ampere NVN2 `slot=0x3a` `SetComputeIndirectGrid`).
    pub fn dispatch_inline_qmd_indirect(
        &mut self,
        indirect_grid_gpu_va: Option<u64>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) where
        R: 'static,
        R::Program: 'static,
    {
        let addr_a = self.state.field::<u32>(0x0318);
        let addr_b = self.state.field::<u32>(0x031c);
        let qmd_va = ((u64::from(addr_a) << 32) | u64::from(addr_b)) << 8;

        let mut words = [0i32; 64];
        for (i, w) in words.iter_mut().enumerate() {
            *w = self.state.read((0x0320 + i * 4) as i32);
        }
        let qmd = ComputeQmd::from_words(words);
        self.diag.start();
        if qmd_va != 0 && deps.memory_manager.is_mapped(qmd_va) {
            let bytes = qmd.to_le_bytes();
            deps.memory_manager.write_tracked_resource(qmd_va, &bytes);
            deps.guest_writes
                .record_gpu_va(deps.memory_manager, qmd_va, bytes.len() as u64);
        }
        self.diag.end_stage(DispatchStage::QmdWrite);
        self.run_pcas2_queue(qmd_va, Some(qmd), 2, indirect_grid_gpu_va, deps);
    }

    /// Executes an Ampere `NVC7C0_SEND_SIGNALING_PCAS2_B` (`0x02C0`) scheduling
    /// or dependence-counter action against the QMD in `SEND_PCAS_A`.
    ///
    /// Supports both Maxwell `QMDv2` and Ampere `NVC7C0_QMDV03_00` dependence
    /// graphs (including release-only semaphore QMDs and chained
    /// `DEPENDENT_QMD0` `DECREMENT_DEPENDENCE` / `SCHEDULE` actions).
    pub fn dispatch_pcas2(&mut self, action: u32, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
        R::Program: 'static,
    {
        use core::mem::offset_of;
        let root_va = u64::from(
            self.state
                .field::<u32>(offset_of!(ComputeClassState, send_pcas_a)),
        ) << 8;
        if root_va == 0 {
            return;
        }
        self.run_pcas2_queue(root_va, None, action, None, deps);
    }

    fn run_pcas2_queue(
        &mut self,
        root_va: u64,
        mut inline_root: Option<ComputeQmd>,
        action: u32,
        mut root_indirect_grid_va: Option<u64>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) where
        R: 'static,
        R::Program: 'static,
    {
        let mut queue: VecDeque<(u64, u32)> = VecDeque::new();
        queue.push_back((root_va, action));

        let mut steps = 0usize;
        while let Some((qmd_va, act)) = queue.pop_front() {
            if steps >= 64 {
                break;
            }
            steps += 1;
            let qmd: ComputeQmd = if let Some(inline_qmd) = inline_root.take() {
                inline_qmd
            } else {
                if qmd_va == 0 || deps.memory_manager.translate(qmd_va) == PTE_UNMAPPED {
                    continue;
                }
                // SAFETY: `ComputeQmd` is a `#[repr(C)]` array of 64 `i32` words.
                unsafe { deps.memory_manager.read_val::<ComputeQmd>(qmd_va, true) }
            };

            if !qmd.is_qmd_v3() {
                if matches!(act, 2 | 3 | 9 | 0xA | 0xB) {
                    self.dispatch_single_qmd(&qmd, deps);
                    if qmd.dependent_qmd_schedule_enable() && qmd.dependent_qmd_pointer() != 0 {
                        let next_va = u64::from(qmd.dependent_qmd_pointer() as u32) << 8;
                        queue.push_back((next_va, 2));
                    }
                }
                continue;
            }

            let should_execute = match act {
                // SCHEDULE / INVALIDATE_COPY_SCHEDULE / PREFETCH_SCHEDULE
                2 | 3 | 9 | 0xA | 0xB => {
                    let dep = qmd.v3_dependence_counter();
                    if dep == 0 {
                        self.pending_qmds.remove(&qmd_va);
                        true
                    } else {
                        self.pending_qmds.insert(qmd_va, dep);
                        false
                    }
                }
                // DECREMENT_DEPENDENCE
                7 => {
                    let rem = if let Some(cur) = self.pending_qmds.get_mut(&qmd_va) {
                        *cur = cur.saturating_sub(1);
                        *cur
                    } else {
                        let init = qmd.v3_dependence_counter().saturating_sub(1);
                        if init > 0 {
                            self.pending_qmds.insert(qmd_va, init);
                        }
                        init
                    };
                    if rem == 0 {
                        self.pending_qmds.remove(&qmd_va);
                        true
                    } else {
                        false
                    }
                }
                // INCREMENT_DEPENDENCE
                0xC => {
                    let entry = self
                        .pending_qmds
                        .entry(qmd_va)
                        .or_insert_with(|| qmd.v3_dependence_counter());
                    *entry = entry.saturating_add(1);
                    false
                }
                _ => false,
            };

            {
                static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if *TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_TRACE").is_some())
                    && COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40
                {
                    let cur_pending = self.pending_qmds.get(&qmd_va).copied();
                    eprintln!(
                        "[qmd-v3] va={qmd_va:#x} act={act:#x} qmd_dep={} pending={cur_pending:?} exec={should_execute} prog={:#x} grid=({},{},{}) dep0=({},{:#x},{})",
                        qmd.v3_dependence_counter(),
                        qmd.v3_program_address(),
                        qmd.v3_cta_raster_width(),
                        qmd.v3_cta_raster_height(),
                        qmd.v3_cta_raster_depth(),
                        qmd.v3_dependent_qmd0_enable(),
                        u64::from(qmd.v3_dependent_qmd0_pointer()) << 8,
                        qmd.v3_dependent_qmd0_action(),
                    );
                }
            }

            if !should_execute {
                continue;
            }

            let indirect_va = root_indirect_grid_va.take();
            self.dispatch_single_qmd_v3(&qmd, indirect_va, deps);

            if qmd.v3_dependent_qmd0_enable() && qmd.v3_dependent_qmd0_pointer() != 0 {
                let dep_va = u64::from(qmd.v3_dependent_qmd0_pointer()) << 8;
                let dep_act = match qmd.v3_dependent_qmd0_action() {
                    1 => Some(2), // QMD_SCHEDULE
                    3 => Some(3), // QMD_INVALIDATE_COPY_SCHEDULE
                    4 => Some(7), // QMD_DECREMENT_DEPENDENCE
                    _ => None,
                };
                if let Some(next_act) = dep_act {
                    queue.push_back((dep_va, next_act));
                }
            }
        }
    }

    /// Executes a single Ampere `NVC7C0_QMDV03_00` descriptor: optional compute
    /// shader dispatch followed by Release0/Release1/Release2 semaphores.
    fn dispatch_single_qmd_v3(
        &mut self,
        qmd: &ComputeQmd,
        indirect_grid_gpu_va: Option<u64>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) where
        R: 'static,
        R::Program: 'static,
    {
        use core::mem::offset_of;
        let read_u32 = |off: usize| self.state.field::<u32>(off);
        let shader_gpu_va = qmd.v3_program_address();
        let mut grid_w = qmd.v3_cta_raster_width();
        let mut grid_h = qmd.v3_cta_raster_height();
        let mut grid_d = qmd.v3_cta_raster_depth();

        static QMD3_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *QMD3_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some()) {
            eprintln!(
                "[compute-qmd3] shader={shader_gpu_va:#x} grid=({grid_w},{grid_h},{grid_d}) ind={indirect_grid_gpu_va:?} rel0={:?} rel1={:?} rel2={:?}",
                qmd.v3_release(0).map(|r| (r.address, r.payload_lo)),
                qmd.v3_release(1).map(|r| (r.address, r.payload_lo)),
                qmd.v3_release(2).map(|r| (r.address, r.payload_lo)),
            );
        }

        self.diag.start();
        let has_valid_indirect = indirect_grid_gpu_va.is_some()
            && shader_gpu_va != 0
            && deps.memory_manager.get_mapped_size(shader_gpu_va, 16) >= 16
            && {
                let mut hdr = [0u8; 16];
                deps.memory_manager
                    .read_bytes_into(shader_gpu_va, &mut hdr, false);
                hdr.iter().any(|&b| b != 0)
            };
        if shader_gpu_va != 0
            && (has_valid_indirect || (grid_w > 0 && grid_h > 0 && grid_d > 0))
            && deps.memory_manager.get_mapped_size(shader_gpu_va, 8) > 0
        {
            self.diag.dispatches += 1;
            let capabilities = deps.context.capabilities();
            let local_memory_size = qmd
                .v3_shader_local_memory_low_size()
                .saturating_add(qmd.v3_shader_local_memory_high_size());
            let raw_shared_memory_size = qmd.v3_shared_memory_size();
            let shared_memory_size = if raw_shared_memory_size
                > capabilities.maximum_compute_shared_memory_size
                && capabilities.supports_buffer_device_address
            {
                raw_shared_memory_size.min(128 * 1024)
            } else {
                raw_shared_memory_size.min(capabilities.maximum_compute_shared_memory_size)
            };

            for index in 0..TOTAL_CP_UNIFORM_BUFFERS {
                // QMDv3 defines 8 hardware constant buffer slots (`0..8`, words[32..48]);
                // indices `>= 8` are not present in QMDv3 and must be cleared cleanly.
                if index >= 8 || !qmd.v3_constant_buffer_valid(index) {
                    deps.buffer_manager.set_compute_uniform_buffer(
                        deps.buffer_cache,
                        deps.memory_manager,
                        index,
                        0,
                        0,
                    );
                    continue;
                }
                let gpu_va = qmd.v3_constant_buffer_addr(index);
                let size = qmd.v3_constant_buffer_size(index);
                deps.buffer_manager.set_compute_uniform_buffer(
                    deps.buffer_cache,
                    deps.memory_manager,
                    index,
                    gpu_va,
                    size,
                );
            }

            self.diag.end_stage(DispatchStage::ConstantBuffers);

            let sampler_pool_gpu_va = (u64::from(
                read_u32(offset_of!(ComputeClassState, set_tex_sampler_pool_a)) & 0x1_FFFF,
            ) << 32)
                | u64::from(read_u32(offset_of!(
                    ComputeClassState,
                    set_tex_sampler_pool_b
                )));
            let texture_pool_gpu_va = (u64::from(
                read_u32(offset_of!(ComputeClassState, set_tex_header_pool_a)) & 0x1_FFFF,
            ) << 32)
                | u64::from(read_u32(offset_of!(
                    ComputeClassState,
                    set_tex_header_pool_b
                )));
            let sampler_pool_maximum_id =
                (read_u32(offset_of!(ComputeClassState, set_tex_sampler_pool_c)) & 0xF_FFFF) as i32;
            let texture_pool_maximum_id =
                (read_u32(offset_of!(ComputeClassState, set_tex_header_pool_c)) & 0x3F_FFFF) as i32;
            let raw_tbi =
                (read_u32(offset_of!(ComputeClassState, set_bindless_texture)) & 0x7) as i32;
            let texture_buffer_index = if raw_tbi == 0 { 2 } else { raw_tbi };

            let pool_state = GpuChannelPoolState::new(
                texture_pool_gpu_va,
                texture_pool_maximum_id,
                texture_buffer_index,
            );
            let mut compute_state = GpuChannelComputeState::new(
                qmd.v3_cta_thread_dimension0().max(1),
                qmd.v3_cta_thread_dimension1().max(1),
                qmd.v3_cta_thread_dimension2().max(1),
                local_memory_size,
                shared_memory_size,
                deps.buffer_manager.has_unaligned_storage_buffers(),
            );

            let code_accessor = ShaderCodeAccessor::new_lazy(deps.memory_manager, shader_gpu_va);
            let mut cs = {
                let bm: &crate::memory::BufferManager = deps.buffer_manager;
                let cb_use_mask =
                    |_is_compute: bool, _stage: usize| bm.get_compute_uniform_buffer_use_mask();
                deps.shader_cache.get_compute_shader(
                    &code_accessor,
                    &pool_state,
                    &compute_state,
                    shader_gpu_va,
                    sampler_pool_maximum_id,
                    capabilities,
                    bm,
                    deps.memory_manager,
                    &cb_use_mask,
                    true,
                )
            };
            self.diag.end_stage(DispatchStage::Shader);

            let pipeline = deps.context.renderer().pipeline();
            deps.texture_manager.set_compute_sampler_pool(
                sampler_pool_gpu_va,
                sampler_pool_maximum_id,
                qmd.v3_sampler_index(),
            );
            deps.texture_manager
                .set_compute_texture_pool(texture_pool_gpu_va, texture_pool_maximum_id);
            deps.texture_manager
                .set_compute_texture_buffer_index(texture_buffer_index);

            if let Some(Some(stage0)) = cs.shaders.first() {
                if let Some(ref info) = stage0.info {
                    for sb in &info.s_buffers {
                        let cb_slot = usize::from(sb.sb_cb_slot);
                        if cb_slot >= TOTAL_CP_UNIFORM_BUFFERS {
                            continue;
                        }
                        let bounds = deps
                            .buffer_manager
                            .get_uniform_buffer_bounds(true, 0, cb_slot);
                        let desc_off = u64::from(sb.sb_cb_offset) * 4;
                        let Some(sb_desc) = read_compute_sb_descriptor_bounds(
                            deps.memory_manager,
                            bounds,
                            desc_off,
                        ) else {
                            continue;
                        };
                        let sb_va = sb_desc.pack_address();
                        // Ampere QMDv3 CB[0] carries either standard 16-byte NVN SSBO
                        // descriptors `(va_lo, va_hi, size, 0)` (4-word aligned, zero
                        // padding, non-zero size within the mapped region) OR packed
                        // 8-byte raw CUDA/DLSS kernel pointers (where word +2 is a
                        // tensor dim or next pointer and padding is non-zero / size is 0).
                        // Honor exact NVN SSBO sizes so compute `signal_modified` never
                        // falsely taints tens of megabytes of unrelated neighboring GPU
                        // allocations (such as vertex/uniform buffers), and fall back to
                        // the contiguous mapped span (up to 64 MiB) only for raw pointers.
                        const AMPERE_MAX_UNKNOWN_STORAGE_SIZE: u64 = 64 * 1024 * 1024;
                        let has_packed_neighbor = info.s_buffers.iter().any(|other| {
                            other.sb_cb_slot == sb.sb_cb_slot
                                && (other.sb_cb_offset == sb.sb_cb_offset + 2
                                    || other.sb_cb_offset == sb.sb_cb_offset + 3)
                        });
                        let all_slot_4word_aligned = info
                            .s_buffers
                            .iter()
                            .filter(|other| other.sb_cb_slot == sb.sb_cb_slot)
                            .all(|other| (other.sb_cb_offset & 3) == 0);
                        let raw_sz = u64::from(sb_desc.size as u32);
                        let candidate_nvn_16b = !has_packed_neighbor
                            && (cb_slot != 0 || all_slot_4word_aligned)
                            && sb_desc.padding == 0
                            && (4..=AMPERE_MAX_UNKNOWN_STORAGE_SIZE).contains(&raw_sz);
                        let is_nvn_16b_ssbo = candidate_nvn_16b
                            && self.mapped_sizes.get_mapped_size(
                                deps.memory_manager,
                                sb_va,
                                raw_sz,
                            ) >= raw_sz;
                        // For unknown-size raw 8-byte pointers (`!is_nvn_16b_ssbo`),
                        // stop at the end of the physically contiguous backing
                        // pool so we never sweep an unrelated adjacent
                        // `NVNmemoryPool` into a stitched 64 MiB MultiRangeBuffer
                        // or falsely `signal_modified` CPU-shared memory.
                        let size = if is_nvn_16b_ssbo {
                            raw_sz
                        } else {
                            self.mapped_sizes.get_contiguous_mapped_size(
                                deps.memory_manager,
                                sb_va,
                                AMPERE_MAX_UNKNOWN_STORAGE_SIZE,
                            )
                        };
                        if crate::frame_dump::is_active() {
                            eprintln!(
                                "[cs-sb] sh={shader_gpu_va:#x} slot={} cb=({cb_slot},off={:#x}) va={sb_va:#x} raw_sz={:#x} pad={:#x} chosen={size:#x}",
                                sb.slot,
                                sb.sb_cb_offset,
                                sb_desc.size as u32,
                                sb_desc.padding as u32
                            );
                        }
                        deps.buffer_manager.set_compute_storage_buffer(
                            deps.buffer_cache,
                            deps.memory_manager,
                            capabilities,
                            usize::from(sb.slot),
                            sb_va,
                            size,
                            sb.flags,
                        );
                    }
                }
            }

            if deps.buffer_manager.has_unaligned_storage_buffers()
                != compute_state.has_unaligned_storage_buffer
            {
                compute_state = GpuChannelComputeState::new(
                    qmd.v3_cta_thread_dimension0().max(1),
                    qmd.v3_cta_thread_dimension1().max(1),
                    qmd.v3_cta_thread_dimension2().max(1),
                    local_memory_size,
                    shared_memory_size,
                    deps.buffer_manager.has_unaligned_storage_buffers(),
                );
                let bm: &crate::memory::BufferManager = deps.buffer_manager;
                let cb_use_mask =
                    |_is_compute: bool, _stage: usize| bm.get_compute_uniform_buffer_use_mask();
                cs = deps.shader_cache.get_compute_shader(
                    &code_accessor,
                    &pool_state,
                    &compute_state,
                    shader_gpu_va,
                    sampler_pool_maximum_id,
                    capabilities,
                    bm,
                    deps.memory_manager,
                    &cb_use_mask,
                    true,
                );
            }

            self.diag.end_stage(DispatchStage::StorageBuffers);

            deps.buffer_manager
                .set_compute_buffer_bindings(&cs.bindings);
            deps.texture_manager.set_compute_bindings(&cs.bindings);
            {
                let bm: &crate::memory::BufferManager = deps.buffer_manager;
                let mm = deps.memory_manager;
                let reader = ComputeCbufReader {
                    buffer_manager: bm,
                    memory_manager: mm,
                };
                let _ = deps.texture_manager.commit_compute_bindings(
                    deps.context.renderer(),
                    reader,
                    mm,
                    deps.physical_memory,
                    deps.texture_pool_cache,
                    deps.sampler_pool_cache,
                    deps.texture_cache,
                    Some(deps.buffer_cache),
                    &cs.specialization_state,
                    Some(deps.support_buffer_updater),
                );
            }
            self.diag.end_stage(DispatchStage::Textures);
            let has_writable_ssbo = cs
                .shaders
                .first()
                .and_then(|s| s.as_ref())
                .and_then(|s| s.info.as_ref())
                .is_some_and(|info| {
                    info.s_buffers.iter().any(|sb| {
                        sb.flags
                            .contains(ryujinx_graphics_shader::enums::BufferUsageFlags::WRITE)
                    })
                });
            static NO_DLSS_HLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static HMMA_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let allow_replace =
                !*NO_DLSS_HLE.get_or_init(|| std::env::var_os("RYUJINX_NO_DLSS_HLE").is_some());
            let trace =
                *HMMA_TRACE.get_or_init(|| std::env::var_os("RYUJINX_HMMA_TRACE").is_some());
            let dst_empty = deps
                .texture_manager
                .compute()
                .last_written_images()
                .is_empty();
            let mut hmma_accelerated = false;
            if cs.uses_hmma {
                if allow_replace && has_writable_ssbo && dst_empty {
                    if self.pending_hmma_chain_src_color.is_none() {
                        self.pending_hmma_chain_src_color =
                            deps.texture_manager.best_compute_color_input();
                    }
                    if self.pending_hmma_tensor_chain.len() < 64 {
                        self.pending_hmma_tensor_chain.push(shader_gpu_va);
                    }
                    // Skip intermediate DLSS neural-network tensor passes starting from
                    // Frame 1 whenever a color input is already captured for the final
                    // HLE upscaler pass — avoids compiling giant HMMA compute PSOs (~22s
                    // each on Intel Vulkan) whose SSBO outputs are never consumed.
                    if self.confirmed_hmma_tensor_shaders.contains(&shader_gpu_va)
                        || self.pending_hmma_chain_src_color.is_some()
                        || self.last_non_hmma_color_input.is_some()
                    {
                        hmma_accelerated = true;
                    }
                    if trace && !self.confirmed_hmma_tensor_shaders.contains(&shader_gpu_va) {
                        let _ = deps.texture_manager.try_accelerate_hmma_upscaler(
                            shader_gpu_va,
                            (grid_w, grid_h, grid_d),
                            cs.uses_global_bda,
                            has_writable_ssbo,
                            true,
                            cs.hmma_srgb_to_linear,
                            self.pending_hmma_chain_src_color.as_ref(),
                            self.last_non_hmma_color_input.as_ref(),
                            false,
                            true,
                        );
                    }
                } else {
                    let in_hmma_chain = self.pending_hmma_tensor_chain.len() >= 2;
                    hmma_accelerated = deps.texture_manager.try_accelerate_hmma_upscaler(
                        shader_gpu_va,
                        (grid_w, grid_h, grid_d),
                        cs.uses_global_bda,
                        has_writable_ssbo,
                        in_hmma_chain,
                        cs.hmma_srgb_to_linear,
                        self.pending_hmma_chain_src_color.as_ref(),
                        self.last_non_hmma_color_input.as_ref(),
                        allow_replace,
                        trace,
                    );
                    if hmma_accelerated {
                        for va in self.pending_hmma_tensor_chain.drain(..) {
                            self.confirmed_hmma_tensor_shaders.insert(va);
                        }
                        self.pending_hmma_chain_src_color = None;
                        self.last_non_hmma_color_input = None;
                    } else {
                        self.pending_hmma_tensor_chain.clear();
                        self.pending_hmma_chain_src_color = None;
                    }
                }
            } else if allow_replace && self.pending_hmma_tensor_chain.len() >= 2 && !dst_empty {
                // Multi-pass Switch 2 DLSS UNet chains often finish with a
                // non-HMMA reconstruction compute shader (FP16/FP32 vector ops)
                // that combines the skipped HMMA SSBO tensors with the low-res
                // color/depth/motion inputs to produce the upscaled display
                // image (e.g. Fast Fusion 540p -> 1080p). Accelerate it cleanly
                // with our native GPU linear upscaler instead of running it on
                // uninitialized SSBOs.
                hmma_accelerated = deps.texture_manager.try_accelerate_hmma_upscaler(
                    shader_gpu_va,
                    (grid_w, grid_h, grid_d),
                    cs.uses_global_bda,
                    has_writable_ssbo,
                    true,
                    cs.hmma_srgb_to_linear,
                    self.pending_hmma_chain_src_color.as_ref(),
                    self.last_non_hmma_color_input.as_ref(),
                    allow_replace,
                    trace,
                );
                if hmma_accelerated {
                    for va in self.pending_hmma_tensor_chain.drain(..) {
                        self.confirmed_hmma_tensor_shaders.insert(va);
                    }
                    self.pending_hmma_chain_src_color = None;
                    self.last_non_hmma_color_input = None;
                } else {
                    self.pending_hmma_tensor_chain.clear();
                    self.pending_hmma_chain_src_color = None;
                    self.last_non_hmma_color_input =
                        deps.texture_manager.best_compute_color_input();
                }
            } else {
                self.pending_hmma_tensor_chain.clear();
                self.pending_hmma_chain_src_color = None;
                self.last_non_hmma_color_input = deps.texture_manager.best_compute_color_input();
            }
            self.diag.end_stage(DispatchStage::Upscaler);
            let mut indirect_range: Option<ryujinx_graphics_gal::BufferRange> = None;
            if !hmma_accelerated {
                if let Some(ind_va) = indirect_grid_gpu_va {
                    let mr = deps.buffer_cache.translate_and_create_multi_buffers(
                        deps.memory_manager,
                        ind_va,
                        12,
                        crate::memory::BufferStage::Indirect,
                    );
                    let br = deps.buffer_cache.get_buffer_range_from_multi(
                        &mr,
                        crate::memory::BufferStage::Indirect,
                        false,
                    );
                    if br.handle != ryujinx_graphics_gal::BufferHandle::NULL {
                        indirect_range = Some(br);
                    }
                    if indirect_range.is_none() {
                        // Fallback when the indirect range is unmapped: flush & read 12 bytes.
                        let mut buf = [0u8; 12];
                        deps.memory_manager.read_bytes_into(ind_va, &mut buf, true);
                        grid_w = i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
                        grid_h = i32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
                        grid_d = i32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
                    }
                }
                if let Some(host_program) = cs.host_program.as_any().downcast_ref::<R::Program>() {
                    pipeline.set_program(host_program);
                }
                self.diag.end_stage(DispatchStage::Dispatch);
                if cs.uses_global_bda && deps.context.capabilities().supports_buffer_device_address
                {
                    let current = deps.context.sequence_number();
                    let sequence = deps
                        .guest_writes
                        .prepare_bda_sync(current, deps.buffer_cache);
                    self.diag.bda_dispatches += 1;
                    self.diag.bda_searches += u64::from(sequence == current);
                    deps.support_buffer_updater.sync_bda_page_table(
                        deps.context.renderer(),
                        deps.buffer_cache,
                        deps.texture_cache,
                        deps.memory_manager,
                        sequence,
                    );
                }
                self.diag.end_stage(DispatchStage::BdaTable);
                if shared_memory_size > capabilities.maximum_compute_shared_memory_size
                    && capabilities.supports_buffer_device_address
                {
                    let stride = (u64::from(shared_memory_size as u32) + 15) & !15;
                    let total_wgs = if indirect_range.is_some() {
                        // Indirect dispatch grid dimensions live on the GPU;
                        // `ensure_shared_mem_scratch` indexes slots with a
                        // power-of-2 ring mask, so reserving 1024 slots keeps
                        // concurrent workgroups collision-free without a CPU readback.
                        1024
                    } else {
                        u64::from(grid_w.max(1) as u32)
                            .saturating_mul(u64::from(grid_h.max(1) as u32))
                            .saturating_mul(u64::from(grid_d.max(1) as u32))
                    };
                    deps.support_buffer_updater.ensure_shared_mem_scratch(
                        deps.context.renderer(),
                        total_wgs,
                        stride,
                    );
                }
                deps.buffer_manager.commit_compute_bindings(
                    deps.context.renderer(),
                    deps.buffer_cache,
                    deps.support_buffer_updater,
                );
                self.diag.end_stage(DispatchStage::Buffers);
            }
            if crate::frame_dump::is_active() {
                deps.texture_manager.frame_dump_flush_gfx();
            }
            if crate::frame_dump::is_active() {
                eprintln!(
                    "[cs-meta] sh={shader_gpu_va:#x} grid=({grid_w},{grid_h},{grid_d}) smem={shared_memory_size} lmem={local_memory_size} bda={}",
                    cs.uses_global_bda
                );
            }
            static CS_INSPECT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *CS_INSPECT.get_or_init(|| std::env::var_os("RYUJINX_CS_INSPECT").is_some())
                && grid_w == 1
                && grid_h == 1
                && grid_d == 1
            {
                if let Some(Some(stage0)) = cs.shaders.first() {
                    if let Some(ref info) = stage0.info {
                        if info.s_buffers.len() >= 9 {
                            let mut s = format!(
                                "[cs-in] sh={shader_gpu_va:#x} smem={shared_memory_size} lmem={local_memory_size}"
                            );
                            for sb in &info.s_buffers {
                                if !matches!(sb.slot, 0 | 3 | 4 | 5) {
                                    continue;
                                }
                                let cb_slot = usize::from(sb.sb_cb_slot);
                                if cb_slot >= TOTAL_CP_UNIFORM_BUFFERS {
                                    continue;
                                }
                                let bounds = deps
                                    .buffer_manager
                                    .get_uniform_buffer_bounds(true, 0, cb_slot);
                                let desc_off = u64::from(sb.sb_cb_offset) * 4;
                                if let Some(sb_desc) = read_compute_sb_descriptor_bounds(
                                    deps.memory_manager,
                                    bounds,
                                    desc_off,
                                ) {
                                    let va = sb_desc.pack_address();
                                    let (w0, w1, w23) = if va != 0
                                        && deps.memory_manager.is_mapped(va)
                                    {
                                        let a: u32 =
                                            unsafe { deps.memory_manager.read_val(va, false) };
                                        let b: u32 = if deps.memory_manager.is_mapped(va + 4) {
                                            unsafe { deps.memory_manager.read_val(va + 4, false) }
                                        } else {
                                            0
                                        };
                                        let c: u32 = if deps.memory_manager.is_mapped(va + 92) {
                                            unsafe { deps.memory_manager.read_val(va + 92, false) }
                                        } else {
                                            0
                                        };
                                        (a, b, c)
                                    } else {
                                        (0xdead_beef, 0, 0)
                                    };
                                    use std::fmt::Write as _;
                                    let _ = write!(
                                        s,
                                        " s{}=(va={va:#x},sz={:#x},w0={w0:#x},w1={w1:#x},w92={w23:#x})",
                                        sb.slot, sb_desc.size as u32
                                    );
                                }
                            }
                            eprintln!("{s}");
                        }
                    }
                }
            }
            if !hmma_accelerated {
                if let Some(ind_range) = indirect_range {
                    pipeline.dispatch_compute_indirect(ind_range);
                } else {
                    pipeline.dispatch_compute(grid_w, grid_h, grid_d);
                }
                if cs.uses_global_bda_write {
                    static BDA_SH_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    static BDA_SH_LOG: std::sync::atomic::AtomicU32 =
                        std::sync::atomic::AtomicU32::new(0);
                    if *BDA_SH_DIAG.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
                    {
                        let n = BDA_SH_LOG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if n < 12 {
                            eprintln!(
                                "[diag-bda-cs] #{n} path=std sh={shader_gpu_va:#x} grid=({grid_w},{grid_h},{grid_d}) w_ssbo={has_writable_ssbo}"
                            );
                        }
                    }
                    deps.context.bump_bda_write_epoch();
                } else if has_writable_ssbo {
                    deps.context.bump_gpu_write_epoch();
                }
            }
            if crate::frame_dump::is_active() {
                deps.texture_manager
                    .frame_dump_flush_compute(shader_gpu_va, (grid_w, grid_h, grid_d));
            }
        }
        self.diag.end_stage(DispatchStage::Dispatch);

        for idx in 0..3 {
            if let Some(rel) = qmd.v3_release(idx) {
                release_qmd_v3_semaphore(deps.context, deps.memory_manager, deps.guest_writes, rel);
            }
        }
        self.diag.end_stage(DispatchStage::Release);
    }

    fn dispatch_single_qmd(&mut self, qmd: &ComputeQmd, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
        R::Program: 'static,
    {
        use core::mem::offset_of;
        let read_u32 = |off: usize| self.state.field::<u32>(off);

        let prog_hi =
            u64::from(read_u32(offset_of!(ComputeClassState, set_program_region_a)) & 0x1_FFFF);
        let prog_lo = u64::from(read_u32(offset_of!(
            ComputeClassState,
            set_program_region_b
        )));
        let program_region = (prog_hi << 32) | prog_lo;
        let shader_gpu_va = program_region.wrapping_add(u64::from(qmd.program_offset() as u32));

        static QMD_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *QMD_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some()) {
            eprintln!(
                "[compute-qmd] prog_region={program_region:#x} offset={:#x} shader={shader_gpu_va:#x} ver={}.{} rel0={} rel1={} mapped={}",
                qmd.program_offset() as u32,
                qmd.qmd_major_version(),
                qmd.qmd_version(),
                qmd.semaphore_release_enable0(),
                qmd.semaphore_release_enable1(),
                deps.memory_manager.get_mapped_size(shader_gpu_va, 8)
            );
        }

        let capabilities = deps.context.capabilities();
        let local_memory_size = qmd
            .shader_local_memory_low_size()
            .saturating_add(qmd.shader_local_memory_high_size());
        let raw_shared_memory_size = qmd.shared_memory_size();
        let shared_memory_size = if raw_shared_memory_size
            > capabilities.maximum_compute_shared_memory_size
            && capabilities.supports_buffer_device_address
        {
            raw_shared_memory_size.min(128 * 1024)
        } else {
            raw_shared_memory_size.min(capabilities.maximum_compute_shared_memory_size)
        };

        for index in 0..TOTAL_CP_UNIFORM_BUFFERS {
            if !qmd.constant_buffer_valid(index) {
                // Explicitly unbind disabled CB slots so stale bindings from a
                // prior dispatch cannot bleed into the new compute kernel.
                deps.buffer_manager.set_compute_uniform_buffer(
                    deps.buffer_cache,
                    deps.memory_manager,
                    index,
                    0,
                    0,
                );
                continue;
            }
            let gpu_va = u64::from(qmd.constant_buffer_addr_lower(index) as u32)
                | (u64::from(qmd.constant_buffer_addr_upper(index) as u32) << 32);
            let size = u64::from(qmd.constant_buffer_size(index) as u32);
            deps.buffer_manager.set_compute_uniform_buffer(
                deps.buffer_cache,
                deps.memory_manager,
                index,
                gpu_va,
                size,
            );
        }

        let sampler_pool_gpu_va =
            (u64::from(read_u32(offset_of!(ComputeClassState, set_tex_sampler_pool_a)) & 0x1_FFFF)
                << 32)
                | u64::from(read_u32(offset_of!(
                    ComputeClassState,
                    set_tex_sampler_pool_b
                )));
        let texture_pool_gpu_va =
            (u64::from(read_u32(offset_of!(ComputeClassState, set_tex_header_pool_a)) & 0x1_FFFF)
                << 32)
                | u64::from(read_u32(offset_of!(
                    ComputeClassState,
                    set_tex_header_pool_b
                )));
        let sampler_pool_maximum_id =
            (read_u32(offset_of!(ComputeClassState, set_tex_sampler_pool_c)) & 0xF_FFFF) as i32;
        let texture_pool_maximum_id =
            (read_u32(offset_of!(ComputeClassState, set_tex_header_pool_c)) & 0x3F_FFFF) as i32;
        let raw_tbi = (read_u32(offset_of!(ComputeClassState, set_bindless_texture)) & 0x7) as i32;
        let texture_buffer_index = if qmd.qmd_major_version() >= 3 && raw_tbi == 0 {
            2
        } else {
            raw_tbi
        };

        let pool_state = GpuChannelPoolState::new(
            texture_pool_gpu_va,
            texture_pool_maximum_id,
            texture_buffer_index,
        );
        let mut compute_state = GpuChannelComputeState::new(
            qmd.cta_thread_dimension0(),
            qmd.cta_thread_dimension1(),
            qmd.cta_thread_dimension2(),
            local_memory_size,
            shared_memory_size,
            deps.buffer_manager.has_unaligned_storage_buffers(),
        );

        if deps.memory_manager.get_mapped_size(shader_gpu_va, 8) == 0 {
            return;
        }
        let code_accessor = ShaderCodeAccessor::new_lazy(deps.memory_manager, shader_gpu_va);

        let is_ampere_qmd = qmd.qmd_major_version() >= 3;
        let mut cs = {
            let bm: &crate::memory::BufferManager = deps.buffer_manager;
            let cb_use_mask =
                |_is_compute: bool, _stage: usize| bm.get_compute_uniform_buffer_use_mask();
            deps.shader_cache.get_compute_shader(
                &code_accessor,
                &pool_state,
                &compute_state,
                shader_gpu_va,
                sampler_pool_maximum_id,
                capabilities,
                bm,
                deps.memory_manager,
                &cb_use_mask,
                is_ampere_qmd,
            )
        };

        let pipeline = deps.context.renderer().pipeline();
        if let Some(host_program) = cs.host_program.as_any().downcast_ref::<R::Program>() {
            pipeline.set_program(host_program);
        }

        deps.texture_manager.set_compute_sampler_pool(
            sampler_pool_gpu_va,
            sampler_pool_maximum_id,
            qmd.sampler_index(),
        );
        deps.texture_manager
            .set_compute_texture_pool(texture_pool_gpu_va, texture_pool_maximum_id);
        deps.texture_manager
            .set_compute_texture_buffer_index(texture_buffer_index);

        if let Some(Some(stage0)) = cs.shaders.first() {
            if let Some(ref info) = stage0.info {
                for sb in &info.s_buffers {
                    let bounds = deps.buffer_manager.get_uniform_buffer_bounds(
                        true,
                        0,
                        usize::from(sb.sb_cb_slot),
                    );
                    let desc_off = u64::from(sb.sb_cb_offset) * 4;
                    let Some(sb_desc) =
                        read_compute_sb_descriptor_bounds(deps.memory_manager, bounds, desc_off)
                    else {
                        continue;
                    };
                    let sb_va = sb_desc.pack_address();
                    let size = if usize::from(sb.sb_cb_slot) == DRIVER_RESERVED_UNIFORM_BUFFER {
                        u64::from(sb_desc.size as u32)
                    } else {
                        self.mapped_sizes.get_mapped_size(
                            deps.memory_manager,
                            sb_va,
                            MAX_UNKNOWN_STORAGE_SIZE,
                        )
                    };
                    deps.buffer_manager.set_compute_storage_buffer(
                        deps.buffer_cache,
                        deps.memory_manager,
                        capabilities,
                        usize::from(sb.slot),
                        sb_va,
                        size,
                        sb.flags,
                    );
                }
            }
        }

        if deps.buffer_manager.has_unaligned_storage_buffers()
            != compute_state.has_unaligned_storage_buffer
        {
            compute_state = GpuChannelComputeState::new(
                qmd.cta_thread_dimension0(),
                qmd.cta_thread_dimension1(),
                qmd.cta_thread_dimension2(),
                local_memory_size,
                shared_memory_size,
                deps.buffer_manager.has_unaligned_storage_buffers(),
            );
            let bm: &crate::memory::BufferManager = deps.buffer_manager;
            let cb_use_mask =
                |_is_compute: bool, _stage: usize| bm.get_compute_uniform_buffer_use_mask();
            cs = deps.shader_cache.get_compute_shader(
                &code_accessor,
                &pool_state,
                &compute_state,
                shader_gpu_va,
                sampler_pool_maximum_id,
                capabilities,
                bm,
                deps.memory_manager,
                &cb_use_mask,
                is_ampere_qmd,
            );
            if let Some(host_program) = cs.host_program.as_any().downcast_ref::<R::Program>() {
                pipeline.set_program(host_program);
            }
        }

        deps.buffer_manager
            .set_compute_buffer_bindings(&cs.bindings);
        deps.texture_manager.set_compute_bindings(&cs.bindings);

        {
            let bm: &crate::memory::BufferManager = deps.buffer_manager;
            let mm = deps.memory_manager;
            let reader = ComputeCbufReader {
                buffer_manager: bm,
                memory_manager: mm,
            };
            let _ = deps.texture_manager.commit_compute_bindings(
                deps.context.renderer(),
                reader,
                mm,
                deps.physical_memory,
                deps.texture_pool_cache,
                deps.sampler_pool_cache,
                deps.texture_cache,
                Some(deps.buffer_cache),
                &cs.specialization_state,
                Some(deps.support_buffer_updater),
            );
        }

        if cs.uses_global_bda && deps.context.capabilities().supports_buffer_device_address {
            let sequence = deps
                .guest_writes
                .prepare_bda_sync(deps.context.sequence_number(), deps.buffer_cache);
            deps.support_buffer_updater.sync_bda_page_table(
                deps.context.renderer(),
                deps.buffer_cache,
                deps.texture_cache,
                deps.memory_manager,
                sequence,
            );
        }
        if shared_memory_size > capabilities.maximum_compute_shared_memory_size
            && capabilities.supports_buffer_device_address
        {
            let stride = (u64::from(shared_memory_size as u32) + 15) & !15;
            let total_wgs = u64::from(qmd.cta_raster_width().max(1) as u32)
                .saturating_mul(u64::from(qmd.cta_raster_height().max(1) as u32))
                .saturating_mul(u64::from(qmd.cta_raster_depth().max(1) as u32));
            deps.support_buffer_updater.ensure_shared_mem_scratch(
                deps.context.renderer(),
                total_wgs,
                stride,
            );
        }
        deps.buffer_manager.commit_compute_bindings(
            deps.context.renderer(),
            deps.buffer_cache,
            deps.support_buffer_updater,
        );

        if crate::frame_dump::is_active() {
            deps.texture_manager.frame_dump_flush_gfx();
        }
        let has_writable_ssbo = cs
            .shaders
            .first()
            .and_then(|s| s.as_ref())
            .and_then(|s| s.info.as_ref())
            .is_some_and(|info| {
                info.s_buffers.iter().any(|sb| {
                    sb.flags
                        .contains(ryujinx_graphics_shader::enums::BufferUsageFlags::WRITE)
                })
            });
        pipeline.dispatch_compute(
            qmd.cta_raster_width(),
            qmd.cta_raster_height(),
            qmd.cta_raster_depth(),
        );
        if cs.uses_global_bda_write {
            static BDA_SH_DIAG2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static BDA_SH_LOG2: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if *BDA_SH_DIAG2.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some()) {
                let n = BDA_SH_LOG2.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 12 {
                    eprintln!(
                        "[diag-bda-cs] #{n} path=amp sh={shader_gpu_va:#x} grid=({},{},{}) w_ssbo={has_writable_ssbo}",
                        qmd.cta_raster_width(),
                        qmd.cta_raster_height(),
                        qmd.cta_raster_depth(),
                    );
                }
            }
            deps.context.bump_bda_write_epoch();
        } else if has_writable_ssbo {
            deps.context.bump_gpu_write_epoch();
        }
        if crate::frame_dump::is_active() {
            pipeline.barrier();
            deps.texture_manager.frame_dump_flush_compute(
                shader_gpu_va,
                (
                    qmd.cta_raster_width(),
                    qmd.cta_raster_height(),
                    qmd.cta_raster_depth(),
                ),
            );
        }

        // Emit QMD completion semaphores (Release0 / Release1) after compute dispatch.
        if qmd.semaphore_release_enable0() {
            let addr = u64::from(qmd.release0_address_lower() as u32)
                | (u64::from((qmd.release0_address_upper() as u32) & 0x1_FFFF) << 32);
            release_qmd_semaphore(
                deps.context,
                deps.memory_manager,
                addr,
                qmd.release0_payload(),
                qmd.release0_structure_size(),
                qmd.release0_reduction_enable(),
                qmd.release0_reduction_op(),
                qmd.release0_reduction_format(),
            );
        }
        if qmd.semaphore_release_enable1() {
            let addr = u64::from(qmd.release1_address_lower() as u32)
                | (u64::from((qmd.release1_address_upper() as u32) & 0x1_FFFF) << 32);
            release_qmd_semaphore(
                deps.context,
                deps.memory_manager,
                addr,
                qmd.release1_payload(),
                qmd.release1_structure_size(),
                qmd.release1_reduction_enable(),
                qmd.release1_reduction_op(),
                qmd.release1_reduction_format(),
            );
        }
    }
}

/// Bulk constant-buffer reader for compute texture/image binding commits.
struct ComputeCbufReader<'a> {
    buffer_manager: &'a crate::memory::BufferManager,
    memory_manager: &'a crate::memory::MemoryManager,
}

impl crate::image::texture_bindings_manager::CbufWordReader for ComputeCbufReader<'_> {
    #[inline]
    fn read_word(&self, _stage_index: usize, cbuf_slot: i32, word_offset: i32) -> i32 {
        if cbuf_slot < 0 || (cbuf_slot as usize) >= TOTAL_CP_UNIFORM_BUFFERS {
            return 0;
        }
        let bounds = self
            .buffer_manager
            .get_uniform_buffer_bounds(true, 0, cbuf_slot as usize);
        let byte_off = u64::from(word_offset as u32) * 4;
        let mut bytes = [0u8; 4];
        if read_bounds_bytes(self.memory_manager, bounds, byte_off, &mut bytes) {
            i32::from_le_bytes(bytes)
        } else {
            0
        }
    }

    fn read_words_strided(
        &self,
        stage_index: usize,
        cbuf_slot: i32,
        start_word: i32,
        word_stride: i32,
        out: &mut [i32],
    ) {
        if out.is_empty() {
            return;
        }
        if cbuf_slot < 0 || (cbuf_slot as usize) >= TOTAL_CP_UNIFORM_BUFFERS {
            out.fill(0);
            return;
        }
        if start_word < 0 || word_stride <= 0 {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = self.read_word(
                    stage_index,
                    cbuf_slot,
                    start_word.wrapping_add((i as i32).wrapping_mul(word_stride)),
                );
            }
            return;
        }
        let stride_u = word_stride as usize;
        let span_words = (out.len() - 1).saturating_mul(stride_u).saturating_add(1);
        let span_bytes = span_words.saturating_mul(4);
        if span_bytes > 262_144 {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = self.read_word(
                    stage_index,
                    cbuf_slot,
                    start_word.wrapping_add((i as i32).wrapping_mul(word_stride)),
                );
            }
            return;
        }
        let bounds = self
            .buffer_manager
            .get_uniform_buffer_bounds(true, 0, cbuf_slot as usize);
        let byte_off = (start_word as u64) * 4;
        thread_local! {
            static CP_CBUF_BULK_SCRATCH: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        CP_CBUF_BULK_SCRATCH.with(|cell| {
            let mut raw = cell.borrow_mut();
            if raw.len() < span_bytes {
                raw.resize(span_bytes, 0);
            }
            let buf = &mut raw[..span_bytes];
            buf.fill(0);
            let _ = read_bounds_bytes(self.memory_manager, bounds, byte_off, buf);
            let byte_stride = stride_u * 4;
            for (i, dst) in out.iter_mut().enumerate() {
                let off = i * byte_stride;
                *dst = i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
            }
        });
    }
}

/// Reads `out.len()` bytes across potentially non-contiguous physical sub-ranges of `bounds`.
fn read_bounds_bytes(
    memory_manager: &crate::memory::MemoryManager,
    bounds: &crate::memory::BufferBounds,
    mut byte_off: u64,
    out: &mut [u8],
) -> bool {
    let mut written = 0usize;
    for i in 0..bounds.range.count() {
        let sub = bounds.range.get_sub_range(i);
        if byte_off >= sub.size() {
            byte_off -= sub.size();
            continue;
        }
        if sub.address() == PTE_UNMAPPED {
            return false;
        }
        let avail = (sub.size() - byte_off) as usize;
        let take = avail.min(out.len() - written);
        memory_manager.physical().read(
            sub.address().wrapping_add(byte_off),
            &mut out[written..written + take],
        );
        written += take;
        byte_off = 0;
        if written == out.len() {
            return true;
        }
    }
    false
}

/// Reads a storage-buffer descriptor from a compute uniform buffer spanning
/// potentially non-contiguous physical GPU pages.
fn read_compute_sb_descriptor_bounds(
    memory_manager: &crate::memory::MemoryManager,
    bounds: &crate::memory::BufferBounds,
    byte_off: u64,
) -> Option<SbDescriptor> {
    let mut bytes = [0u8; core::mem::size_of::<SbDescriptor>()];
    if !read_bounds_bytes(memory_manager, bounds, byte_off, &mut bytes) {
        return None;
    }
    let w = |i: usize| {
        u32::from_le_bytes([
            bytes[i * 4],
            bytes[i * 4 + 1],
            bytes[i * 4 + 2],
            bytes[i * 4 + 3],
        ])
    };
    Some(SbDescriptor {
        address_low: w(0),
        address_high: w(1),
        size: w(2) as i32,
        padding: w(3) as i32,
    })
}

/// Writes a Maxwell compute QMD Release0/Release1 semaphore (with optional
/// 16-byte timestamp and reduction operation) to guest GPU memory.
#[allow(clippy::too_many_arguments)]
fn release_qmd_semaphore<R: Renderer>(
    context: &crate::gpu_context::GpuContext<R>,
    memory_manager: &crate::memory::MemoryManager,
    address: u64,
    payload: i32,
    structure_size: super::compute_qmd_enums::StructureSize,
    reduction_enable: bool,
    reduction_op: super::compute_qmd_enums::ReductionOp,
    reduction_format: super::compute_qmd_enums::ReductionFormat,
) {
    use super::compute_qmd_enums::{ReductionFormat, ReductionOp, StructureSize};
    if let Some(sp_id) = crate::synchronization::try_decode_syncpt_shim(address) {
        context.advance_sequence();
        context.create_host_sync_if_needed(crate::synchronization::HostSyncFlags::STRICT_SYNCPOINT);
        context.synchronization().increment_syncpoint(sp_id);
        return;
    }
    if address == 0 || !memory_manager.is_mapped(address) {
        return;
    }
    memory_manager.mark_report_page(address);
    let final_val = if reduction_enable {
        // SAFETY: `address` was verified mapped above.
        let mem: i32 = unsafe { memory_manager.read_val(address, false) };
        let signed = matches!(reduction_format, ReductionFormat::Signed32);
        match reduction_op {
            ReductionOp::RedAdd => mem.wrapping_add(payload),
            ReductionOp::RedMin => {
                if signed {
                    mem.min(payload)
                } else {
                    (mem as u32).min(payload as u32) as i32
                }
            }
            ReductionOp::RedMax => {
                if signed {
                    mem.max(payload)
                } else {
                    (mem as u32).max(payload as u32) as i32
                }
            }
            ReductionOp::RedInc => {
                if (mem as u32) < (payload as u32) {
                    mem.wrapping_add(1)
                } else {
                    0
                }
            }
            ReductionOp::RedDec => {
                if (mem as u32) > 0 && (mem as u32) <= (payload as u32) {
                    mem.wrapping_sub(1)
                } else {
                    payload
                }
            }
            ReductionOp::RedAnd => mem & payload,
            ReductionOp::RedOr => mem | payload,
            ReductionOp::RedXor => mem ^ payload,
        }
    } else {
        payload
    };
    if matches!(structure_size, StructureSize::FourWords) {
        let mut buf = [0u8; 16];
        buf[0..4].copy_from_slice(&final_val.to_le_bytes());
        buf[8..16].copy_from_slice(&context.get_timestamp().to_le_bytes());
        memory_manager.write_tracked_resource(address, &buf);
    } else {
        memory_manager.write_tracked_resource(address, &final_val.to_le_bytes());
    }
    context.advance_sequence();
}

/// Writes an Ampere `NVC7C0_QMDV03_00` completion semaphore (Release0/1/2),
/// handling syncpoint shims, 32/64-bit payloads, reductions, and timestamps.
fn release_qmd_v3_semaphore<R: Renderer>(
    context: &crate::gpu_context::GpuContext<R>,
    memory_manager: &crate::memory::MemoryManager,
    guest_writes: &GuestWriteJournal,
    rel: super::compute_qmd::QmdV3Release,
) {
    if let Some(sp_id) = crate::synchronization::try_decode_syncpt_shim(rel.address) {
        context.advance_sequence();
        context.create_host_sync_if_needed(crate::synchronization::HostSyncFlags::STRICT_SYNCPOINT);
        context.synchronization().increment_syncpoint(sp_id);
        return;
    }
    if rel.address == 0 || !memory_manager.is_mapped(rel.address) {
        return;
    }
    let signed = rel.reduction_format == 1;
    if rel.payload64 {
        let payload = u64::from(rel.payload_lo) | (u64::from(rel.payload_hi) << 32);
        let final_val = if rel.reduction_enable {
            // SAFETY: `rel.address` was verified mapped above.
            let mem: u64 = unsafe { memory_manager.read_val(rel.address, false) };
            match rel.reduction_op {
                0 => mem.wrapping_add(payload),
                1 => {
                    if signed {
                        (mem as i64).min(payload as i64) as u64
                    } else {
                        mem.min(payload)
                    }
                }
                2 => {
                    if signed {
                        (mem as i64).max(payload as i64) as u64
                    } else {
                        mem.max(payload)
                    }
                }
                3 => {
                    if mem < payload {
                        mem.wrapping_add(1)
                    } else {
                        0
                    }
                }
                4 => {
                    if mem > 0 && mem <= payload {
                        mem.wrapping_sub(1)
                    } else {
                        payload
                    }
                }
                5 => mem & payload,
                6 => mem | payload,
                _ => mem ^ payload,
            }
        } else {
            payload
        };
        if rel.structure_size == 0 {
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(&final_val.to_le_bytes());
            buf[8..16].copy_from_slice(&context.get_timestamp().to_le_bytes());
            memory_manager.write_tracked_resource(rel.address, &buf);
        } else {
            memory_manager.write_tracked_resource(rel.address, &final_val.to_le_bytes());
        }
    } else {
        let payload = rel.payload_lo;
        let final_val = if rel.reduction_enable {
            // SAFETY: `rel.address` was verified mapped above.
            let mem: u32 = unsafe { memory_manager.read_val(rel.address, false) };
            match rel.reduction_op {
                0 => mem.wrapping_add(payload),
                1 => {
                    if signed {
                        (mem as i32).min(payload as i32) as u32
                    } else {
                        mem.min(payload)
                    }
                }
                2 => {
                    if signed {
                        (mem as i32).max(payload as i32) as u32
                    } else {
                        mem.max(payload)
                    }
                }
                3 => {
                    if mem < payload {
                        mem.wrapping_add(1)
                    } else {
                        0
                    }
                }
                4 => {
                    if mem > 0 && mem <= payload {
                        mem.wrapping_sub(1)
                    } else {
                        payload
                    }
                }
                5 => mem & payload,
                6 => mem | payload,
                _ => mem ^ payload,
            }
        } else {
            payload
        };
        match rel.structure_size {
            0 => {
                let mut buf = [0u8; 16];
                buf[0..4].copy_from_slice(&final_val.to_le_bytes());
                buf[8..16].copy_from_slice(&context.get_timestamp().to_le_bytes());
                memory_manager.write_tracked_resource(rel.address, &buf);
            }
            2 => {
                let mut buf = [0u8; 8];
                buf[0..4].copy_from_slice(&final_val.to_le_bytes());
                buf[4..8].copy_from_slice(&rel.payload_hi.to_le_bytes());
                memory_manager.write_tracked_resource(rel.address, &buf);
            }
            _ => {
                memory_manager.write_tracked_resource(rel.address, &final_val.to_le_bytes());
            }
        }
    }
    // No structure is larger than 16 bytes.
    guest_writes.record_gpu_va(memory_manager, rel.address, 16);
    guest_writes.advance_sequence(context);
}

/// Reads a storage-buffer descriptor from physical memory.
#[allow(dead_code)]
fn read_compute_sb_descriptor(
    memory_manager: &crate::memory::MemoryManager,
    address: u64,
) -> SbDescriptor {
    let mut bytes = [0u8; core::mem::size_of::<SbDescriptor>()];
    memory_manager.physical().read(address, &mut bytes);
    let word = |idx: usize| -> u32 {
        let start = idx * 4;
        u32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ])
    };
    SbDescriptor {
        address_low: word(0),
        address_high: word(1),
        size: word(2) as i32,
        padding: word(3) as i32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
    use crate::engine::test_utils::MockRenderer;
    use crate::graphics_config::GraphicsConfig;
    use crate::memory::memory_manager::PhysicalMemoryOps;
    use crate::memory::{MemoryManager, PteKind};
    use parking_lot::Mutex;
    use ryujinx_common::configuration::DirtyHacks;

    /// Flat byte-addressed physical memory backing.
    struct TestMem(Mutex<Vec<u8>>);

    impl PhysicalMemoryOps for TestMem {
        fn read(&self, pa: u64, data: &mut [u8]) {
            let m = self.0.lock();
            let s = pa as usize;
            data.copy_from_slice(&m[s..s + data.len()]);
        }
        fn read_tracked(&self, pa: u64, data: &mut [u8]) {
            self.read(pa, data);
        }
        fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
            let mut v = vec![0u8; size];
            self.read(pa, &mut v);
            v
        }
        fn write(&self, pa: u64, data: &[u8]) {
            let mut m = self.0.lock();
            let s = pa as usize;
            m[s..s + data.len()].copy_from_slice(data);
        }
        fn write_tracked_resource(&self, pa: u64, data: &[u8]) {
            self.write(pa, data);
        }
        fn write_untracked(&self, pa: u64, data: &[u8]) {
            self.write(pa, data);
        }
        fn write_with_redundancy_check(&self, pa: u64, data: &[u8]) -> bool {
            self.write(pa, data);
            true
        }
        fn is_mapped(&self, _pa: u64) -> bool {
            true
        }
    }

    fn make_engine() -> (ComputeClass<MockRenderer>, Arc<MemoryManager>) {
        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        let channel = Arc::new(GpuChannel::new(Arc::new(GPFifoDevice::new())));
        let mm = MemoryManager::new(Box::new(TestMem(Mutex::new(vec![0u8; 0x10000]))));
        // Identity-map GPU VA 0x1000..0x11000 -> PA 0x0000..0x10000.
        mm.map(0, 0x1000, 0x10000, PteKind::Pitch);
        let mm = Arc::new(mm);
        channel.bind_memory(Arc::clone(&mm));
        (ComputeClass::new(ctx, channel), mm)
    }

    fn off(byte_offset: usize) -> i32 {
        i32::try_from(byte_offset).expect("register offset fits i32")
    }

    #[test]
    fn plain_register_write_is_a_state_store() {
        let (mut engine, _mm) = make_engine();
        let offset = off(core::mem::offset_of!(ComputeClassState, send_pcas_a));
        assert_eq!(engine.write(offset, 0x1234), ComputeClassAction::None);
        assert_eq!(engine.read(offset), 0x1234);
    }

    #[test]
    fn send_signaling_pcas_b_returns_action() {
        let (mut engine, _mm) = make_engine();
        let offset = off(core::mem::offset_of!(
            ComputeClassState,
            send_signaling_pcas_b
        ));
        assert_eq!(
            engine.write(offset, 0),
            ComputeClassAction::SendSignalingPcasB
        );
    }

    /// The C# `LaunchDma` -> `LoadInlineData` inline-copy path through the
    /// compute register file: program a 8-byte linear transfer, push two data
    /// words, and observe the bytes in guest memory.
    #[test]
    fn launch_dma_then_inline_data_copies_to_guest_memory() {
        let (mut engine, mm) = make_engine();

        let dst_va = 0x2000_u64;
        engine.write(
            off(core::mem::offset_of!(ComputeClassState, offset_out_upper)),
            0,
        );
        engine.write(
            off(core::mem::offset_of!(ComputeClassState, offset_out)),
            dst_va as i32,
        );
        engine.write(
            off(core::mem::offset_of!(ComputeClassState, line_length_in)),
            8,
        );
        engine.write(off(core::mem::offset_of!(ComputeClassState, line_count)), 1);

        // LaunchDma with linear layout (bit 0).
        assert_eq!(
            engine.write(off(core::mem::offset_of!(ComputeClassState, launch_dma)), 1),
            ComputeClassAction::None
        );

        // Two words through the fast block path (the GPFIFO fast-i2m route).
        engine.load_inline_data(&[0x44332211, 0x08070605_i32]);

        assert_eq!(
            mm.get_span(dst_va, 8, false),
            vec![0x11, 0x22, 0x33, 0x44, 0x05, 0x06, 0x07, 0x08],
        );
    }

    /// The word-at-a-time inline-data register path
    /// (C# `LoadInlineData(int)`).
    #[test]
    fn load_inline_data_register_writes_single_words() {
        let (mut engine, mm) = make_engine();

        let dst_va = 0x3000_u64;
        engine.write(
            off(core::mem::offset_of!(ComputeClassState, offset_out)),
            dst_va as i32,
        );
        engine.write(
            off(core::mem::offset_of!(ComputeClassState, line_length_in)),
            4,
        );
        engine.write(off(core::mem::offset_of!(ComputeClassState, line_count)), 1);
        engine.write(off(core::mem::offset_of!(ComputeClassState, launch_dma)), 1);

        engine.write(
            off(core::mem::offset_of!(ComputeClassState, load_inline_data)),
            0x0D0C0B0A,
        );

        assert_eq!(mm.get_span(dst_va, 4, false), vec![0x0A, 0x0B, 0x0C, 0x0D]);
    }
}
