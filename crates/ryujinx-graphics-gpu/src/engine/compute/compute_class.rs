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
use crate::engine::inline_to_memory::inline_to_memory_class::InlineToMemoryClass;
use crate::engine::inline_to_memory::inline_to_memory_class_state::InlineToMemoryClassState;
use crate::engine::threed::state_updater::StateUpdaterDeps;
use crate::engine::types::SbDescriptor;
use crate::gpu_channel::GpuChannel;
use crate::gpu_context::GpuContext;
use crate::memory::memory_manager::PTE_UNMAPPED;
use crate::shader::{GpuChannelComputeState, GpuChannelPoolState, ShaderCodeAccessor};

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
}

impl<R: Renderer> ComputeClass<R> {
    /// Creates a new compute engine bound to `context` and `channel`.
    ///
    /// Mirrors C# `ComputeClass(GpuContext, GpuChannel, ThreedClass)` minus
    /// the 3D engine reference: the 3D interactions are routed through
    /// [`ComputeClassAction`] instead (see the type docs).
    pub fn new(context: Arc<GpuContext<R>>, channel: Arc<GpuChannel>) -> Self {
        Self {
            state: DeviceState::new(),
            i2m: InlineToMemoryClass::new(context, channel, false),
        }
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
        const LAUNCH_DMA: usize = offset_of!(ComputeClassState, launch_dma);
        const LOAD_INLINE_DATA: usize = offset_of!(ComputeClassState, load_inline_data);
        const SEND_SIGNALING_PCAS_B: usize = offset_of!(ComputeClassState, send_signaling_pcas_b);

        let Ok(offset) = usize::try_from(offset) else {
            return ComputeClassAction::None;
        };
        match offset {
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
            _ => ComputeClassAction::None,
        }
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
    /// calling this, and `force_shader_update()` on the 3D engine after.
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

    fn dispatch_single_qmd(&mut self, qmd: &ComputeQmd, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
        R::Program: 'static,
    {
        use core::mem::offset_of;
        let read_u32 = |off: usize| self.state.field::<u32>(off);

        let prog_hi =
            u64::from(read_u32(offset_of!(ComputeClassState, set_program_region_a)) & 0xFF);
        let prog_lo = u64::from(read_u32(offset_of!(
            ComputeClassState,
            set_program_region_b
        )));
        let program_region = (prog_hi << 32) | prog_lo;
        let shader_gpu_va = program_region.wrapping_add(u64::from(qmd.program_offset() as u32));

        let capabilities = deps.context.capabilities();
        let local_memory_size = qmd
            .shader_local_memory_low_size()
            .saturating_add(qmd.shader_local_memory_high_size());
        let shared_memory_size = qmd
            .shared_memory_size()
            .min(capabilities.maximum_compute_shared_memory_size);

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
            (u64::from(read_u32(offset_of!(ComputeClassState, set_tex_sampler_pool_a)) & 0xFF)
                << 32)
                | u64::from(read_u32(offset_of!(
                    ComputeClassState,
                    set_tex_sampler_pool_b
                )));
        let texture_pool_gpu_va =
            (u64::from(read_u32(offset_of!(ComputeClassState, set_tex_header_pool_a)) & 0xFF)
                << 32)
                | u64::from(read_u32(offset_of!(
                    ComputeClassState,
                    set_tex_header_pool_b
                )));
        let sampler_pool_maximum_id =
            (read_u32(offset_of!(ComputeClassState, set_tex_sampler_pool_c)) & 0xF_FFFF) as i32;
        let texture_pool_maximum_id =
            (read_u32(offset_of!(ComputeClassState, set_tex_header_pool_c)) & 0x3F_FFFF) as i32;
        let texture_buffer_index =
            (read_u32(offset_of!(ComputeClassState, set_bindless_texture)) & 0x7) as i32;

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
                &capabilities,
                bm,
                deps.memory_manager,
                &cb_use_mask,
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
                        deps.memory_manager
                            .get_mapped_size(sb_va, MAX_UNKNOWN_STORAGE_SIZE)
                    };
                    deps.buffer_manager.set_compute_storage_buffer(
                        deps.buffer_cache,
                        deps.memory_manager,
                        &capabilities,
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
                &capabilities,
                bm,
                deps.memory_manager,
                &cb_use_mask,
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
            let read_cbuf_word = |_stage_index: usize, cbuf_slot: i32, word_offset: i32| -> i32 {
                if !(0..32).contains(&cbuf_slot) {
                    return 0;
                }
                let bounds = bm.get_uniform_buffer_bounds(true, 0, cbuf_slot as usize);
                let byte_off = u64::from(word_offset as u32) * 4;
                let mut bytes = [0u8; 4];
                if read_bounds_bytes(mm, bounds, byte_off, &mut bytes) {
                    i32::from_le_bytes(bytes)
                } else {
                    0
                }
            };
            let _ = deps.texture_manager.commit_compute_bindings(
                deps.context.renderer(),
                read_cbuf_word,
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

        deps.buffer_manager.commit_compute_bindings(
            deps.context.renderer(),
            deps.buffer_cache,
            deps.support_buffer_updater,
        );

        pipeline.dispatch_compute(
            qmd.cta_raster_width(),
            qmd.cta_raster_height(),
            qmd.cta_raster_depth(),
        );

        // Emit QMD completion semaphores (Release0 / Release1) after compute dispatch.
        if qmd.semaphore_release_enable0() {
            let addr = u64::from(qmd.release0_address_lower() as u32)
                | (u64::from((qmd.release0_address_upper() as u32) & 0xFF) << 32);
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
                | (u64::from((qmd.release1_address_upper() as u32) & 0xFF) << 32);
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
    if address == 0 || !memory_manager.is_mapped(address) {
        return;
    }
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
        memory_manager.write(address, &buf);
    } else {
        memory_manager.write(address, &final_val.to_le_bytes());
    }
    context.advance_sequence();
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
