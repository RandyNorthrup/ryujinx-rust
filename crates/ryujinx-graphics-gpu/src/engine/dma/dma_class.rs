// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! DMA copy engine class.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.Dma.DmaClass`.
//!
//! Performs memory-to-memory copies on the GPU, supporting linear
//! and block-linear layouts, component remapping, and semaphore
//! release on completion.

use std::sync::Arc;

use ryujinx_common::utilities::bit_utils::align_up;
use ryujinx_graphics_device::DeviceState;
use ryujinx_graphics_gal::{Renderer, Texture as GalTexture};
use ryujinx_graphics_texture::layout_converter;
use ryujinx_graphics_texture::offset_calculator::OffsetCalculator;
use ryujinx_graphics_texture::size_info::SizeInfo;
use ryujinx_memory::range::AddressRange;

use super::DmaTexture;
use super::dma_class_state::DmaClassState;
use super::dma_class_state_enums::{
    SetRemapComponentsComponentSize, SetRemapComponentsDst, SetRemapComponentsNumComponents,
};
use crate::constants::{GOB_ALIGNMENT, STRIDE_ALIGNMENT};
use crate::engine::types::MemoryLayout;
use crate::gpu_channel::GpuChannel;
use crate::gpu_context::GpuContext;
use crate::image::texture_cache::TextureCache;
use crate::memory::{BufferCache, PTE_UNMAPPED};

/// Register byte offset of `launch_dma` in `DmaClassState`.
pub const LAUNCH_DMA_OFFSET: i32 = 0x300;

/// Smallest per-thread DMA scratch buffer (256 KiB).
const MIN_DMA_SCRATCH_BYTES: usize = 256 * 1024;
/// Maximum per-thread DMA scratch buffer size retained for reuse (16 MiB).
const MAX_DMA_SCRATCH_BYTES: usize = 16 * 1024 * 1024;

thread_local! {
    /// Reusable per-thread scratch buffer for 2D DMA source reads up to 16 MiB
    /// (avoids per-frame `VirtualAlloc` + page faults + `VirtualFree` TLB
    /// shootdowns on large streaming video/UI/asset textures).
    static DMA_SRC_SCRATCH: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Reusable per-thread scratch buffer for 2D DMA destination read-modify-write
    /// buffers up to 16 MiB.
    static DMA_DST_SCRATCH: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// RAII wrapper that borrows a reusable thread-local `Vec<u8>` scratch buffer
/// and returns it on drop, avoiding `RefCell` re-entrancy hazards.
struct DmaScratch {
    buf: Vec<u8>,
    slot: &'static std::thread::LocalKey<std::cell::RefCell<Vec<u8>>>,
}

impl DmaScratch {
    fn take(slot: &'static std::thread::LocalKey<std::cell::RefCell<Vec<u8>>>, len: usize) -> Self {
        let mut buf = if len <= MAX_DMA_SCRATCH_BYTES {
            slot.with(|cell| std::mem::take(&mut *cell.borrow_mut()))
        } else {
            Vec::new()
        };
        if buf.len() < len {
            // Power-of-two sizes settle after a few copies and never exceed what
            // is retained. Allocating anew spares moving the old contents over.
            let size = if len <= MAX_DMA_SCRATCH_BYTES {
                len.next_power_of_two().max(MIN_DMA_SCRATCH_BYTES)
            } else {
                len
            };
            buf = vec![0; size];
        }
        Self { buf, slot }
    }

    fn as_slice(&self, len: usize) -> &[u8] {
        &self.buf[..len]
    }

    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        &mut self.buf[..len]
    }
}

impl Drop for DmaScratch {
    fn drop(&mut self) {
        if self.buf.capacity() <= MAX_DMA_SCRATCH_BYTES && !self.buf.is_empty() {
            let buf = std::mem::take(&mut self.buf);
            let _ = self.slot.try_with(|cell| {
                let mut guard = cell.borrow_mut();
                if buf.capacity() > guard.capacity() {
                    *guard = buf;
                }
            });
        }
    }
}

bitflags::bitflags! {
    /// Copy flags passed on DMA launch.
    #[derive(Debug, Clone, Copy)]
    struct CopyFlags: u32 {
        /// Source is linear.
        const SRC_LINEAR = 1 << 7;
        /// Destination is linear.
        const DST_LINEAR = 1 << 8;
        /// Multi-line (2D) enable.
        const MULTI_LINE_ENABLE = 1 << 9;
        /// Component remap enable.
        const REMAP_ENABLE = 1 << 10;
    }
}

/// A 12-byte pixel type for DMA copies of 12-bpp formats.
#[derive(Clone, Copy)]
#[repr(C, packed)]
struct Bpp12Pixel {
    bytes: [u8; 12],
}

/// A 3-byte pixel type for DMA copies of 3-byte component remapping.
#[derive(Clone, Copy)]
#[repr(C, packed)]
struct UInt24 {
    byte0: u8,
    byte1: u8,
    byte2: u8,
}

/// Texture parameters for copy.
struct TextureParams {
    /// Copy region X coordinate.
    region_x: i32,
    /// Copy region Y coordinate.
    region_y: i32,
    /// Offset from the base pointer of the data in memory.
    base_offset: i32,
    /// Bytes per pixel.
    bpp: i32,
    /// Whether the texture is linear.
    linear: bool,
    /// Pixel offset calculator.
    calculator: OffsetCalculator,
}

/// DMA copy engine class.
///
/// Handles DMA copy operations between GPU memory regions, supporting
/// linear and block-linear layouts, optional component remapping, and
/// semaphore release on completion.
pub struct DmaClass<R: Renderer> {
    /// Shared GPU context.
    context: Arc<GpuContext<R>>,
    /// GPU channel.
    channel: Arc<GpuChannel>,
    /// Backing register state.
    state: DeviceState<DmaClassState>,
}

impl<R: Renderer + 'static> DmaClass<R> {
    /// Creates a new DMA engine class instance.
    pub fn new(context: Arc<GpuContext<R>>, channel: Arc<GpuChannel>) -> Self {
        Self {
            context,
            channel,
            state: DeviceState::new(),
        }
    }

    /// Reads a register value at the given byte offset.
    #[must_use]
    pub fn read(&self, offset: i32) -> i32 {
        self.state.read(offset)
    }

    /// Writes a register value at the given byte offset (standalone without
    /// GPU buffer/texture caches; used by unit tests).
    pub fn write(&mut self, offset: i32, data: i32) {
        self.state.write(offset, data);

        if offset == LAUNCH_DMA_OFFSET {
            self.launch_dma_inner(data, None);
        }
    }

    /// Writes a register value at the given byte offset, keeping the GPU
    /// buffer and texture caches coherent on `LaunchDma`.
    pub fn write_with_caches(
        &mut self,
        offset: i32,
        data: i32,
        buffer_cache: &mut BufferCache,
        texture_cache: &mut TextureCache<R>,
    ) {
        self.state.write(offset, data);

        if offset == LAUNCH_DMA_OFFSET {
            self.launch_dma_inner(data, Some((buffer_cache, texture_cache)));
        }
    }

    /// Performs a buffer-to-buffer or buffer-to-texture copy, then releases semaphore.
    fn launch_dma_inner(
        &mut self,
        argument: i32,
        caches: Option<(&mut BufferCache, &mut TextureCache<R>)>,
    ) {
        self.dma_copy(argument, caches);
        self.release_semaphore(argument);
    }

    /// Releases a semaphore for a given `LaunchDma` method call.
    fn release_semaphore(&self, argument: i32) {
        let sem_type = (argument >> 3) & 0x3;
        if sem_type == 0 {
            // LaunchDmaSemaphoreType::None
            return;
        }

        let mm = match self.channel.memory_manager() {
            Some(mm) => mm,
            None => return,
        };

        let address = (u64::from(self.state.state().set_semaphore_a & 0x1_FFFF) << 32)
            | u64::from(self.state.state().set_semaphore_b);

        if let Some(syncpt_id) = crate::synchronization::try_decode_syncpt_shim(address) {
            self.context.advance_sequence();
            self.context.create_host_sync_if_needed(
                crate::synchronization::HostSyncFlags::STRICT_SYNCPOINT,
            );
            self.context.renderer().update_counters();
            mm.flush_counter_writebacks();
            self.context
                .synchronization()
                .increment_syncpoint(syncpt_id);
            return;
        }

        self.context
            .create_host_sync_if_needed(crate::synchronization::HostSyncFlags::NONE);

        let arg = argument as u32;
        let payload_is_64 = ((arg >> 27) & 1) != 0;
        let reduction_enable = ((arg >> 19) & 1) != 0;
        let red_op = (arg >> 14) & 0xF;
        let red_unsigned = ((arg >> 18) & 1) != 0;
        let payload_lo = self.state.state().set_semaphore_payload;
        let payload_hi = self.state.state().reserved_24c[0];

        if payload_is_64 {
            let mut payload64 = (u64::from(payload_hi) << 32) | u64::from(payload_lo);
            if reduction_enable && mm.is_mapped(address) {
                // SAFETY: Verified mapped 64-bit semaphore address.
                let mem: u64 = unsafe { mm.read_val(address, false) };
                payload64 = match red_op {
                    0 => {
                        if red_unsigned {
                            mem.min(payload64)
                        } else {
                            (mem as i64).min(payload64 as i64) as u64
                        }
                    }
                    1 => {
                        if red_unsigned {
                            mem.max(payload64)
                        } else {
                            (mem as i64).max(payload64 as i64) as u64
                        }
                    }
                    2 => mem ^ payload64,
                    3 => mem & payload64,
                    4 => mem | payload64,
                    5 => mem.wrapping_add(payload64),
                    6 => {
                        if mem < payload64 {
                            mem.wrapping_add(1)
                        } else {
                            0
                        }
                    }
                    7 => {
                        if mem > 0 && mem <= payload64 {
                            mem.wrapping_sub(1)
                        } else {
                            payload64
                        }
                    }
                    _ => payload64,
                };
            }
            if sem_type == 1 {
                mm.mark_report_page(address);
                mm.write_tracked_resource(address, &payload64.to_le_bytes());
            } else {
                mm.mark_report_page(address);
                let timestamp = self.context.get_timestamp();
                mm.write_tracked_resource(address + 8, &timestamp.to_le_bytes());
                mm.write_tracked_resource(address, &payload64.to_le_bytes());
            }
        } else {
            let mut payload32 = payload_lo;
            if reduction_enable && mm.is_mapped(address) {
                // SAFETY: Verified mapped 32-bit semaphore address.
                let mem: u32 = unsafe { mm.read_val(address, false) };
                payload32 = match red_op {
                    0 => {
                        if red_unsigned {
                            mem.min(payload32)
                        } else {
                            (mem as i32).min(payload32 as i32) as u32
                        }
                    }
                    1 => {
                        if red_unsigned {
                            mem.max(payload32)
                        } else {
                            (mem as i32).max(payload32 as i32) as u32
                        }
                    }
                    2 => mem ^ payload32,
                    3 => mem & payload32,
                    4 => mem | payload32,
                    5 => mem.wrapping_add(payload32),
                    6 => {
                        if mem < payload32 {
                            mem.wrapping_add(1)
                        } else {
                            0
                        }
                    }
                    7 => {
                        if mem > 0 && mem <= payload32 {
                            mem.wrapping_sub(1)
                        } else {
                            payload32
                        }
                    }
                    _ => payload32,
                };
            }
            mm.mark_report_page(address);
            if sem_type == 1 {
                // ReleaseOneWordSemaphore
                mm.write_tracked_resource(address, &payload32.to_le_bytes());
            } else {
                // ReleaseFourWordSemaphore
                let timestamp = self.context.get_timestamp();
                mm.write_tracked_resource(address + 8, &timestamp.to_le_bytes());
                mm.write_tracked_resource(address, &u64::from(payload32).to_le_bytes());
            }
        }
        self.context.advance_sequence();
    }

    /// Performs the main DMA copy operation.
    fn dma_copy(&self, argument: i32, caches: Option<(&mut BufferCache, &mut TextureCache<R>)>) {
        // `LAUNCH_DMA_DATA_TRANSFER_TYPE` (bits 1:0): `0 = NONE` performs only
        // flush / semaphore release without re-executing a stale copy.
        if (argument & 0x3) == 0 {
            return;
        }

        let mm = match self.channel.memory_manager() {
            Some(mm) => mm,
            None => return,
        };

        let copy_flags = CopyFlags::from_bits_truncate(argument as u32);
        let src_linear = copy_flags.contains(CopyFlags::SRC_LINEAR);
        let dst_linear = copy_flags.contains(CopyFlags::DST_LINEAR);
        let copy_2d = copy_flags.contains(CopyFlags::MULTI_LINE_ENABLE);
        let remap = copy_flags.contains(CopyFlags::REMAP_ENABLE);

        let size = self.state.state().line_length_in;
        if size == 0 {
            return;
        }

        // GPU VAs are 40-bit on Maxwell (`& 0xFF`) and 49-bit on Ampere (`& 0x1_FFFF`):
        // mask off reserved upper register bits according to the active GPU generation.
        let upper_mask = if self.context.is_ampere() {
            0x1_FFFFu64
        } else {
            0xFFu64
        };
        let src_gpu_va = ((u64::from(self.state.state().offset_in_upper) & upper_mask) << 32)
            | u64::from(self.state.state().offset_in_lower);
        let dst_gpu_va = ((u64::from(self.state.state().offset_out_upper) & upper_mask) << 32)
            | u64::from(self.state.state().offset_out_lower);

        let x_count = self.state.state().line_length_in as i32;
        let y_count = self.state.state().line_count as i32;

        static DMA_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static DMA_CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if *DMA_TRACE.get_or_init(|| std::env::var_os("RYUJINX_DRAW_TRACE").is_some()) {
            let n = DMA_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let is_vid = (0x31_0000_0000..0x31_0200_0000).contains(&src_gpu_va)
                || (0x31_0000_0000..0x31_0200_0000).contains(&dst_gpu_va);
            if n < 10
                || (is_vid && n < 1000)
                || (copy_2d && x_count >= 1024 && y_count >= 512 && n < 200)
            {
                let src_cpu = mm.translate(src_gpu_va);
                let dst_cpu = mm.translate(dst_gpu_va);
                eprintln!(
                    "[dma-trace] #{n} 2d={copy_2d} src=({src_gpu_va:#x}->cpu={src_cpu:#x},lin={src_linear}) dst=({dst_gpu_va:#x}->cpu={dst_cpu:#x},lin={dst_linear}) {x_count}x{y_count} remap={remap} arg={argument:#x}"
                );
            }
        }

        static SPARSE_DMA_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static SPARSE_DMA_CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if *SPARSE_DMA_DIAG.get_or_init(|| std::env::var_os("RYUJINX_SPARSE_DIAG").is_some())
            && (0x81_b4c3_0000..0x86_b000_0000).contains(&dst_gpu_va)
        {
            let n = SPARSE_DMA_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 50 || (dst_gpu_va < 0x84_0000_0000 && n < 200) {
                let src_mod = caches.as_ref().is_some_and(|(bc, _)| {
                    let pa = mm.translate(src_gpu_va);
                    pa != PTE_UNMAPPED && bc.is_range_modified(pa, u64::from(size))
                });
                let src_nz = {
                    let mut b = [0u8; 32];
                    mm.read_bytes_into(src_gpu_va, &mut b, false);
                    b.iter().any(|&v| v != 0)
                };
                eprintln!(
                    "[sparse-dma] #{n} 2d={copy_2d} src={src_gpu_va:#x}(lin={src_linear},pitch={},mod={src_mod},nz={src_nz}) dst={dst_gpu_va:#x}(lin={dst_linear},pitch={}) {x_count}x{y_count} remap={remap} arg={argument:#x}",
                    mm.get_kind(src_gpu_va).is_pitch(),
                    mm.get_kind(dst_gpu_va).is_pitch(),
                );
            }
        }

        if crate::engine::vdec_trace_enabled()
            && (src_gpu_va >= 0xc0_0000_0000 || dst_gpu_va >= 0xc0_0000_0000)
        {
            static GSV_DMA_CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = GSV_DMA_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 24 || n % 60 == 0 {
                let s = self.read_src_texture();
                let d = self.read_dst_texture();
                eprintln!(
                    "[gsv-dma] #{n} 2d={copy_2d} src={src_gpu_va:#x}(cpu={:#x},lin={src_linear},gob_y={}) dst={dst_gpu_va:#x}(cpu={:#x},lin={dst_linear},gob_y={}) {x_count}x{y_count} remap={remap}",
                    mm.translate(src_gpu_va),
                    s.memory_layout.unpack_gob_blocks_in_y(),
                    mm.translate(dst_gpu_va),
                    d.memory_layout.unpack_gob_blocks_in_y(),
                );
            }
        }

        if copy_2d {
            let t0 = ryujinx_common::performance_counter::perf_prof::enabled()
                .then(std::time::Instant::now);
            self.dma_copy_2d(
                &mm, src_gpu_va, dst_gpu_va, x_count, y_count, src_linear, dst_linear, remap,
                caches,
            );
            if let Some(t) = t0 {
                ryujinx_common::performance_counter::perf_prof::record_dma_2d(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
        } else {
            self.dma_copy_1d(&mm, src_gpu_va, dst_gpu_va, u64::from(size), remap, caches);
        }
    }

    /// Performs a 2D (multi-line) DMA copy with optional layout conversion.
    #[allow(clippy::too_many_arguments)]
    fn dma_copy_2d(
        &self,
        mm: &crate::memory::MemoryManager,
        src_gpu_va: u64,
        dst_gpu_va: u64,
        x_count: i32,
        y_count: i32,
        src_linear: bool,
        dst_linear: bool,
        remap: bool,
        mut caches: Option<(&mut BufferCache, &mut TextureCache<R>)>,
    ) {
        let state = self.state.state();

        let component_size = state.set_remap_components_component_size() as i32 + 1;
        let src_components = state.set_remap_components_num_src_components() as i32 + 1;
        let dst_components = state.set_remap_components_num_dst_components() as i32 + 1;
        let src_bpp = if remap {
            src_components * component_size
        } else {
            1
        };
        let dst_bpp = if remap {
            dst_components * component_size
        } else {
            1
        };

        let dst = self.read_dst_texture();
        let src = self.read_src_texture();

        let (src_region_x, src_region_y, src_region_z) = if src_linear {
            (0, 0, 0)
        } else {
            (
                i32::from(src.region_x),
                i32::from(src.region_y),
                src.region_z,
            )
        };

        let (dst_region_x, dst_region_y, dst_region_z) = if dst_linear {
            (0, 0, 0)
        } else {
            (
                i32::from(dst.region_x),
                i32::from(dst.region_y),
                dst.region_z,
            )
        };

        let src_stride = state.pitch_in as i32;
        let dst_stride = state.pitch_out as i32;

        let src_gob_y = src.memory_layout.unpack_gob_blocks_in_y() as i32;
        let src_gob_z = src.memory_layout.unpack_gob_blocks_in_z() as i32;
        let dst_gob_y = dst.memory_layout.unpack_gob_blocks_in_y() as i32;
        let dst_gob_z = dst.memory_layout.unpack_gob_blocks_in_z() as i32;

        let ampere_gob = self.context.is_ampere();
        let mut src_calculator = OffsetCalculator::new_with_order(
            src.width, src.height, src_stride, src_linear, src_gob_y, src_gob_z, src_bpp,
            ampere_gob,
        );
        src_calculator.set_z(src_region_z);

        let mut dst_calculator = OffsetCalculator::new_with_order(
            dst.width, dst.height, dst_stride, dst_linear, dst_gob_y, dst_gob_z, dst_bpp,
            ampere_gob,
        );
        dst_calculator.set_z(dst_region_z);

        let (mut src_base_offset, src_size) = src_calculator.get_rectangle_range_z(
            src_region_x,
            src_region_y,
            src_region_z,
            x_count,
            y_count,
        );
        let (mut dst_base_offset, dst_size) = dst_calculator.get_rectangle_range_z(
            dst_region_x,
            dst_region_y,
            dst_region_z,
            x_count,
            y_count,
        );

        if src_linear && src_stride < 0 {
            src_base_offset += src_stride * (y_count - 1);
        }

        if dst_linear && dst_stride < 0 {
            dst_base_offset += dst_stride * (y_count - 1);
        }

        // Check if remapping is identity (direct component copy with matching component count).
        let is_identity_remap = !remap
            || (src_components == dst_components
                && state.set_remap_components_dst_x() == SetRemapComponentsDst::SrcX
                && (dst_components < 2
                    || state.set_remap_components_dst_y() == SetRemapComponentsDst::SrcY)
                && (dst_components < 3
                    || state.set_remap_components_dst_z() == SetRemapComponentsDst::SrcZ)
                && (dst_components < 4
                    || state.set_remap_components_dst_w() == SetRemapComponentsDst::SrcW));

        let complete_source =
            is_texture_copy_complete(&src, src_linear, src_bpp, src_stride, x_count, y_count);
        let complete_dest =
            is_texture_copy_complete(&dst, dst_linear, dst_bpp, dst_stride, x_count, y_count);

        // GPU-side texture-to-texture copy fast path (C# DmaClass.cs:294-332).
        if complete_source && complete_dest && !src_linear && is_identity_remap {
            if let Some((_, ref mut texture_cache)) = caches {
                if let Some(source) = texture_cache.find_texture_for_dma(
                    mm, src_gpu_va, src_bpp, src_stride, src.height, x_count, y_count, src_linear,
                    src_gob_y, src_gob_z,
                ) {
                    if source.height() == y_count {
                        source.synchronize_memory();
                        let format_info = source.info().format_info;
                        let dst_width =
                            (x_count * src_bpp) / i32::from(format_info.bytes_per_pixel).max(1);
                        if let Some(target) = texture_cache.find_or_create_texture_for_dma(
                            mm,
                            format_info,
                            dst_gpu_va,
                            dst_width.max(1),
                            y_count,
                            dst_stride,
                            dst_linear,
                            dst_gob_y,
                            dst_gob_z,
                        ) {
                            source.propagate_scale(&target);
                            let copied = if (source.scale_factor() - target.scale_factor()).abs()
                                <= f32::EPSILON
                            {
                                source.with_host_texture(|src_host| {
                                    target.with_host_texture(|dst_host| {
                                        if let (Some(s), Some(d)) = (src_host, dst_host) {
                                            s.copy_to(d, 0, 0);
                                            true
                                        } else {
                                            false
                                        }
                                    })
                                })
                            } else {
                                source.copy_slice_to(&target, 0, 0, 0, 0)
                            };
                            if copied {
                                target.signal_modified();
                                return;
                            }
                        }
                    }
                }
            }
        }

        let src_start_va = src_gpu_va.wrapping_add(src_base_offset as u64);
        let dst_start_va = dst_gpu_va.wrapping_add(dst_base_offset as u64);

        // Async GPU-side block-linear texture -> linear buffer readback fast
        // path (e.g. 1x1 auto-exposure / luminance readbacks to a CPU-readable
        // staging ring buffer): records a batched `vkCmdCopyImageToBuffer` into
        // `BufferCache` and marks the destination range GPU-modified so guest
        // CPU reads resolve lazily via `BufferSyncAction` / `external_flush`
        // without stalling the GPU pipeline with `one_time_submit` +
        // `vkWaitForFences`.
        if complete_source
            && !src_linear
            && dst_linear
            && is_identity_remap
            && x_count > 0
            && y_count > 0
            && dst_stride >= 0
        {
            if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                if let Some(source) = texture_cache.find_texture_for_dma(
                    mm, src_gpu_va, src_bpp, src_stride, src.height, x_count, y_count, false,
                    src_gob_y, src_gob_z,
                ) {
                    if source.height() == y_count
                        && source.is_gpu_modified()
                        && source.supports_direct_buffer_copy()
                    {
                        let s_info = source.info();
                        let tex_bpp = i32::from(s_info.format_info.bytes_per_pixel).max(1);
                        let row_bytes = x_count.saturating_mul(src_bpp);
                        let eff_stride = if y_count == 1 { row_bytes } else { dst_stride };
                        let copy_bytes = if y_count == 1 {
                            row_bytes as u64
                        } else {
                            (eff_stride as u64).saturating_mul(y_count as u64)
                        };
                        if eff_stride >= row_bytes
                            && eff_stride % tex_bpp == 0
                            && copy_bytes > 0
                            && i32::try_from(copy_bytes).is_ok()
                        {
                            let dst_pa = mm.translate(dst_start_va);
                            if dst_pa != PTE_UNMAPPED
                                && !texture_cache.has_overlap_range(dst_pa, copy_bytes)
                            {
                                if let Some((dst_addr, dst_buf, dst_range)) = buffer_cache
                                    .prepare_copy_dst_buffer_gpu_va(mm, dst_start_va, copy_bytes)
                                {
                                    if (dst_range.offset as u32) % (tex_bpp as u32) == 0 {
                                        source.synchronize_memory();
                                        let copied = source.with_host_texture(|src_host| {
                                            if let Some(s) = src_host {
                                                s.copy_to_buffer(dst_range, 0, 0, eff_stride);
                                                true
                                            } else {
                                                false
                                            }
                                        });
                                        if copied {
                                            dst_buf.signal_modified(
                                                dst_addr,
                                                copy_bytes,
                                                crate::memory::BufferStage::Copy,
                                            );
                                            dst_buf.copy_to_dependant_virtual_buffers(
                                                dst_addr, copy_bytes,
                                            );
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let dma_diag_t0 =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);

        // Flush GPU-modified source buffers & textures before CPU read.
        let mut fl_src_buf_ms = 0.0f64;
        let mut fl_src_tex_ms = 0.0f64;
        if let Some((ref buffer_cache, ref texture_cache)) = caches {
            let (b_ms, t_ms) = flush_gpu_va_caches_timed(
                mm,
                src_start_va,
                src_size as u64,
                buffer_cache,
                texture_cache,
                dma_diag_t0.is_some(),
            );
            fl_src_buf_ms = b_ms;
            fl_src_tex_ms = t_ms;
            if b_ms + t_ms > 2.0 {
                static DMA_SRC_FL_CNT: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                if DMA_SRC_FL_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    eprintln!(
                        "[diag-dma2d-srcfl] fl_src=({b_ms:.1}b,{t_ms:.1}t) src={src_gpu_va:#x}(lin={src_linear},{}x{}x{},r={src_region_x},{src_region_y},{src_region_z},gy={src_gob_y},gz={src_gob_z}) dst={dst_gpu_va:#x}(lin={dst_linear},{}x{}x{},r={dst_region_x},{dst_region_y},{dst_region_z},gy={dst_gob_y},gz={dst_gob_z}) cnt=({x_count}x{y_count}) bpp=({src_bpp},{dst_bpp}) stride=({src_stride},{dst_stride}) comp=({complete_source},{complete_dest}) src_sz={src_size} dst_sz={dst_size}",
                        src.width, src.height, src.depth, dst.width, dst.height, dst.depth,
                    );
                }
            }
        }

        // Read guest source bytes into a reusable pre-faulted thread-local
        // scratch buffer (up to 16 MiB) to avoid per-copy multi-MB heap
        // alloc/free + OS page-fault overhead on streaming textures & assets.
        // When `caches` is present, `flush_gpu_va_caches_timed` above already
        // flushed all overlapping GPU buffers and textures (the only read-action
        // owners in the emulator), so passing `tracked = caches.is_none()` avoids
        // a redundant multi-MiB `MemoryTracking::signal_memory_tracking` walk.
        let src_len = src_size as usize;
        let mut src_scratch = DmaScratch::take(&DMA_SRC_SCRATCH, src_len);
        mm.read_bytes_into(
            src_start_va,
            src_scratch.as_mut_slice(src_len),
            caches.is_none(),
        );
        let src_span = src_scratch.as_slice(src_len);

        // Direct texture SetData fast path (C# DmaClass.cs:340-399).
        if complete_source && complete_dest && (!dst_linear || src_linear) && is_identity_remap {
            if let Some((_, ref texture_cache)) = caches {
                if let Some(target) = texture_cache.find_texture_for_dma(
                    mm, dst_gpu_va, dst_bpp, dst_stride, dst.height, x_count, y_count, dst_linear,
                    dst_gob_y, dst_gob_z,
                ) {
                    let t_info = target.info();
                    let target_row_bytes =
                        t_info.width * i32::from(t_info.format_info.bytes_per_pixel);
                    let tightly_packed_linear = src_linear
                        && src_stride == target_row_bytes
                        && x_count * src_bpp == target_row_bytes
                        && y_count == t_info.height
                        && src_span.len() == (target_row_bytes * t_info.height) as usize;
                    if t_info.levels == 1 && t_info.get_layers() == 1 {
                        target.reprotect_without_upload();
                    } else {
                        target.synchronize_memory();
                    }
                    let uploaded = if tightly_packed_linear {
                        target.set_data_linear_slice(src_span)
                    } else if src_linear {
                        let data = layout_converter::convert_linear_strided_to_linear(
                            t_info.width,
                            t_info.height,
                            1,
                            1,
                            x_count * src_bpp,
                            src_stride,
                            i32::from(t_info.format_info.bytes_per_pixel),
                            src_span,
                        );
                        target.set_data_linear(data)
                    } else {
                        let size_info = SizeInfo::new_linear(target.size() as i32);
                        let data =
                            layout_converter::convert_block_linear_to_linear_multilevel_with_order(
                                src.width,
                                src.height,
                                src.depth.max(1),
                                1,
                                1,
                                1,
                                1,
                                1,
                                src_bpp,
                                src_gob_y,
                                src_gob_z,
                                1,
                                &size_info,
                                src_span,
                                ampere_gob,
                            );
                        target.set_data_linear(data)
                    };
                    if uploaded {
                        target.signal_modified();
                    }
                    if let Some(t0) = dma_diag_t0 {
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        if ms > 2.0 {
                            static DMA_SD_CNT: std::sync::atomic::AtomicU32 =
                                std::sync::atomic::AtomicU32::new(0);
                            if DMA_SD_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                                eprintln!(
                                    "[diag-dma2d] path=set_data slow={ms:.1}ms fl_src=({fl_src_buf_ms:.1}b,{fl_src_tex_ms:.1}t) src={src_gpu_va:#x}(lin={src_linear},{}x{},r={src_region_x},{src_region_y},{src_region_z},gy={src_gob_y},gz={src_gob_z}) dst={dst_gpu_va:#x}(lin={dst_linear},{}x{},r={dst_region_x},{dst_region_y},{dst_region_z},gy={dst_gob_y},gz={dst_gob_z}) cnt=({x_count}x{y_count}) bpp=({src_bpp},{dst_bpp}) src_sz={src_size} dst_sz={dst_size}",
                                    src.width, src.height, dst.width, dst.height,
                                );
                            }
                        }
                    }
                    return;
                }
            }

            // Check if layouts match for direct copy.
            if src_calculator.layout_matches(&dst_calculator) {
                mm.write(dst_start_va, src_span);
                drop(src_scratch);
                if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                    invalidate_gpu_va_caches(
                        mm,
                        dst_start_va,
                        src_size as u64,
                        buffer_cache,
                        texture_cache,
                    );
                }
                return;
            }
        }

        // Fast linear-to-linear full-row overwrite path (even when `complete_source` or
        // `complete_dest` is false due to stride alignment): avoids redundant destination
        // GPU cache flushes and avoids reading `dst_size` bytes that are 100% overwritten.
        if src_linear
            && dst_linear
            && is_identity_remap
            && src_bpp == dst_bpp
            && x_count > 0
            && y_count > 0
            && src_stride > 0
            && dst_stride > 0
        {
            let row_bytes = (x_count as usize).saturating_mul(src_bpp as usize);
            let dst_stride_u = dst_stride as usize;
            let src_stride_u = src_stride as usize;
            if dst_stride_u == row_bytes {
                let dst_len = dst_size as usize;
                if src_stride_u == row_bytes && src_span.len() >= dst_len {
                    mm.write(dst_start_va, &src_span[..dst_len]);
                    drop(src_scratch);
                } else {
                    let mut dst_scratch = DmaScratch::take(&DMA_DST_SCRATCH, dst_len);
                    let dst_span = dst_scratch.as_mut_slice(dst_len);
                    for y in 0..y_count as usize {
                        let s_off = y.saturating_mul(src_stride_u);
                        let d_off = y.saturating_mul(row_bytes);
                        if s_off + row_bytes <= src_span.len()
                            && d_off + row_bytes <= dst_span.len()
                        {
                            dst_span[d_off..d_off + row_bytes]
                                .copy_from_slice(&src_span[s_off..s_off + row_bytes]);
                        }
                    }
                    drop(src_scratch);
                    mm.write(dst_start_va, dst_span);
                }
                if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                    invalidate_gpu_va_caches(
                        mm,
                        dst_start_va,
                        dst_size as u64,
                        buffer_cache,
                        texture_cache,
                    );
                }
                return;
            }
        }

        // Narrow destination byte range for partial block-linear subrect writes:
        // within any fixed `y`, Tegra block-linear GOB base offset is monotonically
        // non-decreasing in `x_block` and every intra-GOB byte lies in `[gob, gob+512)`.
        // Computing the exact touched `[sub_min, sub_max)` avoids reading, writing, and
        // invalidating megabytes of untouched GOB rows (e.g. a 256 KiB band inside a
        // 4 MiB texture) and skips guest readback altogether when the slice is 100%
        // overwritten.
        let mut sub_dst_start_va = dst_start_va;
        let mut sub_dst_base_offset = dst_base_offset;
        let mut sub_dst_len = dst_size as usize;
        let mut skip_dst_readback = false;
        if !dst_linear && x_count > 0 && y_count > 0 && dst_size > 65_536 {
            let mut probe = dst_calculator.clone();
            let mut min_rel = usize::MAX;
            let mut max_rel = 0usize;
            let x_end = dst_region_x + x_count - 1;
            let full_len = dst_size as usize;
            for y in 0..y_count {
                probe.set_y(dst_region_y + y);
                let lo = probe.get_offset(dst_region_x) - dst_base_offset;
                let hi = probe.get_offset(x_end) - dst_base_offset;
                if lo >= 0 && hi >= 0 {
                    let lo_gob = (lo as usize) & !511;
                    let hi_gob = (((hi as usize) & !511) + 512).min(full_len);
                    if lo_gob < min_rel {
                        min_rel = lo_gob;
                    }
                    if hi_gob > max_rel {
                        max_rel = hi_gob;
                    }
                } else {
                    min_rel = 0;
                    max_rel = full_len;
                    break;
                }
            }
            if min_rel < max_rel && max_rel <= full_len {
                sub_dst_start_va = dst_start_va.wrapping_add(min_rel as u64);
                sub_dst_base_offset = dst_base_offset + (min_rel as i32);
                sub_dst_len = max_rel - min_rel;
                let written_bytes = (x_count as usize)
                    .saturating_mul(dst_bpp as usize)
                    .saturating_mul(y_count as usize);
                if written_bytes == sub_dst_len {
                    skip_dst_readback = true;
                }
            }
        }

        // Flush GPU-modified destination before partial read-modify-write.
        // When `complete_dest` overwrites the entire logical `[0..dst.width,
        // 0..dst.height]` 2D surface (with `skip_dst_readback == false` solely
        // due to dead GOB padding rows past `dst.height`), skip flushing
        // GPU-modified textures completely enclosed inside `[sub_dst_start_va,
        // sub_dst_start_va + sub_dst_len)` — e.g. transient depth/render
        // targets being recycled by a new full-surface DMA upload — while
        // still flushing any larger texture that partially overlaps.
        let full_surface_overwrite = complete_dest
            && is_identity_remap
            && !dst_linear
            && dst.depth <= 1
            && dst_region_x == 0
            && dst_region_y == 0
            && dst_region_z == 0
            && x_count == dst.width
            && y_count == dst.height;
        let mut fl_dst_buf_ms = 0.0f64;
        let mut fl_dst_tex_ms = 0.0f64;
        if !skip_dst_readback {
            if let Some((ref buffer_cache, ref texture_cache)) = caches {
                let (b_ms, t_ms) = if full_surface_overwrite {
                    flush_gpu_va_caches_partial_tex_timed(
                        mm,
                        sub_dst_start_va,
                        sub_dst_len as u64,
                        buffer_cache,
                        texture_cache,
                        dma_diag_t0.is_some(),
                    )
                } else {
                    flush_gpu_va_caches_timed(
                        mm,
                        sub_dst_start_va,
                        sub_dst_len as u64,
                        buffer_cache,
                        texture_cache,
                        dma_diag_t0.is_some(),
                    )
                };
                fl_dst_buf_ms = b_ms;
                fl_dst_tex_ms = t_ms;
            }
        }

        let mut dst_scratch = DmaScratch::take(&DMA_DST_SCRATCH, sub_dst_len);
        if !skip_dst_readback && !full_surface_overwrite {
            mm.read_bytes_into(
                sub_dst_start_va,
                dst_scratch.as_mut_slice(sub_dst_len),
                false,
            );
        } else if full_surface_overwrite && !skip_dst_readback {
            // Clear dead GOB tail padding bytes past `dst.height` without
            // reading back from guest RAM or stalling on recycled RTs.
            dst_scratch.as_mut_slice(sub_dst_len).fill(0);
        }
        let dst_span = dst_scratch.as_mut_slice(sub_dst_len);
        if let Some(t0) = dma_diag_t0 {
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ms > 2.0 {
                static DMA_SLOW_CNT: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                if DMA_SLOW_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
                    eprintln!(
                        "[diag-dma2d] path=slow slow={ms:.1}ms fl_src=({fl_src_buf_ms:.1}b,{fl_src_tex_ms:.1}t) fl_dst=({fl_dst_buf_ms:.1}b,{fl_dst_tex_ms:.1}t) src={src_gpu_va:#x}(lin={src_linear},{}x{}x{},r={src_region_x},{src_region_y},{src_region_z},gy={src_gob_y},gz={src_gob_z}) dst={dst_gpu_va:#x}(lin={dst_linear},{}x{}x{},r={dst_region_x},{dst_region_y},{dst_region_z},gy={dst_gob_y},gz={dst_gob_z}) remap={remap} id={is_identity_remap} bpp=({src_bpp},{dst_bpp}) cnt=({x_count}x{y_count}) stride=({src_stride},{dst_stride}) comp=({complete_source},{complete_dest}) src_sz={src_size} dst_sz={dst_size} sub={sub_dst_len} skip_rd={skip_dst_readback}",
                        src.width, src.height, src.depth, dst.width, dst.height, dst.depth,
                    );
                }
            }
        }

        let src_params = TextureParams {
            region_x: src_region_x,
            region_y: src_region_y,
            base_offset: src_base_offset,
            bpp: src_bpp,
            linear: src_linear,
            calculator: src_calculator,
        };
        let dst_params = TextureParams {
            region_x: dst_region_x,
            region_y: dst_region_y,
            base_offset: sub_dst_base_offset,
            bpp: dst_bpp,
            linear: dst_linear,
            calculator: dst_calculator,
        };

        if is_identity_remap {
            match src_bpp {
                1 => copy_typed::<u8>(
                    dst_span,
                    src_span,
                    &dst_params,
                    &src_params,
                    x_count,
                    y_count,
                ),
                2 => copy_typed::<u16>(
                    dst_span,
                    src_span,
                    &dst_params,
                    &src_params,
                    x_count,
                    y_count,
                ),
                3 => copy_typed::<UInt24>(
                    dst_span,
                    src_span,
                    &dst_params,
                    &src_params,
                    x_count,
                    y_count,
                ),
                4 => copy_typed::<u32>(
                    dst_span,
                    src_span,
                    &dst_params,
                    &src_params,
                    x_count,
                    y_count,
                ),
                8 => copy_typed::<u64>(
                    dst_span,
                    src_span,
                    &dst_params,
                    &src_params,
                    x_count,
                    y_count,
                ),
                12 => copy_typed::<Bpp12Pixel>(
                    dst_span,
                    src_span,
                    &dst_params,
                    &src_params,
                    x_count,
                    y_count,
                ),
                16 => copy_typed::<u128>(
                    dst_span,
                    src_span,
                    &dst_params,
                    &src_params,
                    x_count,
                    y_count,
                ),
                _ => {} // Unsupported bpp
            }
        } else {
            match component_size {
                1 => copy_shuffle::<u8>(
                    state,
                    dst_span,
                    src_span,
                    &dst_params,
                    &src_params,
                    x_count,
                    y_count,
                ),
                2 => copy_shuffle::<u16>(
                    state,
                    dst_span,
                    src_span,
                    &dst_params,
                    &src_params,
                    x_count,
                    y_count,
                ),
                3 => copy_shuffle::<UInt24>(
                    state,
                    dst_span,
                    src_span,
                    &dst_params,
                    &src_params,
                    x_count,
                    y_count,
                ),
                4 => copy_shuffle::<u32>(
                    state,
                    dst_span,
                    src_span,
                    &dst_params,
                    &src_params,
                    x_count,
                    y_count,
                ),
                _ => {} // Unsupported component size
            }
        }

        mm.write_tracked_resource(sub_dst_start_va, dst_span);
        drop(dst_scratch);
        drop(src_scratch);
        if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
            invalidate_gpu_va_caches(
                mm,
                sub_dst_start_va,
                sub_dst_len as u64,
                buffer_cache,
                texture_cache,
            );
        }
    }

    /// Performs a 1D (buffer-to-buffer) DMA copy.
    fn dma_copy_1d(
        &self,
        mm: &crate::memory::MemoryManager,
        src_gpu_va: u64,
        dst_gpu_va: u64,
        size: u64,
        remap: bool,
        mut caches: Option<(&mut BufferCache, &mut TextureCache<R>)>,
    ) {
        let state = self.state.state();

        if remap
            && state.set_remap_components_dst_x() == SetRemapComponentsDst::ConstA
            && state.set_remap_components_dst_y() == SetRemapComponentsDst::ConstA
            && state.set_remap_components_dst_z() == SetRemapComponentsDst::ConstA
            && state.set_remap_components_dst_w() == SetRemapComponentsDst::ConstA
            && state.set_remap_components_num_src_components()
                == SetRemapComponentsNumComponents::One
            && state.set_remap_components_num_dst_components()
                == SetRemapComponentsNumComponents::One
            && state.set_remap_components_component_size() == SetRemapComponentsComponentSize::Four
        {
            // Fast path for clears: fill destination with constant A.
            let t0 = ryujinx_common::performance_counter::perf_prof::enabled()
                .then(std::time::Instant::now);
            let fill_value = state.set_remap_const_a;
            let clear_bytes = size * 4;
            if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                buffer_cache.clear_buffer_gpu_va(mm, dst_gpu_va, clear_bytes, fill_value);
                invalidate_texture_range_gpu_va(mm, dst_gpu_va, clear_bytes, texture_cache);
            } else {
                let fill_bytes = fill_value.to_ne_bytes();
                let mut buf = vec![0u8; clear_bytes as usize];
                for chunk in buf.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&fill_bytes);
                }
                mm.write(dst_gpu_va, &buf);
            }
            if let Some(t) = t0 {
                ryujinx_common::performance_counter::perf_prof::record_dma_1d_clear(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
        } else {
            // Buffer-to-buffer copy.
            let src_is_pitch = mm.get_kind(src_gpu_va).is_pitch();
            let dst_is_pitch = mm.get_kind(dst_gpu_va).is_pitch();

            let ampere_gob = self.context.is_ampere();
            if !src_is_pitch && dst_is_pitch {
                let t0 = ryujinx_common::performance_counter::perf_prof::enabled()
                    .then(std::time::Instant::now);
                if let Some((ref buffer_cache, ref texture_cache)) = caches {
                    flush_gpu_va_caches(mm, src_gpu_va, size, buffer_cache, texture_cache);
                }
                copy_gob_block_linear_to_linear(mm, src_gpu_va, dst_gpu_va, size, ampere_gob);
                if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                    invalidate_gpu_va_caches(mm, dst_gpu_va, size, buffer_cache, texture_cache);
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_dma_1d_gob(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            } else if src_is_pitch && !dst_is_pitch {
                let t0 = ryujinx_common::performance_counter::perf_prof::enabled()
                    .then(std::time::Instant::now);
                if let Some((ref buffer_cache, ref texture_cache)) = caches {
                    flush_gpu_va_caches(mm, src_gpu_va, size, buffer_cache, texture_cache);
                }
                copy_gob_linear_to_block_linear(mm, src_gpu_va, dst_gpu_va, size, ampere_gob);
                if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                    invalidate_gpu_va_caches(mm, dst_gpu_va, size, buffer_cache, texture_cache);
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_dma_1d_gob(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            } else if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                let t0 = ryujinx_common::performance_counter::perf_prof::enabled()
                    .then(std::time::Instant::now);
                flush_texture_range_gpu_va(mm, src_gpu_va, size, texture_cache);
                buffer_cache.copy_buffer_gpu_va(mm, src_gpu_va, dst_gpu_va, size);
                invalidate_texture_range_gpu_va(mm, dst_gpu_va, size, texture_cache);
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_dma_1d_copy(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            } else {
                let data = mm.get_span(src_gpu_va, size as usize, true);
                mm.write(dst_gpu_va, &data);
            }
        }
    }

    /// Reads the destination texture parameters from state.
    const fn read_dst_texture(&self) -> DmaTexture {
        let s = self.state.state();
        DmaTexture {
            memory_layout: MemoryLayout {
                packed: s.set_dst_block_size,
            },
            width: s.set_dst_width as i32,
            height: s.set_dst_height as i32,
            depth: s.set_dst_depth as i32,
            region_z: s.set_dst_layer as i32,
            region_x: (s.set_dst_origin & 0xFFFF) as u16,
            region_y: ((s.set_dst_origin >> 16) & 0xFFFF) as u16,
        }
    }

    /// Reads the source texture parameters from state.
    const fn read_src_texture(&self) -> DmaTexture {
        let s = self.state.state();
        DmaTexture {
            memory_layout: MemoryLayout {
                packed: s.set_src_block_size,
            },
            width: s.set_src_width as i32,
            height: s.set_src_height as i32,
            depth: s.set_src_depth as i32,
            region_z: s.set_src_layer as i32,
            region_x: (s.set_src_origin & 0xFFFF) as u16,
            region_y: ((s.set_src_origin >> 16) & 0xFFFF) as u16,
        }
    }

    /// Provides read access to the backing state.
    #[must_use]
    pub const fn state(&self) -> &DmaClassState {
        self.state.state()
    }

    /// Provides mutable access to the backing state.
    pub const fn state_mut(&mut self) -> &mut DmaClassState {
        self.state.state_mut()
    }
}

// ===========================================================================
// Free functions
// ===========================================================================

/// Flush GPU-modified buffers and *partially* overlapping textures for a fully
/// overwritten destination GPU VA range, skipping textures completely enclosed
/// inside the overwritten region.
fn flush_gpu_va_caches_partial_tex_timed<R: Renderer>(
    mm: &crate::memory::MemoryManager,
    gpu_va: u64,
    size: u64,
    buffer_cache: &BufferCache,
    texture_cache: &TextureCache<R>,
    timed: bool,
) -> (f64, f64) {
    if size == 0 {
        return (0.0, 0.0);
    }
    let mut buf_ns = 0u64;
    let mut tex_ns = 0u64;
    let range = mm.get_physical_regions(gpu_va, size);
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            let t0 = timed.then(std::time::Instant::now);
            buffer_cache.flush_range(sub.address(), sub.size());
            if let Some(t) = t0 {
                buf_ns = buf_ns.saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(0));
            }
            let t1 = timed.then(std::time::Instant::now);
            texture_cache.flush_partially_overlapping_range(sub.address(), sub.size());
            if let Some(t) = t1 {
                tex_ns = tex_ns.saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(0));
            }
        }
    }
    (buf_ns as f64 / 1e6, tex_ns as f64 / 1e6)
}

/// Flush GPU-modified buffers and textures overlapping a GPU VA range back to
/// guest physical memory before a CPU-side DMA read, optionally returning
/// `(buffer_flush_ms, texture_flush_ms)` for profiling.
fn flush_gpu_va_caches_timed<R: Renderer>(
    mm: &crate::memory::MemoryManager,
    gpu_va: u64,
    size: u64,
    buffer_cache: &BufferCache,
    texture_cache: &TextureCache<R>,
    timed: bool,
) -> (f64, f64) {
    if size == 0 {
        return (0.0, 0.0);
    }
    let mut buf_ns = 0u64;
    let mut tex_ns = 0u64;
    let range = mm.get_physical_regions(gpu_va, size);
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            let t0 = timed.then(std::time::Instant::now);
            buffer_cache.flush_range(sub.address(), sub.size());
            if let Some(t) = t0 {
                buf_ns = buf_ns.saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(0));
            }
            let t1 = timed.then(std::time::Instant::now);
            texture_cache.flush_overlapping_range(sub.address(), sub.size());
            if let Some(t) = t1 {
                tex_ns = tex_ns.saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(0));
            }
        }
    }
    (buf_ns as f64 / 1e6, tex_ns as f64 / 1e6)
}

/// Flush GPU-modified buffers and textures overlapping a GPU VA range back to
/// guest physical memory before a CPU-side DMA read.
fn flush_gpu_va_caches<R: Renderer>(
    mm: &crate::memory::MemoryManager,
    gpu_va: u64,
    size: u64,
    buffer_cache: &BufferCache,
    texture_cache: &TextureCache<R>,
) {
    let _ = flush_gpu_va_caches_timed(mm, gpu_va, size, buffer_cache, texture_cache, false);
}

/// Flush only overlapping GPU-modified textures for a GPU VA range.
fn flush_texture_range_gpu_va<R: Renderer>(
    mm: &crate::memory::MemoryManager,
    gpu_va: u64,
    size: u64,
    texture_cache: &TextureCache<R>,
) {
    if size == 0 {
        return;
    }
    let range = mm.get_physical_regions(gpu_va, size);
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            texture_cache.flush_overlapping_range(sub.address(), sub.size());
        }
    }
}

/// Invalidate cached buffers and textures overlapping a GPU VA range after a
/// CPU-side DMA write into guest memory.
fn invalidate_gpu_va_caches<R: Renderer>(
    mm: &crate::memory::MemoryManager,
    gpu_va: u64,
    size: u64,
    buffer_cache: &mut BufferCache,
    texture_cache: &TextureCache<R>,
) {
    if size == 0 {
        return;
    }
    texture_cache.invalidate_sparse_va_range(gpu_va, size);
    let range = mm.get_physical_regions(gpu_va, size);
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            buffer_cache.force_dirty_range(sub.address(), sub.size());
            texture_cache.invalidate_overlapping_range(sub.address(), sub.size());
        }
    }
}

/// Invalidate only overlapping cached textures for a GPU VA range.
fn invalidate_texture_range_gpu_va<R: Renderer>(
    mm: &crate::memory::MemoryManager,
    gpu_va: u64,
    size: u64,
    texture_cache: &TextureCache<R>,
) {
    if size == 0 {
        return;
    }
    texture_cache.invalidate_sparse_va_range(gpu_va, size);
    let range = mm.get_physical_regions(gpu_va, size);
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            texture_cache.invalidate_overlapping_range(sub.address(), sub.size());
        }
    }
}

/// Determines if a buffer-to-texture region covers the entirety of a texture.
const fn is_texture_copy_complete(
    tex: &DmaTexture,
    linear: bool,
    bpp: i32,
    stride: i32,
    x_count: i32,
    y_count: i32,
) -> bool {
    if linear {
        if stride <= 0 {
            return false;
        }
        let align_width = (STRIDE_ALIGNMENT as i32) / bpp;
        stride / bpp == align_up(x_count as usize, align_width as usize) as i32
    } else {
        let align_width = (GOB_ALIGNMENT as i32) / bpp;
        tex.region_x == 0
            && tex.region_y == 0
            && tex.region_z == 0
            && tex.depth <= 1
            && tex.width == align_up(x_count as usize, align_width as usize) as i32
            && tex.height == y_count
    }
}

/// Copies data from one texture region to another, performing layout
/// conversion if necessary.
fn copy_typed<T: Copy>(
    dst_span: &mut [u8],
    src_span: &[u8],
    dst: &TextureParams,
    src: &TextureParams,
    x_count: i32,
    y_count: i32,
) {
    let t_size = size_of::<T>();

    if src.linear && dst.linear && src.bpp == dst.bpp {
        // Optimized path for purely linear copies.
        let mut src_calc = src.calculator.clone();
        let mut dst_calc = dst.calculator.clone();
        for y in 0..y_count {
            src_calc.set_y(src.region_y + y);
            dst_calc.set_y(dst.region_y + y);
            let src_offset = (src_calc.get_offset(src.region_x) - src.base_offset) as usize;
            let dst_offset = (dst_calc.get_offset(dst.region_x) - dst.base_offset) as usize;
            let len = (x_count * src.bpp) as usize;
            if src_offset + len <= src_span.len() && dst_offset + len <= dst_span.len() {
                dst_span[dst_offset..dst_offset + len]
                    .copy_from_slice(&src_span[src_offset..src_offset + len]);
            }
        }
    } else if src.bpp == dst.bpp && matches!(t_size, 1 | 2 | 4 | 8 | 16) {
        copy_rows(dst_span, src_span, dst, src, x_count, y_count);
    } else {
        // Per-pixel copy with layout conversion.
        let mut src_calc = src.calculator.clone();
        let mut dst_calc = dst.calculator.clone();
        for y in 0..y_count {
            src_calc.set_y(src.region_y + y);
            dst_calc.set_y(dst.region_y + y);

            for x in 0..x_count {
                let src_offset = (src_calc.get_offset(src.region_x + x) - src.base_offset) as usize;
                let dst_offset = (dst_calc.get_offset(dst.region_x + x) - dst.base_offset) as usize;

                if src_offset + t_size <= src_span.len() && dst_offset + t_size <= dst_span.len() {
                    dst_span[dst_offset..dst_offset + t_size]
                        .copy_from_slice(&src_span[src_offset..src_offset + t_size]);
                }
            }
        }
    }
}

/// Distances between the 16-byte runs that make up 64 bytes of a texture row, and
/// from there to the next 64 bytes.
///
/// The X and Y coordinates contribute to an offset independently of each other, so
/// these hold wherever the X coordinate is a multiple of 64 bytes.
struct RowRuns {
    /// Distance of each run from the first one, in ascending order.
    runs: [usize; 4],
    /// Distance to the first run of the next 64 bytes.
    next: usize,
}

impl RowRuns {
    /// Bytes of a row covered by the runs.
    const ROW_BYTES: i32 = 64;
    /// Bytes per run.
    const RUN_BYTES: usize = 16;

    fn new(params: &TextureParams) -> Self {
        let origin = params.calculator.get_offset(0);
        let distance =
            |byte_x: i32| (params.calculator.get_offset(byte_x / params.bpp) - origin) as usize;
        Self {
            runs: [0, distance(16), distance(32), distance(48)],
            next: distance(Self::ROW_BYTES),
        }
    }

    /// Bytes between the start of the first run and the end of the last one.
    const fn span(&self) -> usize {
        self.runs[3] + Self::RUN_BYTES
    }
}

/// Copies between textures of the same power-of-two bytes per pixel (up to 16), at
/// least one of them block-linear, in runs that are contiguous in both of them.
fn copy_rows(
    dst_span: &mut [u8],
    src_span: &[u8],
    dst: &TextureParams,
    src: &TextureParams,
    x_count: i32,
    y_count: i32,
) {
    let bpp = src.bpp;
    let row_bytes = x_count * bpp;
    let (src_runs, dst_runs) = (RowRuns::new(src), RowRuns::new(dst));
    let mut src_calc = src.calculator.clone();
    let mut dst_calc = dst.calculator.clone();
    // Position within 64 bytes of a row. Linear rows are contiguous throughout, so
    // any position will do.
    let phase = |params: &TextureParams, x: i32| {
        if params.linear {
            0
        } else {
            (params.region_x * bpp + x) & (RowRuns::ROW_BYTES - 1)
        }
    };

    for y in 0..y_count {
        src_calc.set_y(src.region_y + y);
        dst_calc.set_y(dst.region_y + y);

        let mut x = 0;
        while x < row_bytes {
            let mut src_offset =
                (src_calc.get_offset(src.region_x + x / bpp) - src.base_offset) as usize;
            let mut dst_offset =
                (dst_calc.get_offset(dst.region_x + x / bpp) - dst.base_offset) as usize;
            let (src_phase, dst_phase) = (phase(src, x), phase(dst, x));

            if src_phase == 0 && dst_phase == 0 {
                let start = x;
                while row_bytes - x >= RowRuns::ROW_BYTES {
                    let (Some(from), Some(to)) = (
                        src_span.get(src_offset..src_offset.saturating_add(src_runs.span())),
                        dst_span.get_mut(dst_offset..dst_offset.saturating_add(dst_runs.span())),
                    ) else {
                        break;
                    };
                    for (&s, &d) in src_runs.runs.iter().zip(&dst_runs.runs) {
                        to[d..d + RowRuns::RUN_BYTES]
                            .copy_from_slice(&from[s..s + RowRuns::RUN_BYTES]);
                    }
                    src_offset += src_runs.next;
                    dst_offset += dst_runs.next;
                    x += RowRuns::ROW_BYTES;
                }
                if x != start {
                    continue;
                }
            }

            let run_bytes = RowRuns::RUN_BYTES as i32;
            let len = (row_bytes - x)
                .min(run_bytes - src_phase % run_bytes)
                .min(run_bytes - dst_phase % run_bytes);
            if let (Some(from), Some(to)) = (
                src_span.get(src_offset..src_offset.saturating_add(len as usize)),
                dst_span.get_mut(dst_offset..dst_offset.saturating_add(len as usize)),
            ) {
                to.copy_from_slice(from);
            }
            x += len;
        }
    }
}

/// Copies data with component shuffling (remap).
fn copy_shuffle<T: Copy>(
    state: &DmaClassState,
    dst_span: &mut [u8],
    src_span: &[u8],
    dst: &TextureParams,
    src: &TextureParams,
    x_count: i32,
    y_count: i32,
) {
    let t_size = size_of::<T>();
    let dst_components = state.set_remap_components_num_dst_components() as i32 + 1;

    for i in 0..dst_components {
        let component_dst = match i {
            0 => state.set_remap_components_dst_x(),
            1 => state.set_remap_components_dst_y(),
            2 => state.set_remap_components_dst_z(),
            _ => state.set_remap_components_dst_w(),
        };

        let offset = t_size * i as usize;

        match component_dst {
            SetRemapComponentsDst::SrcX => {
                copy_typed_at_offset::<T>(
                    dst_span, src_span, dst, src, x_count, y_count, offset, 0,
                );
            }
            SetRemapComponentsDst::SrcY => {
                copy_typed_at_offset::<T>(
                    dst_span, src_span, dst, src, x_count, y_count, offset, t_size,
                );
            }
            SetRemapComponentsDst::SrcZ => {
                copy_typed_at_offset::<T>(
                    dst_span,
                    src_span,
                    dst,
                    src,
                    x_count,
                    y_count,
                    offset,
                    t_size * 2,
                );
            }
            SetRemapComponentsDst::SrcW => {
                copy_typed_at_offset::<T>(
                    dst_span,
                    src_span,
                    dst,
                    src,
                    x_count,
                    y_count,
                    offset,
                    t_size * 3,
                );
            }
            SetRemapComponentsDst::ConstA => {
                let fill_bytes = state.set_remap_const_a.to_ne_bytes();
                fill_typed::<T>(
                    dst_span,
                    dst,
                    x_count,
                    y_count,
                    offset,
                    &fill_bytes[..t_size],
                );
            }
            SetRemapComponentsDst::ConstB => {
                let fill_bytes = state.set_remap_const_b.to_ne_bytes();
                fill_typed::<T>(
                    dst_span,
                    dst,
                    x_count,
                    y_count,
                    offset,
                    &fill_bytes[..t_size],
                );
            }
            _ => {}
        }
    }
}

/// Copies data with a component offset in both source and destination.
fn copy_typed_at_offset<T: Copy>(
    dst_span: &mut [u8],
    src_span: &[u8],
    dst: &TextureParams,
    src: &TextureParams,
    x_count: i32,
    y_count: i32,
    dst_offset_add: usize,
    src_offset_add: usize,
) {
    let t_size = size_of::<T>();
    let mut src_calc = src.calculator.clone();
    let mut dst_calc = dst.calculator.clone();

    for y in 0..y_count {
        src_calc.set_y(src.region_y + y);
        dst_calc.set_y(dst.region_y + y);

        for x in 0..x_count {
            let src_off =
                (src_calc.get_offset(src.region_x + x) - src.base_offset) as usize + src_offset_add;
            let dst_off =
                (dst_calc.get_offset(dst.region_x + x) - dst.base_offset) as usize + dst_offset_add;

            if src_off + t_size <= src_span.len() && dst_off + t_size <= dst_span.len() {
                dst_span[dst_off..dst_off + t_size]
                    .copy_from_slice(&src_span[src_off..src_off + t_size]);
            }
        }
    }
}

/// Fills a component offset with a constant value.
fn fill_typed<T: Copy>(
    dst_span: &mut [u8],
    dst: &TextureParams,
    x_count: i32,
    y_count: i32,
    dst_offset_add: usize,
    fill_value: &[u8],
) {
    let t_size = size_of::<T>();
    let mut dst_calc = dst.calculator.clone();

    for y in 0..y_count {
        dst_calc.set_y(dst.region_y + y);

        for x in 0..x_count {
            let dst_off =
                (dst_calc.get_offset(dst.region_x + x) - dst.base_offset) as usize + dst_offset_add;

            if dst_off + t_size <= dst_span.len() && fill_value.len() >= t_size {
                dst_span[dst_off..dst_off + t_size].copy_from_slice(&fill_value[..t_size]);
            }
        }
    }
}

/// Copies block-linear GOB data to linear destination.
///
/// `convert_gob_linear_to_block_linear_address` only permutes bits `4..=8`
/// (within each 512-byte GOB), so we bulk-read the aligned source GOB range
/// once, permute 16-byte chunks in memory, and perform a single `mm.write`.
fn copy_gob_block_linear_to_linear(
    mm: &crate::memory::MemoryManager,
    src_gpu_va: u64,
    dst_gpu_va: u64,
    size: u64,
    ampere_gob: bool,
) {
    if size == 0 {
        return;
    }
    let src_gob_start = src_gpu_va & !0x1ff;
    let src_gob_end = (src_gpu_va.saturating_add(size).saturating_add(0x1ff)) & !0x1ff;
    let src_len = (src_gob_end - src_gob_start) as usize;
    let mut src_scratch = DmaScratch::take(&DMA_SRC_SCRATCH, src_len);
    mm.read_bytes_into(src_gob_start, src_scratch.as_mut_slice(src_len), true);
    let src_span = src_scratch.as_slice(src_len);
    // Every byte is overwritten below, as the source covers whole GOBs.
    let mut dst_scratch = DmaScratch::take(&DMA_DST_SCRATCH, size as usize);
    let dst_buf = dst_scratch.as_mut_slice(size as usize);

    if (src_gpu_va | dst_gpu_va | size) & 0xf == 0 {
        let mut offset = 0u64;
        while offset < size {
            let src_addr =
                convert_gob_linear_to_block_linear_address(src_gpu_va + offset, ampere_gob);
            let s = (src_addr - src_gob_start) as usize;
            let d = offset as usize;
            if s + 16 <= src_span.len() && d + 16 <= dst_buf.len() {
                dst_buf[d..d + 16].copy_from_slice(&src_span[s..s + 16]);
            }
            offset += 16;
        }
    } else {
        let mut offset = 0u64;
        while offset < size {
            let src_addr =
                convert_gob_linear_to_block_linear_address(src_gpu_va + offset, ampere_gob);
            let s = (src_addr - src_gob_start) as usize;
            let d = offset as usize;
            if s < src_span.len() && d < dst_buf.len() {
                dst_buf[d] = src_span[s];
            }
            offset += 1;
        }
    }
    mm.write(dst_gpu_va, dst_buf);
}

/// Copies linear GOB data to block-linear destination.
///
/// Bulk-reads the linear source once, permutes within 512-byte GOBs in memory,
/// and performs a single `mm.write` to the aligned destination GOB range.
fn copy_gob_linear_to_block_linear(
    mm: &crate::memory::MemoryManager,
    src_gpu_va: u64,
    dst_gpu_va: u64,
    size: u64,
    ampere_gob: bool,
) {
    if size == 0 {
        return;
    }
    let dst_gob_start = dst_gpu_va & !0x1ff;
    let dst_gob_end = (dst_gpu_va.saturating_add(size).saturating_add(0x1ff)) & !0x1ff;
    let dst_gob_len = (dst_gob_end - dst_gob_start) as usize;
    let mut src_scratch = DmaScratch::take(&DMA_SRC_SCRATCH, size as usize);
    mm.read_bytes_into(src_gpu_va, src_scratch.as_mut_slice(size as usize), true);
    let src_span = src_scratch.as_slice(size as usize);
    let mut dst_scratch = DmaScratch::take(&DMA_DST_SCRATCH, dst_gob_len);
    let dst_buf = dst_scratch.as_mut_slice(dst_gob_len);
    // Whole 512B GOBs are overwritten entirely; partial ones keep the other bytes.
    if dst_gob_start != dst_gpu_va || dst_gob_len != size as usize {
        mm.read_bytes_into(dst_gob_start, dst_buf, false);
    }

    if (src_gpu_va | dst_gpu_va | size) & 0xf == 0 {
        let mut offset = 0u64;
        while offset < size {
            let dst_addr =
                convert_gob_linear_to_block_linear_address(dst_gpu_va + offset, ampere_gob);
            let s = offset as usize;
            let d = (dst_addr - dst_gob_start) as usize;
            if s + 16 <= src_span.len() && d + 16 <= dst_buf.len() {
                dst_buf[d..d + 16].copy_from_slice(&src_span[s..s + 16]);
            }
            offset += 16;
        }
    } else {
        let mut offset = 0u64;
        while offset < size {
            let dst_addr =
                convert_gob_linear_to_block_linear_address(dst_gpu_va + offset, ampere_gob);
            let s = offset as usize;
            let d = (dst_addr - dst_gob_start) as usize;
            if s < src_span.len() && d < dst_buf.len() {
                dst_buf[d] = src_span[s];
            }
            offset += 1;
        }
    }
    mm.write(dst_gob_start, dst_buf);
}

/// Calculates the GOB block-linear address from a linear address.
///
/// - Maxwell (`ampere_gob == false`): `y2 y1 y0 x5 x4 x3 x2 x1 x0` -> `x5 y2 y1 x4 y0 x3 x2 x1 x0`
/// - Ampere (`ampere_gob == true`):   `y2 y1 y0 x5 x4 x3 x2 x1 x0` -> `x5 y2 x4 y1 y0 x3 x2 x1 x0`
const fn convert_gob_linear_to_block_linear_address(address: u64, ampere_gob: bool) -> u64 {
    if ampere_gob {
        (address & !0x1f0)
            | ((address & 0x100) >> 1)
            | ((address & 0x0c0) >> 2)
            | ((address & 0x020) << 3)
            | ((address & 0x010) << 2)
    } else {
        (address & !0x1f0)
            | ((address & 0x40) >> 2)
            | ((address & 0x10) << 1)
            | ((address & 0x180) >> 1)
            | ((address & 0x20) << 3)
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gob_address_conversion_identity_low_bits() {
        // Low 4 bits should be preserved.
        for addr in 0u64..16 {
            assert_eq!(
                convert_gob_linear_to_block_linear_address(addr, false),
                addr,
                "Low bits should pass through (Maxwell)"
            );
            assert_eq!(
                convert_gob_linear_to_block_linear_address(addr, true),
                addr,
                "Low bits should pass through (Ampere)"
            );
        }
    }

    #[test]
    fn gob_address_conversion_specific_values() {
        // Verify bit shuffling for known patterns (Maxwell and Ampere).
        let addr = 0x1F0u64;
        assert_eq!(
            convert_gob_linear_to_block_linear_address(addr, false),
            0x10 | 0x20 | 0xC0 | 0x100
        );
        assert_eq!(
            convert_gob_linear_to_block_linear_address(addr, true),
            0x1F0
        );
        // Ampere swaps bits 5 and 6 relative to Maxwell: x4 (bit 4 -> bit 6), y1 (bit 7 -> bit 5).
        assert_eq!(convert_gob_linear_to_block_linear_address(0x10, true), 0x40);
        assert_eq!(convert_gob_linear_to_block_linear_address(0x80, true), 0x20);
        assert_eq!(
            convert_gob_linear_to_block_linear_address(0x10, false),
            0x20
        );
        assert_eq!(
            convert_gob_linear_to_block_linear_address(0x80, false),
            0x40
        );
    }

    #[test]
    fn gob_address_preserves_high_bits() {
        let addr = 0xFF00_0000_0000_0000u64;
        assert_eq!(
            convert_gob_linear_to_block_linear_address(addr, false),
            addr
        );
        assert_eq!(convert_gob_linear_to_block_linear_address(addr, true), addr);
    }

    #[test]
    fn is_texture_copy_complete_linear() {
        let tex = DmaTexture {
            memory_layout: MemoryLayout { packed: 0 },
            width: 64,
            height: 64,
            depth: 1,
            region_z: 0,
            region_x: 0,
            region_y: 0,
        };

        // Linear, stride = 128, bpp = 4, x_count = 32
        // align_width = 32 / 4 = 8
        // AlignUp(32, 8) = 32
        // stride / bpp = 128 / 4 = 32 = AlignUp(32, 8)
        assert!(is_texture_copy_complete(&tex, true, 4, 128, 32, 64));

        // Negative stride should fail.
        assert!(!is_texture_copy_complete(&tex, true, 4, -128, 32, 64));
    }

    #[test]
    fn is_texture_copy_complete_block_linear() {
        let tex = DmaTexture {
            memory_layout: MemoryLayout { packed: 0 },
            width: 64,
            height: 64,
            depth: 1,
            region_z: 0,
            region_x: 0,
            region_y: 0,
        };

        // Block linear, bpp = 4, x_count = 16, y_count = 64
        // align_width = 64 / 4 = 16
        // tex.width = 64 == AlignUp(16, 16) = 16? No, 64 != 16
        assert!(!is_texture_copy_complete(&tex, false, 4, 0, 16, 64));

        // x_count = 64, y_count = 64
        // AlignUp(64, 16) = 64 == tex.width(64), tex.height(64) == y_count(64)
        assert!(is_texture_copy_complete(&tex, false, 4, 0, 64, 64));
    }

    #[test]
    fn copy_flags_parsing() {
        let flags = CopyFlags::from_bits_truncate((1 << 7) | (1 << 9));
        assert!(flags.contains(CopyFlags::SRC_LINEAR));
        assert!(!flags.contains(CopyFlags::DST_LINEAR));
        assert!(flags.contains(CopyFlags::MULTI_LINE_ENABLE));
        assert!(!flags.contains(CopyFlags::REMAP_ENABLE));
    }

    #[test]
    fn copy_typed_linear_to_linear() {
        // Simple 4x2 copy, 1 bpp, linear-to-linear.
        let src_data: Vec<u8> = vec![1, 2, 3, 4, 0, 0, 0, 0, 5, 6, 7, 8, 0, 0, 0, 0];
        let mut dst_data = vec![0u8; 16];

        let src_calc = OffsetCalculator::new(8, 2, 8, true, 1, 1, 1);
        let dst_calc = OffsetCalculator::new(8, 2, 8, true, 1, 1, 1);

        let src_params = TextureParams {
            region_x: 0,
            region_y: 0,
            base_offset: 0,
            bpp: 1,
            linear: true,
            calculator: src_calc,
        };
        let dst_params = TextureParams {
            region_x: 0,
            region_y: 0,
            base_offset: 0,
            bpp: 1,
            linear: true,
            calculator: dst_calc,
        };

        copy_typed::<u8>(&mut dst_data, &src_data, &dst_params, &src_params, 4, 2);

        assert_eq!(&dst_data[0..4], &[1, 2, 3, 4]);
        assert_eq!(&dst_data[8..12], &[5, 6, 7, 8]);
    }

    /// Pixel-by-pixel reference for [`copy_typed`].
    fn copy_pixels(
        dst_span: &mut [u8],
        src_span: &[u8],
        dst: &TextureParams,
        src: &TextureParams,
        x_count: i32,
        y_count: i32,
    ) {
        let bpp = src.bpp as usize;
        for y in 0..y_count {
            for x in 0..x_count {
                let offset = |t: &TextureParams| {
                    t.calculator.get_offset_xy(t.region_x + x, t.region_y + y) as usize
                };
                let (s, d) = (offset(src), offset(dst));
                dst_span[d..d + bpp].copy_from_slice(&src_span[s..s + bpp]);
            }
        }
    }

    #[test]
    fn copy_typed_matches_pixel_copies_across_layouts() {
        const WIDTH_BYTES: i32 = 256;
        const HEIGHT: i32 = 32;

        fn check<T: Copy>(ampere_gob: bool) {
            let bpp = size_of::<T>() as i32;
            let width = WIDTH_BYTES / bpp;
            let params = |linear: bool, gob_y: i32, region_x: i32, region_y: i32| TextureParams {
                region_x,
                region_y,
                base_offset: 0,
                bpp,
                linear,
                calculator: OffsetCalculator::new_with_order(
                    width,
                    HEIGHT,
                    WIDTH_BYTES,
                    linear,
                    gob_y,
                    1,
                    bpp,
                    ampere_gob,
                ),
            };
            let src_data: Vec<u8> = (0..(WIDTH_BYTES * HEIGHT) as usize)
                .map(|i| (i * 7 + i / 251) as u8)
                .collect();

            for (src_linear, dst_linear) in [(true, false), (false, true), (false, false)] {
                // Whole rows, the same and different positions within a GOB, and
                // positions that are not even aligned to 16 bytes.
                for (src_x, dst_x, x_count) in [
                    (0, 0, width),
                    (64 / bpp, 0, width / 2),
                    (0, 16 / bpp, width - 16 / bpp),
                    (1, 1, width - 1),
                    (1, 3, width - 5),
                ] {
                    let src = params(src_linear, 2, src_x, 1);
                    let dst = params(dst_linear, 4, dst_x, 3);
                    let mut expected = vec![0u8; src_data.len()];
                    copy_pixels(&mut expected, &src_data, &dst, &src, x_count, 27);
                    let mut actual = vec![0u8; src_data.len()];
                    copy_typed::<T>(&mut actual, &src_data, &dst, &src, x_count, 27);
                    assert!(
                        actual == expected,
                        "bpp={bpp} ampere={ampere_gob} linear=({src_linear},{dst_linear}) \
                         x=({src_x},{dst_x}) count={x_count}"
                    );
                }
            }
        }

        for ampere_gob in [false, true] {
            check::<u8>(ampere_gob);
            check::<u32>(ampere_gob);
            check::<u128>(ampere_gob);
        }
    }

    #[test]
    fn scratch_buffers_are_reused_across_growing_sizes() {
        let capacity = |len: usize| {
            let scratch = DmaScratch::take(&DMA_SRC_SCRATCH, len);
            assert_eq!(scratch.as_slice(len).len(), len);
            scratch.buf.capacity()
        };
        assert_eq!(capacity(1), MIN_DMA_SCRATCH_BYTES);
        assert_eq!(capacity(MIN_DMA_SCRATCH_BYTES), MIN_DMA_SCRATCH_BYTES);
        // Growing past half of the limit must not outgrow what is retained.
        assert_eq!(capacity(9 << 20), MAX_DMA_SCRATCH_BYTES);
        assert_eq!(capacity(1), MAX_DMA_SCRATCH_BYTES);
        // Larger ones are not kept, and do not displace the retained one.
        assert!(capacity(MAX_DMA_SCRATCH_BYTES + 1) > MAX_DMA_SCRATCH_BYTES);
        assert_eq!(capacity(1), MAX_DMA_SCRATCH_BYTES);
    }

    #[test]
    fn release_semaphore_does_not_panic_without_mm() {
        use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
        use crate::engine::test_utils::MockRenderer;
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;

        let config = GraphicsConfig::default();
        let ctx = Arc::new(GpuContext::new(MockRenderer, config, Default::default()));
        let device = Arc::new(GPFifoDevice::new());
        let channel = Arc::new(GpuChannel::new(device));

        let engine = DmaClass::<MockRenderer>::new(ctx, channel);
        // No memory manager bound -- should not panic.
        engine.release_semaphore(0);
        engine.release_semaphore(1 << 3); // ReleaseOneWordSemaphore
    }

    #[test]
    fn dma_copy_1d_simple() {
        use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
        use crate::engine::test_utils::MockRenderer;
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::memory::PhysicalMemoryOps;

        struct SimpleMem {
            data: std::sync::Mutex<Vec<u8>>,
        }
        impl PhysicalMemoryOps for SimpleMem {
            fn read(&self, pa: u64, buf: &mut [u8]) {
                let d = self.data.lock().unwrap();
                let s = pa as usize;
                let e = (s + buf.len()).min(d.len());
                buf[..e - s].copy_from_slice(&d[s..e]);
            }
            fn read_tracked(&self, pa: u64, d: &mut [u8]) {
                self.read(pa, d);
            }
            fn get_span(&self, pa: u64, size: usize, _: bool) -> Vec<u8> {
                let d = self.data.lock().unwrap();
                let s = pa as usize;
                let e = (s + size).min(d.len());
                d[s..e].to_vec()
            }
            fn write(&self, pa: u64, buf: &[u8]) {
                let mut d = self.data.lock().unwrap();
                let s = pa as usize;
                let e = (s + buf.len()).min(d.len());
                d[s..e].copy_from_slice(&buf[..e - s]);
            }
            fn write_tracked_resource(&self, pa: u64, d: &[u8]) {
                self.write(pa, d);
            }
            fn write_untracked(&self, pa: u64, d: &[u8]) {
                self.write(pa, d);
            }
            fn write_with_redundancy_check(&self, pa: u64, d: &[u8]) -> bool {
                self.write(pa, d);
                true
            }
            fn is_mapped(&self, pa: u64) -> bool {
                (pa as usize) < self.data.lock().unwrap().len()
            }
        }

        let config = GraphicsConfig::default();
        let ctx = Arc::new(GpuContext::new(MockRenderer, config, Default::default()));
        let device = Arc::new(GPFifoDevice::new());
        let channel = Arc::new(GpuChannel::new(device));

        // Create physical memory with some data.
        let mut mem_data = vec![0u8; 0x10000];
        // Write test data at PA 0x1000.
        mem_data[0x1000..0x1008].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44]);

        let phys = Box::new(SimpleMem {
            data: std::sync::Mutex::new(mem_data),
        });
        let mm = crate::memory::MemoryManager::new(phys);
        use crate::memory::PteKind;
        // Map VA 0x1000 -> PA 0x1000, and VA 0x2000 -> PA 0x2000.
        mm.map(0x1000, 0x1000, 0x1000, PteKind::Pitch);
        mm.map(0x2000, 0x2000, 0x1000, PteKind::Pitch);
        let mm = Arc::new(mm);
        channel.bind_memory(mm.clone());

        let mut engine = DmaClass::<MockRenderer>::new(ctx, channel);

        // Set up state for a simple 8-byte linear copy.
        engine.state.state_mut().offset_in_lower = 0x1000;
        engine.state.state_mut().offset_out_lower = 0x2000;
        engine.state.state_mut().line_length_in = 8;
        engine.state.state_mut().line_count = 1;

        // LaunchDma with DataTransferType=NonPipelined (2) | SrcLinear | DstLinear.
        engine.dma_copy(2 | (1 << 7) | (1 << 8), None);

        // Verify data was copied.
        let result = mm.get_span(0x2000, 8, false);
        assert_eq!(&result, &[0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44]);
    }

    #[test]
    fn dma_copy_masks_reserved_upper_va_bits() {
        use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
        use crate::engine::test_utils::MockRenderer;
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::memory::{PhysicalMemoryOps, PteKind};

        struct SimpleMem {
            data: std::sync::Mutex<Vec<u8>>,
        }
        impl PhysicalMemoryOps for SimpleMem {
            fn read(&self, pa: u64, buf: &mut [u8]) {
                let d = self.data.lock().unwrap();
                let s = pa as usize;
                let e = (s + buf.len()).min(d.len());
                buf[..e - s].copy_from_slice(&d[s..e]);
            }
            fn read_tracked(&self, pa: u64, d: &mut [u8]) {
                self.read(pa, d);
            }
            fn get_span(&self, pa: u64, size: usize, _: bool) -> Vec<u8> {
                let d = self.data.lock().unwrap();
                let s = pa as usize;
                let e = (s + size).min(d.len());
                d[s..e].to_vec()
            }
            fn write(&self, pa: u64, buf: &[u8]) {
                let mut d = self.data.lock().unwrap();
                let s = pa as usize;
                let e = (s + buf.len()).min(d.len());
                d[s..e].copy_from_slice(&buf[..e - s]);
            }
            fn write_tracked_resource(&self, pa: u64, d: &[u8]) {
                self.write(pa, d);
            }
            fn write_untracked(&self, pa: u64, d: &[u8]) {
                self.write(pa, d);
            }
            fn write_with_redundancy_check(&self, pa: u64, d: &[u8]) -> bool {
                self.write(pa, d);
                true
            }
            fn is_mapped(&self, pa: u64) -> bool {
                (pa as usize) < self.data.lock().unwrap().len()
            }
        }

        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            Default::default(),
        ));
        let channel = Arc::new(GpuChannel::new(Arc::new(GPFifoDevice::new())));

        let mut mem_data = vec![0u8; 0x10000];
        mem_data[0x1000..0x1008].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44]);
        let mm = {
            let mm = crate::memory::MemoryManager::new(Box::new(SimpleMem {
                data: std::sync::Mutex::new(mem_data),
            }));
            mm.map(0x1000, 0x1000, 0x1000, PteKind::Pitch);
            mm.map(0x2000, 0x2000, 0x1000, PteKind::Pitch);
            Arc::new(mm)
        };
        channel.bind_memory(mm.clone());

        let mut engine = DmaClass::<MockRenderer>::new(ctx, channel);
        // GPU VAs are 40-bit: reserved bits 8:31 of the upper offset word must be
        // masked off. Set bit 8 on both upper words -- the masked source/dest VAs
        // stay 0x1000/0x2000 (mapped). An UNMASKED VA would be 0x100_0000_1000
        // (out of range), so the copy would read zeros / write nowhere and 0x2000
        // would stay zero. This is the #53-class regression the raw-field bug had.
        engine.state.state_mut().offset_in_upper = 0x100;
        engine.state.state_mut().offset_in_lower = 0x1000;
        engine.state.state_mut().offset_out_upper = 0x100;
        engine.state.state_mut().offset_out_lower = 0x2000;
        engine.state.state_mut().line_length_in = 8;
        engine.state.state_mut().line_count = 1;

        engine.dma_copy(2 | (1 << 7) | (1 << 8), None); // NonPipelined | SrcLinear | DstLinear

        let result = mm.get_span(0x2000, 8, false);
        assert_eq!(
            &result,
            &[0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44],
            "the copy must use the 8-bit-masked VA (reserved upper bits ignored)"
        );
    }

    #[test]
    fn is_texture_copy_complete_rejects_multi_slice_and_nonzero_region_z() {
        let mut tex = DmaTexture {
            memory_layout: crate::engine::types::MemoryLayout { packed: 0 },
            width: 64,
            height: 64,
            depth: 1,
            region_z: 0,
            region_x: 0,
            region_y: 0,
        };
        assert!(is_texture_copy_complete(&tex, false, 4, 0, 64, 64));

        tex.depth = 6;
        assert!(
            !is_texture_copy_complete(&tex, false, 4, 0, 64, 64),
            "multi-slice textures (cubemaps/2D arrays) must not take the 2D complete-copy fast path"
        );

        tex.depth = 1;
        tex.region_z = 2;
        assert!(
            !is_texture_copy_complete(&tex, false, 4, 0, 64, 64),
            "non-zero region_z slice copies must not overwrite slice 0"
        );
    }
}
