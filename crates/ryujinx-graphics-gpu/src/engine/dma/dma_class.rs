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

use ryujinx_common::utilities::bit_utils::{align_up, div_round_up_i32};
use ryujinx_graphics_device::DeviceState;
use ryujinx_graphics_gal::{Rectangle, Renderer, Texture as GalTexture};
use ryujinx_graphics_texture::layout_converter;
use ryujinx_graphics_texture::offset_calculator::OffsetCalculator;
use ryujinx_graphics_texture::size_calculator::get_mip_gob_block_sizes;
use ryujinx_graphics_texture::size_info::SizeInfo;
use ryujinx_graphics_texture::{GOB_HEIGHT, GOB_SIZE, GOB_STRIDE};
use ryujinx_memory::range::{AddressRange, MultiRange};

use super::DmaTexture;
use super::dma_class_state::DmaClassState;
use super::dma_class_state_enums::{
    SetRemapComponentsComponentSize, SetRemapComponentsDst, SetRemapComponentsNumComponents,
};
use crate::constants::{GOB_ALIGNMENT, STRIDE_ALIGNMENT};
use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::engine::types::MemoryLayout;
use crate::gpu_channel::GpuChannel;
use crate::gpu_context::GpuContext;
use crate::image::TextureInfo;
use crate::image::texture::Texture;
use crate::image::texture_cache::{DmaSubrect, TextureCache};
use crate::memory::buffer_cache::SPARSE_BUFFER_ALIGNMENT_SIZE;
use crate::memory::{BufferCache, BufferStage, PTE_UNMAPPED};

/// Register byte offset of `launch_dma` in `DmaClassState`.
pub const LAUNCH_DMA_OFFSET: i32 = 0x300;

/// Smallest per-thread DMA scratch buffer (256 KiB).
const MIN_DMA_SCRATCH_BYTES: usize = 256 * 1024;
/// Maximum per-thread DMA scratch buffer size retained for reuse (16 MiB).
const MAX_DMA_SCRATCH_BYTES: usize = 16 * 1024 * 1024;
/// Most bytes that a copy may write, or a slice of a surface have (safety guard, 1 GiB).
/// Only malformed commands ask for more.
const MAX_COPY_BYTES: u64 = 1 << 30;
/// Most GOBs that a block has in a direction.
const MAX_GOB_BLOCKS: u64 = 32;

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

/// A surface as the guest describes it, and the rectangle of it that is copied.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CopySurface {
    /// Whether it has rows that are `stride` bytes apart, instead of GOBs. The size, the
    /// layer and the blocks are not used then, and may be anything.
    pub(crate) is_linear: bool,
    pub(crate) stride: i32,
    pub(crate) width: i32,
    pub(crate) height: i32,
    pub(crate) gob_blocks_in_y: i32,
    pub(crate) gob_blocks_in_z: i32,
    pub(crate) bytes_per_pixel: i32,
    pub(crate) x: i32,
    pub(crate) y: i32,
    pub(crate) layer: i32,
    pub(crate) x_count: i32,
    pub(crate) y_count: i32,
}

impl CopySurface {
    /// Whether [`OffsetCalculator`], which only has 32 bits, can tell where everything in
    /// the rectangle is, and whether the copy has a reasonable size.
    pub(crate) fn is_valid(&self) -> bool {
        self.size().is_some()
    }

    /// Returns the size up to the last slice that is copied, or `None` if it is invalid.
    fn size(&self) -> Option<u64> {
        let unsigned = |value: i32| u64::try_from(value).ok();
        let bytes_per_pixel = unsigned(self.bytes_per_pixel)?;
        let row_bytes = unsigned(self.x_count)?.checked_mul(bytes_per_pixel)?;
        let copied = row_bytes.checked_mul(unsigned(self.y_count)?)?;
        let x_end = unsigned(self.x)?
            .checked_mul(bytes_per_pixel)?
            .checked_add(row_bytes)?;
        let y_end = unsigned(self.y)?.checked_add(unsigned(self.y_count)?)?;

        let (slice_size, slices) = if self.is_linear {
            // The last row does not have to have a whole stride.
            let stride = unsigned(self.stride.checked_abs()?)?;
            let size = stride
                .checked_mul(y_end.saturating_sub(1))?
                .checked_add(x_end)?;
            (size, 1)
        } else {
            let gob_blocks =
                |value| unsigned(value).filter(|count| (1..=MAX_GOB_BLOCKS).contains(count));
            let gob_blocks_in_y = gob_blocks(self.gob_blocks_in_y)?;
            let gob_blocks_in_z = gob_blocks(self.gob_blocks_in_z)?;
            // The rectangle may be outside of the surface.
            let width = unsigned(self.width)?
                .checked_mul(bytes_per_pixel)?
                .max(x_end);
            let height = unsigned(self.height)?.max(y_end);
            let size = (GOB_SIZE as u64 * gob_blocks_in_y * gob_blocks_in_z)
                .checked_mul(width.div_ceil(GOB_STRIDE as u64))?
                .checked_mul(height.div_ceil(GOB_HEIGHT as u64 * gob_blocks_in_y))?;
            (size, unsigned(self.layer)? / gob_blocks_in_z + 1)
        };
        if slice_size.max(copied) > MAX_COPY_BYTES {
            return None;
        }
        slice_size
            .checked_mul(slices)
            .filter(|&size| i32::try_from(size).is_ok())
    }

    /// Returns what computes the offsets in the surface, if it is valid.
    pub(crate) fn offset_calculator(&self, ampere_gob: bool) -> Option<OffsetCalculator> {
        self.is_valid().then(|| {
            OffsetCalculator::new_with_order(
                // That of a linear surface may still be anything, and is aligned.
                self.width.min(MAX_COPY_BYTES as i32),
                self.height,
                self.stride,
                self.is_linear,
                self.gob_blocks_in_y,
                self.gob_blocks_in_z,
                self.bytes_per_pixel,
                ampere_gob,
            )
        })
    }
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

/// Urgency tier for [`DmaReadbackSyncPacer`] after a DMA copy targets a
/// buffer with prior guest readback history.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DmaReadbackUrgency {
    /// No DMA destination had guest readback history; do not sync.
    None,
    /// Destination had historical guest readback, but neither a recent fault
    /// nor a recent snapshot-served read within the frame window.
    Stale,
    /// Destination had a recent guest read (e.g. served cleanly via early
    /// readback snapshots without faulting).
    RecentRead,
    /// Destination had an active guest flush-wait fault within the frame window.
    UrgentFault,
}

/// Per-channel rate limiter for eager host sync creation after DMA copies
/// targeting buffers with prior guest readback.
///
/// Always arms `pending_readback_sync` so syncpoints and `wait_sync` flush
/// immediately on demand, firing immediately on `UrgentFault`, keeping
/// snapshot-served `RecentRead` readbacks responsive (`>= 250 us` or `>= 8`
/// copies), and relaxing stale readback buffers (`>= 2 ms` or `>= 32` copies).
struct DmaReadbackSyncPacer {
    last_instant: Option<std::time::Instant>,
    last_frame: u64,
    last_sync_number: u64,
    suppressed: u32,
}

impl DmaReadbackSyncPacer {
    const RECENT_READ_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_micros(250);
    const RECENT_READ_MAX_SUPPRESSED: u32 = 8;
    const STALE_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(2);
    const STALE_MAX_SUPPRESSED: u32 = 32;

    const fn new() -> Self {
        Self {
            last_instant: None,
            last_frame: u64::MAX,
            last_sync_number: u64::MAX,
            suppressed: 0,
        }
    }

    #[inline]
    fn classify(buf: &crate::memory::Buffer, cur_frame: u64) -> DmaReadbackUrgency {
        if !buf.had_guest_readback() {
            return DmaReadbackUrgency::None;
        }
        if buf.had_guest_flush_wait() && buf.had_recent_guest_fault(cur_frame, 4) {
            DmaReadbackUrgency::UrgentFault
        } else if buf.had_recent_guest_read(cur_frame, 4) {
            DmaReadbackUrgency::RecentRead
        } else {
            DmaReadbackUrgency::Stale
        }
    }

    #[inline]
    fn maybe_sync<R: Renderer + 'static>(
        &mut self,
        context: &GpuContext<R>,
        urgency: DmaReadbackUrgency,
    ) {
        if urgency == DmaReadbackUrgency::None {
            return;
        }
        context.set_pending_readback_sync();
        let cur_frame = context.frame_number();
        let cur_sync = context.sync_number();
        if cur_sync != self.last_sync_number && self.last_instant.is_some() {
            // An intervening sync (e.g. syncpoint / wait_sync / 3D pass)
            // already flushed earlier DMA work; start a fresh burst window.
            self.last_sync_number = cur_sync;
            self.suppressed = 0;
        }
        let (min_interval, max_suppressed) = match urgency {
            DmaReadbackUrgency::None => return,
            DmaReadbackUrgency::UrgentFault => (std::time::Duration::ZERO, 0),
            DmaReadbackUrgency::RecentRead => (
                Self::RECENT_READ_MIN_INTERVAL,
                Self::RECENT_READ_MAX_SUPPRESSED,
            ),
            DmaReadbackUrgency::Stale => (Self::STALE_MIN_INTERVAL, Self::STALE_MAX_SUPPRESSED),
        };
        let should_sync = urgency == DmaReadbackUrgency::UrgentFault
            || cur_frame != self.last_frame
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
    /// Where writes to guest memory are recorded.
    guest_writes: Arc<GuestWriteJournal>,
    /// Rate limiter for eager readback host syncs after 1D/2D DMA copies.
    readback_sync: DmaReadbackSyncPacer,
}

impl<R: Renderer + 'static> DmaClass<R> {
    /// Creates a new DMA engine class instance.
    pub fn new(context: Arc<GpuContext<R>>, channel: Arc<GpuChannel>) -> Self {
        Self {
            context,
            channel,
            state: DeviceState::new(),
            guest_writes: Arc::default(),
            readback_sync: DmaReadbackSyncPacer::new(),
        }
    }

    /// Records writes to guest memory in `guest_writes` from now on.
    pub fn share_guest_writes(&mut self, guest_writes: Arc<GuestWriteJournal>) {
        self.guest_writes = guest_writes;
    }

    /// Whether a `LaunchDma` argument has data to transfer, instead of only a
    /// flush or semaphore release to perform.
    #[inline]
    #[must_use]
    pub const fn has_data_transfer(argument: i32) -> bool {
        (argument & 0x3) != 0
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
    ///
    /// GPU-side copies are not recorded in the journal of guest writes: they, and
    /// the guest memory they mirror their result to, leave no buffer behind that
    /// would have to be uploaded.
    fn launch_dma_inner(
        &mut self,
        argument: i32,
        caches: Option<(&mut BufferCache, &mut TextureCache<R>)>,
    ) {
        self.dma_copy(argument, caches);
        if Self::has_data_transfer(argument) && (argument & (1 << 8)) != 0 {
            crate::memory::buffer::note_dma_write();
        }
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
            self.context.create_host_sync_if_needed(
                crate::engine::threed::semaphore_updater::syncpoint_sync_flags(),
            );
            self.context.renderer().update_counters();
            let resolved_gen = self.context.renderer().resolved_counter_generation();
            mm.flush_counter_writebacks_if_changed_with(resolved_gen, |gpu_va| {
                self.guest_writes.record_gpu_va(&mm, gpu_va, 16);
            });
            self.guest_writes
                .increment_syncpoint(self.context.synchronization(), syncpt_id);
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

        let released = if payload_is_64 {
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
            payload64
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
            u64::from(payload32)
        };
        self.guest_writes
            .record_semaphore_release(&mm, address, 16, released);
    }

    /// Performs the main DMA copy operation.
    fn dma_copy(
        &mut self,
        argument: i32,
        caches: Option<(&mut BufferCache, &mut TextureCache<R>)>,
    ) {
        // `LAUNCH_DMA_DATA_TRANSFER_TYPE` (bits 1:0): `0 = NONE` performs only
        // flush / semaphore release without re-executing a stale copy.
        if !Self::has_data_transfer(argument) {
            return;
        }

        let mm = match self.channel.memory_manager() {
            Some(mm) => mm,
            None => return,
        };

        if caches.is_none() {
            self.guest_writes.invalidate();
        }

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
        &mut self,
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
        if y_count == 0 {
            return;
        }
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
        let src_surface = CopySurface {
            is_linear: src_linear,
            stride: src_stride,
            width: src.width,
            height: src.height,
            gob_blocks_in_y: src_gob_y,
            gob_blocks_in_z: src_gob_z,
            bytes_per_pixel: src_bpp,
            x: src_region_x,
            y: src_region_y,
            layer: src_region_z,
            x_count,
            y_count,
        };
        let dst_surface = CopySurface {
            is_linear: dst_linear,
            stride: dst_stride,
            width: dst.width,
            height: dst.height,
            gob_blocks_in_y: dst_gob_y,
            gob_blocks_in_z: dst_gob_z,
            bytes_per_pixel: dst_bpp,
            x: dst_region_x,
            y: dst_region_y,
            layer: dst_region_z,
            x_count,
            y_count,
        };
        let (Some(mut src_calculator), Some(mut dst_calculator)) = (
            src_surface.offset_calculator(ampere_gob),
            dst_surface.offset_calculator(ampere_gob),
        ) else {
            tracing::warn!(
                target: "gpu",
                "ignored DMA copy from {src_gpu_va:#x} ({src_surface:?}) to {dst_gpu_va:#x} ({dst_surface:?})"
            );
            return;
        };
        src_calculator.set_z(src_region_z);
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

        let src_start_va = src_gpu_va.wrapping_add(src_base_offset as u64);
        let dst_start_va = dst_gpu_va.wrapping_add(dst_base_offset as u64);

        // Async GPU-side block-linear texture -> linear buffer readback fast
        // path (e.g. 1x1 auto-exposure / luminance readbacks to a CPU-readable
        // staging ring buffer): records a batched `vkCmdCopyImageToBuffer` into
        // `BufferCache` and marks the destination range GPU-modified so guest
        // CPU reads resolve lazily via `BufferSyncAction` / `external_flush`
        // without stalling the GPU pipeline with `one_time_submit` +
        // `vkWaitForFences`.
        //
        // Goes before the texture-to-texture path, which would create a linear texture
        // for each readback, to copy it a second time from there. If there is such a
        // texture already, it is the one to update though.
        //
        // The source may also be any other layer and level of a texture, as long as the
        // copy reads all of that.
        if !src_linear
            && dst_linear
            && is_identity_remap
            && src_region_x == 0
            && src_region_y == 0
            && x_count > 0
            && y_count > 0
            && dst_stride >= 0
        {
            if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                let whole_texture = if complete_source {
                    texture_cache
                        .find_texture_for_dma(
                            mm, src_gpu_va, src_bpp, src_stride, src.height, x_count, y_count,
                            false, src_gob_y, src_gob_z,
                        )
                        .filter(|source| source.height() == y_count)
                        .map(|source| (source, 0, 0))
                } else {
                    None
                };
                let source_slice = whole_texture.or_else(|| {
                    let surface = DmaSubrect {
                        surface_width: src.width.saturating_mul(src_bpp),
                        gob_blocks_in_y: src_gob_y,
                        gob_blocks_in_z: src_gob_z,
                        x: 0,
                        y: 0,
                        width: x_count.saturating_mul(src_bpp),
                        height: y_count,
                    };
                    find_whole_slice(
                        mm,
                        slice_start_va(src_gpu_va, &src_calculator),
                        &surface,
                        src_size as u64,
                        buffer_cache,
                        texture_cache,
                    )
                });
                if let Some((source, src_layer, src_level)) = source_slice {
                    if source.is_gpu_modified() && source.supports_direct_buffer_copy() {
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
                                                s.copy_to_buffer(
                                                    dst_range, src_layer, src_level, eff_stride,
                                                );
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
                                            if dst_buf.had_guest_readback() {
                                                let cur_frame = self.context.frame_number();
                                                let urgency = DmaReadbackSyncPacer::classify(
                                                    &dst_buf, cur_frame,
                                                );
                                                self.readback_sync
                                                    .maybe_sync(&self.context, urgency);
                                            }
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
                            source.prepare_host_copy_to(&target);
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

        let row_bytes = x_count.saturating_mul(src_bpp);

        // GPU-side partial / sub-rect block-linear texture-to-texture copy fast path:
        // handles `!complete_source || !complete_dest` (partial `src_region_x/y`,
        // `dst_region_x/y`, `x_count`, `y_count`, or mip/array slices on matching-format
        // compatible cached textures) via `Texture::copy_slice_region_to` without
        // stalling on CPU readback or invalidating the destination texture.
        if (!complete_source || !complete_dest)
            && !src_linear
            && !dst_linear
            && is_identity_remap
            && x_count > 0
            && y_count > 0
            && src_size > 0
            && dst_size > 0
        {
            if let Some((ref mut buffer_cache, ref mut texture_cache)) = caches {
                let src_rect = DmaSubrect {
                    surface_width: src.width.saturating_mul(src_bpp),
                    gob_blocks_in_y: src_gob_y,
                    gob_blocks_in_z: src_gob_z,
                    x: src_region_x.saturating_mul(src_bpp),
                    y: src_region_y,
                    width: row_bytes,
                    height: y_count,
                };
                let dst_rect = DmaSubrect {
                    surface_width: dst.width.saturating_mul(dst_bpp),
                    gob_blocks_in_y: dst_gob_y,
                    gob_blocks_in_z: dst_gob_z,
                    x: dst_region_x.saturating_mul(dst_bpp),
                    y: dst_region_y,
                    width: row_bytes,
                    height: y_count,
                };
                let src_slice_va = slice_start_va(src_gpu_va, &src_calculator);
                let dst_slice_va = slice_start_va(dst_gpu_va, &dst_calculator);
                if let (
                    Some((source, src_layer, src_level)),
                    Some((target, dst_layer, dst_level)),
                ) = (
                    texture_cache.find_texture_for_dma_subrect(mm, src_slice_va, &src_rect),
                    texture_cache.find_texture_for_dma_subrect(mm, dst_slice_va, &dst_rect),
                ) {
                    let s_fmt = source.info().format_info;
                    let d_fmt = target.info().format_info;
                    let tex_bpp = i32::from(s_fmt.bytes_per_pixel).max(1);
                    let dst_in_buffer = target.range().ranges().iter().any(|sub| {
                        sub.address() != PTE_UNMAPPED
                            && buffer_cache.is_range_modified(sub.address(), sub.size())
                    });
                    if !Arc::ptr_eq(&source.storage_texture(), &target.storage_texture())
                        && s_fmt.format == d_fmt.format
                        && src_rect.x % tex_bpp == 0
                        && dst_rect.x % tex_bpp == 0
                        && row_bytes % tex_bpp == 0
                        && target.is_restorable()
                        && !dst_in_buffer
                        && is_only_newer_copy(
                            mm,
                            &source,
                            src_slice_va,
                            (src_start_va, src_size as u64),
                            buffer_cache,
                            texture_cache,
                        )
                        && is_only_newer_copy(
                            mm,
                            &target,
                            dst_slice_va,
                            (dst_start_va, dst_size as u64),
                            buffer_cache,
                            texture_cache,
                        )
                    {
                        source.synchronize_memory();
                        target.synchronize_memory();
                        let src_tex_rect = Rectangle::new(
                            src_rect.x / tex_bpp,
                            src_rect.y,
                            row_bytes / tex_bpp,
                            y_count,
                        );
                        let dst_tex_rect = Rectangle::new(
                            dst_rect.x / tex_bpp,
                            dst_rect.y,
                            row_bytes / tex_bpp,
                            y_count,
                        );
                        if source.copy_slice_region_to(
                            &target,
                            src_layer,
                            src_level,
                            src_tex_rect,
                            dst_layer,
                            dst_level,
                            dst_tex_rect,
                        ) {
                            invalidate_gpu_va_buffers(
                                mm,
                                dst_start_va,
                                dst_size as u64,
                                buffer_cache,
                                texture_cache,
                                &self.guest_writes,
                            );
                            target.signal_modified();
                            let storage = target.storage_texture();
                            if storage.cache_node().is_none() {
                                texture_cache.lift(&storage);
                            }
                            return;
                        }
                    }
                }
            }
        }

        // The texture level that the copy fills. Its data only has to be uploaded.
        // Linear rows may have any amount of padding, as they are read one by one.
        let is_readable_source = complete_source
            || (src_linear && x_count > 0 && y_count > 0 && src_stride >= row_bytes);
        let upload = match &caches {
            Some((_, texture_cache))
                if is_readable_source
                    && complete_dest
                    && (!dst_linear || src_linear)
                    && is_identity_remap =>
            {
                texture_cache
                    .find_texture_for_dma_upload(
                        mm, dst_gpu_va, dst_bpp, dst_stride, dst.height, x_count, y_count,
                        dst_linear, dst_gob_y, dst_gob_z,
                    )
                    // Unlike this engine, the layout converter shrinks blocks that are
                    // taller than the picture.
                    .filter(|_| {
                        src_linear
                            || get_mip_gob_block_sizes(y_count, 1, 1, src_gob_y, src_gob_z, 0).0
                                == src_gob_y
                    })
            }
            _ => None,
        };

        // GPU-side linear buffer -> block-linear texture copy (whole level or
        // array/cubemap layer slice). The data is in a host buffer already, and
        // reading it back just to upload it would stall the GPU.
        if src_linear
            && !dst_linear
            && is_identity_remap
            && x_count > 0
            && y_count > 0
            && src_stride >= row_bytes
        {
            if let Some((ref mut buffer_cache, ref mut texture_cache)) = caches {
                if let Some((target, level)) = &upload {
                    if copy_modified_buffer_to_texture(
                        mm,
                        src_start_va,
                        src_size as u64,
                        src_stride,
                        target,
                        0,
                        *level,
                        buffer_cache,
                        texture_cache,
                    ) {
                        return;
                    }
                } else if dst_region_x == 0 && dst_region_y == 0 && src_size > 0 && dst_size > 0 {
                    let src_pa = mm.translate(src_start_va);
                    if src_pa != PTE_UNMAPPED
                        && buffer_cache.is_range_modified(src_pa, src_size as u64)
                    {
                        let dst_surface = DmaSubrect {
                            surface_width: dst.width.saturating_mul(dst_bpp),
                            gob_blocks_in_y: dst_gob_y,
                            gob_blocks_in_z: dst_gob_z,
                            x: 0,
                            y: 0,
                            width: row_bytes,
                            height: y_count,
                        };
                        let dst_slice_va = slice_start_va(dst_gpu_va, &dst_calculator);
                        if let Some((target, dst_layer, dst_level)) = find_whole_slice(
                            mm,
                            dst_slice_va,
                            &dst_surface,
                            dst_size as u64,
                            buffer_cache,
                            texture_cache,
                        ) {
                            let dst_in_buffer = target.range().ranges().iter().any(|sub| {
                                sub.address() != PTE_UNMAPPED
                                    && buffer_cache.is_range_modified(sub.address(), sub.size())
                            });
                            if target.is_restorable()
                                && !target.has_deferred_copies()
                                && !dst_in_buffer
                                && copy_modified_buffer_to_texture(
                                    mm,
                                    src_start_va,
                                    src_size as u64,
                                    src_stride,
                                    &target,
                                    dst_layer,
                                    dst_level,
                                    buffer_cache,
                                    texture_cache,
                                )
                            {
                                invalidate_gpu_va_buffers(
                                    mm,
                                    dst_start_va,
                                    dst_size as u64,
                                    buffer_cache,
                                    texture_cache,
                                    &self.guest_writes,
                                );
                                let storage = target.storage_texture();
                                if storage.cache_node().is_none() {
                                    texture_cache.lift(&storage);
                                }
                                return;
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

        // Direct texture SetData fast path (C# DmaClass.cs:340-399).
        let src_len = src_size as usize;
        let tightly_packed_linear = upload.as_ref().is_some_and(|(target, level)| {
            let t_info = target.info();
            let (_, _, blocks_x, blocks_y) = level_size(&t_info, *level);
            let target_row_bytes = blocks_x * i32::from(t_info.format_info.bytes_per_pixel);
            src_linear
                && target_row_bytes % layout_converter::HOST_STRIDE_ALIGNMENT == 0
                && src_stride == target_row_bytes
                && row_bytes == target_row_bytes
                && y_count == blocks_y
                && src_len == (target_row_bytes * blocks_y) as usize
        });
        // The bytes alone tell what such a texture will hold, so there is no need to
        // upload, or even to copy the same ones again.
        let whole_target = upload
            .as_ref()
            .map(|(target, _)| target)
            .filter(|target| tightly_packed_linear && has_single_level_and_layer(&target.info()));

        // Zero-copy linear DRAM backing upload for tightly packed single-level
        // textures: reads directly from guest backing without copying through
        // `DMA_SRC_SCRATCH` when `[src_start_va, src_start_va + src_len)` is
        // physically contiguous.
        let mut is_repeated: Option<bool> = None;
        if let Some((target, _)) = upload
            .as_ref()
            .filter(|(t, _)| tightly_packed_linear && t.info().levels == 1 && caches.is_some())
        {
            let mut zero_copy_done = false;
            let mut repeated = false;
            let backed = mm.with_backing_slice(src_start_va, src_len, |words| {
                if let Some(wt) = whole_target {
                    if wt.is_repeated_upload(crate::memory::buffer::sample_words_128(words), || {
                        crate::memory::buffer::hash_words_128(words)
                    }) {
                        repeated = true;
                        return;
                    }
                    // When the predictor wants a content hash recorded via
                    // `note_whole_upload`, fall back to the immutable
                    // `DMA_SRC_SCRATCH` snapshot so the recorded hash and the
                    // uploaded bytes are guaranteed to come from the exact same
                    // snapshot even under concurrent guest CPU writes.
                    if wt.wants_whole_upload_hash() {
                        return;
                    }
                }
                prepare_upload(target);
                // SAFETY: `words` is a committed linear DRAM backing slice of
                // `std::mem::size_of_val(words)` bytes whose byte layout
                // matches `[u8]`, and guest DMA source memory is read-only
                // until `release_semaphore` runs after `dma_copy`.
                let backing_bytes = unsafe {
                    std::slice::from_raw_parts(
                        words.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(words),
                    )
                };
                if target.set_data_linear_slice(backing_bytes) {
                    target.signal_modified();
                    zero_copy_done = true;
                }
            });
            if backed.is_some() {
                if repeated {
                    return;
                }
                if zero_copy_done {
                    if let Some(t0) = dma_diag_t0 {
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        if ms > 2.0 {
                            static DMA_SD_ZC_CNT: std::sync::atomic::AtomicU32 =
                                std::sync::atomic::AtomicU32::new(0);
                            if DMA_SD_ZC_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16
                            {
                                eprintln!(
                                    "[diag-dma2d] path=set_data_zc slow={ms:.1}ms fl_src=({fl_src_buf_ms:.1}b,{fl_src_tex_ms:.1}t) src={src_gpu_va:#x}(lin={src_linear},{}x{},r={src_region_x},{src_region_y},{src_region_z},gy={src_gob_y},gz={src_gob_z}) dst={dst_gpu_va:#x}(lin={dst_linear},{}x{},r={dst_region_x},{dst_region_y},{dst_region_z},gy={dst_gob_y},gz={dst_gob_z}) cnt=({x_count}x{y_count}) bpp=({src_bpp},{dst_bpp}) src_sz={src_size} dst_sz={dst_size}",
                                    src.width, src.height, dst.width, dst.height,
                                );
                            }
                        }
                    }
                    return;
                }
                is_repeated = Some(false);
            }
        }

        // Zero-copy linear-backing subrect upload: when uploading a partial
        // linear subrect into a restorable block-linear texture, extract ONLY
        // `row_bytes * y_count` directly from contiguous linear DRAM backing
        // without copying all `src_len` (including stride padding) into
        // `DMA_SRC_SCRATCH`.
        let written_bytes = (x_count.max(0) as usize)
            .saturating_mul(dst_bpp as usize)
            .saturating_mul(y_count.max(0) as usize);
        // Otherwise, the bytes in between have to be kept.
        let writes_whole_texels = if is_identity_remap {
            matches!(src_bpp, 1 | 2 | 3 | 4 | 8 | 12 | 16)
        } else {
            writes_all_components(state, src_components, dst_components)
        };
        let mut narrow_dst_range: Option<(u64, i32, usize, bool)> = None;
        if upload.is_none()
            && src_linear
            && !dst_linear
            && !complete_dest
            && is_identity_remap
            && writes_whole_texels
            && x_count > 0
            && y_count > 0
            && src_stride >= row_bytes
            && (src_start_va & 7) == 0
            && src_len > 0
        {
            if let Some((ref mut buffer_cache, ref mut texture_cache)) = caches {
                let rect = DmaSubrect {
                    surface_width: dst.width.saturating_mul(dst_bpp),
                    gob_blocks_in_y: dst_gob_y,
                    gob_blocks_in_z: dst_gob_z,
                    x: dst_region_x.saturating_mul(dst_bpp),
                    y: dst_region_y,
                    width: row_bytes,
                    height: y_count,
                };
                let dst_slice_va = slice_start_va(dst_gpu_va, &dst_calculator);
                if let Some((target, layer, level)) =
                    texture_cache.find_texture_for_dma_subrect(mm, dst_slice_va, &rect)
                {
                    if target.is_restorable() {
                        let (sub_va, _, sub_len, _) = *narrow_dst_range.get_or_insert_with(|| {
                            compute_narrow_dst_range(
                                dst_start_va,
                                dst_base_offset,
                                dst_size,
                                dst_linear,
                                complete_dest,
                                is_identity_remap,
                                writes_whole_texels,
                                written_bytes,
                                dst_region_x,
                                dst_region_y,
                                x_count,
                                y_count,
                                &dst_calculator,
                            )
                        });
                        if upload_subrect_from_backing(
                            mm,
                            src_start_va,
                            src_len,
                            src_stride,
                            &target,
                            layer,
                            level,
                            dst_slice_va,
                            &rect,
                            (sub_va, sub_len as u64),
                            buffer_cache,
                            texture_cache,
                        ) {
                            invalidate_gpu_va_buffers(
                                mm,
                                sub_va,
                                sub_len as u64,
                                buffer_cache,
                                texture_cache,
                                &self.guest_writes,
                            );
                            target.signal_modified();
                            let storage = target.storage_texture();
                            if storage.cache_node().is_none() {
                                texture_cache.lift(&storage);
                            }
                            return;
                        }
                    }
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
        let mut src_scratch = DmaScratch::take(&DMA_SRC_SCRATCH, src_len);
        mm.read_bytes_into(
            src_start_va,
            src_scratch.as_mut_slice(src_len),
            caches.is_none(),
        );
        let src_span = src_scratch.as_slice(src_len);

        if let Some((target, level)) = &upload {
            let t_info = target.info();
            // The guest may have written to its memory after the look at it, so
            // only the copy tells what is uploaded.
            let content = || crate::memory::buffer::hash_bytes_128(src_span);
            if let Some(target) = whole_target.filter(|_| is_repeated.is_none()) {
                let sample = crate::memory::buffer::sample_bytes_128(src_span);
                if target.is_repeated_upload(sample, content) {
                    return;
                }
            }
            let content = whole_target
                .filter(|target| target.wants_whole_upload_hash())
                .map(|_| content());
            prepare_upload(target);
            let uploaded = if tightly_packed_linear && t_info.levels == 1 {
                target.set_data_linear_slice(src_span)
            } else {
                let data = if src_linear {
                    let (level_width, level_height, _, _) = level_size(&t_info, *level);
                    layout_converter::convert_linear_strided_to_linear(
                        level_width,
                        level_height,
                        i32::from(t_info.format_info.block_width),
                        i32::from(t_info.format_info.block_height),
                        row_bytes,
                        src_stride,
                        i32::from(t_info.format_info.bytes_per_pixel),
                        src_span,
                    )
                } else {
                    // The width of the source includes the padding up to the next GOB,
                    // which the host texture does not have.
                    let size_info = SizeInfo::new_linear(src_size);
                    layout_converter::convert_block_linear_to_linear_multilevel_with_order(
                        x_count,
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
                    )
                };
                if t_info.levels == 1 {
                    target.set_data_linear(data)
                } else {
                    target.set_data_linear_level(data, *level)
                }
            };
            if uploaded {
                target.signal_modified();
                if let Some(content) = content {
                    target.note_whole_upload(content);
                }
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
            if uploaded {
                return;
            }
        }

        if complete_source && complete_dest && (!dst_linear || src_linear) && is_identity_remap {
            // Check if layouts match for direct copy.
            if src_calculator.layout_matches(&dst_calculator) {
                if let Some((_, ref texture_cache)) = caches {
                    let range = translate_range(mm, dst_start_va, src_size as u64);
                    flush_partial_textures(&range, texture_cache);
                }
                mm.write(dst_start_va, src_span);
                drop(src_scratch);
                if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                    invalidate_gpu_va_caches(
                        mm,
                        dst_start_va,
                        src_size as u64,
                        buffer_cache,
                        texture_cache,
                        &self.guest_writes,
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
                if let Some((_, ref texture_cache)) = caches {
                    let range = translate_range(mm, dst_start_va, dst_size as u64);
                    flush_partial_textures(&range, texture_cache);
                }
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
                        &self.guest_writes,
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
        // overwritten. Copies of whole surfaces without any padding do not even need that.
        let (sub_dst_start_va, sub_dst_base_offset, sub_dst_len, skip_dst_readback) =
            narrow_dst_range.unwrap_or_else(|| {
                compute_narrow_dst_range(
                    dst_start_va,
                    dst_base_offset,
                    dst_size,
                    dst_linear,
                    complete_dest,
                    is_identity_remap,
                    writes_whole_texels,
                    written_bytes,
                    dst_region_x,
                    dst_region_y,
                    x_count,
                    y_count,
                    &dst_calculator,
                )
            });

        // Upload only the texels that the copy replaces, if a texture has the destination.
        // Invalidating it instead would load all of it from guest memory again, after
        // reading back what the GPU drew around them.
        let updated_target = match &caches {
            Some((buffer_cache, texture_cache))
                if src_linear
                    && !dst_linear
                    && !complete_dest
                    && is_identity_remap
                    && writes_whole_texels
                    && x_count > 0
                    && y_count > 0
                    && src_stride >= row_bytes =>
            {
                let rect = DmaSubrect {
                    surface_width: dst.width.saturating_mul(dst_bpp),
                    gob_blocks_in_y: dst_gob_y,
                    gob_blocks_in_z: dst_gob_z,
                    x: dst_region_x.saturating_mul(dst_bpp),
                    y: dst_region_y,
                    width: row_bytes,
                    height: y_count,
                };
                upload_subrect(
                    mm,
                    slice_start_va(dst_gpu_va, &dst_calculator),
                    &rect,
                    (sub_dst_start_va, sub_dst_len as u64),
                    src_span,
                    src_stride,
                    buffer_cache,
                    texture_cache,
                )
            }
            _ => None,
        };

        // All of the data is in the texture then, as after the upload of a whole level above,
        // and guest memory gets it with the next access or flush. The rows only have to be
        // written there right away if the texture cannot be flushed.
        if let (Some((target, _)), Some((buffer_cache, texture_cache))) = (
            updated_target
                .as_ref()
                .filter(|(target, _)| target.is_restorable()),
            &mut caches,
        ) {
            invalidate_gpu_va_buffers(
                mm,
                sub_dst_start_va,
                sub_dst_len as u64,
                buffer_cache,
                texture_cache,
                &self.guest_writes,
            );
            target.signal_modified();
            // Textures that only a pool refers to are not evicted once they are modified, so
            // have the deletion cache own this one too, which flushes it before that.
            let storage = target.storage_texture();
            if storage.cache_node().is_none() {
                texture_cache.lift(&storage);
            }
            return;
        }

        // Flush GPU-modified destination before partial read-modify-write. There is
        // nothing to flush for a texture that was updated above: it still has what the
        // GPU drew around the rectangle, and guest memory gets that with the next flush.
        // When `complete_dest` overwrites the entire logical `[0..dst.width,
        // 0..dst.height]` 2D surface (with `skip_dst_readback == false` solely
        // due to dead GOB padding rows past `dst.height`), skip flushing
        // GPU-modified textures completely enclosed inside `[sub_dst_start_va,
        // sub_dst_start_va + sub_dst_len)` — e.g. transient depth/render
        // targets being recycled by a new full-surface DMA upload — while
        // still flushing any larger texture that partially overlaps. Buffers do
        // not have to be read back either, only what the GPU wrote elsewhere in
        // them is still needed.
        let full_surface_overwrite = complete_dest
            && is_identity_remap
            && writes_whole_texels
            && !dst_linear
            && dst.depth <= 1
            && dst_region_x == 0
            && dst_region_y == 0
            && dst_region_z == 0
            && x_count == dst.width
            && y_count == dst.height;
        let mut fl_dst_buf_ms = 0.0f64;
        let mut fl_dst_tex_ms = 0.0f64;
        if let Some((buffer_cache, texture_cache)) =
            caches.as_ref().filter(|_| updated_target.is_none())
        {
            let (b_ms, t_ms) = if skip_dst_readback || full_surface_overwrite {
                discard_overwritten_caches_timed(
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

        if updated_target.is_some() {
            // The texture must not count as changed by the guest, as it would be loaded
            // from guest memory again.
            mm.write_untracked(sub_dst_start_va, dst_span);
        } else {
            mm.write(sub_dst_start_va, dst_span);
        }
        drop(dst_scratch);
        drop(src_scratch);
        if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
            if let Some((target, was_gpu_modified)) = updated_target {
                invalidate_gpu_va_buffers(
                    mm,
                    sub_dst_start_va,
                    sub_dst_len as u64,
                    buffer_cache,
                    texture_cache,
                    &self.guest_writes,
                );
                if was_gpu_modified {
                    target.signal_modified();
                } else {
                    // Guest memory was just written via `mm.write_untracked` with the
                    // exact same bytes uploaded to the host image, so host and guest
                    // remain coherent. Calling `signal_modified()` here would mark
                    // clean sampled textures as GPU-modified and pin them in VRAM
                    // forever (since `FOR_SAMPLER` textures have no deletion-cache node).
                    target.note_coherent_subrect_upload();
                }
            } else {
                invalidate_gpu_va_caches(
                    mm,
                    sub_dst_start_va,
                    sub_dst_len as u64,
                    buffer_cache,
                    texture_cache,
                    &self.guest_writes,
                );
            }
        }
    }

    /// Performs a 1D (buffer-to-buffer) DMA copy.
    fn dma_copy_1d(
        &mut self,
        mm: &crate::memory::MemoryManager,
        src_gpu_va: u64,
        dst_gpu_va: u64,
        size: u64,
        remap: bool,
        mut caches: Option<(&mut BufferCache, &mut TextureCache<R>)>,
    ) {
        let state = self.state.state();

        let is_clear = remap
            && state.set_remap_components_dst_x() == SetRemapComponentsDst::ConstA
            && state.set_remap_components_dst_y() == SetRemapComponentsDst::ConstA
            && state.set_remap_components_dst_z() == SetRemapComponentsDst::ConstA
            && state.set_remap_components_dst_w() == SetRemapComponentsDst::ConstA
            && state.set_remap_components_num_src_components()
                == SetRemapComponentsNumComponents::One
            && state.set_remap_components_num_dst_components()
                == SetRemapComponentsNumComponents::One
            && state.set_remap_components_component_size() == SetRemapComponentsComponentSize::Four;
        let written_bytes = if is_clear { size * 4 } else { size };
        if written_bytes > MAX_COPY_BYTES {
            tracing::warn!(
                target: "gpu",
                "ignored DMA copy of {written_bytes:#x} bytes from {src_gpu_va:#x} to {dst_gpu_va:#x}"
            );
            return;
        }

        if is_clear {
            // Fast path for clears: fill destination with constant A.
            let t0 = ryujinx_common::performance_counter::perf_prof::enabled()
                .then(std::time::Instant::now);
            let fill_value = state.set_remap_const_a;
            if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                let dst_range = translate_range(mm, dst_gpu_va, written_bytes);
                flush_partial_textures(&dst_range, texture_cache);
                buffer_cache.clear_buffer_gpu_va(mm, dst_gpu_va, written_bytes, fill_value);
                texture_cache.invalidate_sparse_va_range(dst_gpu_va, written_bytes);
                invalidate_texture_range(&dst_range, texture_cache);
            } else {
                let fill_bytes = fill_value.to_ne_bytes();
                let mut buf = vec![0u8; written_bytes as usize];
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
                    // The first and last GOB are read whole.
                    let gob_start = src_gpu_va & !0x1ff;
                    let gob_end = src_gpu_va.saturating_add(size).saturating_add(0x1ff) & !0x1ff;
                    flush_gpu_va_caches(
                        mm,
                        gob_start,
                        gob_end - gob_start,
                        buffer_cache,
                        texture_cache,
                    );
                    flush_partial_textures(&translate_range(mm, dst_gpu_va, size), texture_cache);
                }
                copy_gob_block_linear_to_linear(
                    mm,
                    src_gpu_va,
                    dst_gpu_va,
                    size,
                    ampere_gob,
                    caches.is_none(),
                );
                if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                    invalidate_gpu_va_caches(
                        mm,
                        dst_gpu_va,
                        size,
                        buffer_cache,
                        texture_cache,
                        &self.guest_writes,
                    );
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_dma_1d_gob(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            } else if src_is_pitch && !dst_is_pitch {
                let t0 = ryujinx_common::performance_counter::perf_prof::enabled()
                    .then(std::time::Instant::now);
                // The first and last GOB are written whole.
                let dst_end = dst_gpu_va.saturating_add(size);
                let gob_start = dst_gpu_va & !0x1ff;
                let gob_end = dst_end.saturating_add(0x1ff) & !0x1ff;
                if let Some((ref buffer_cache, ref texture_cache)) = caches {
                    flush_gpu_va_caches(mm, src_gpu_va, size, buffer_cache, texture_cache);
                    let gobs = translate_range(mm, gob_start, gob_end - gob_start);
                    flush_partial_textures(&gobs, texture_cache);
                    // What is around the copy is read from guest memory.
                    if gob_start != dst_gpu_va {
                        flush_gpu_va_caches(mm, gob_start, 0x200, buffer_cache, texture_cache);
                    }
                    if gob_end != dst_end {
                        let last_gob = gob_end - 0x200;
                        flush_gpu_va_caches(mm, last_gob, 0x200, buffer_cache, texture_cache);
                    }
                }
                copy_gob_linear_to_block_linear(
                    mm,
                    src_gpu_va,
                    dst_gpu_va,
                    size,
                    ampere_gob,
                    caches.is_none(),
                );
                if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                    invalidate_gpu_va_caches(
                        mm,
                        gob_start,
                        gob_end - gob_start,
                        buffer_cache,
                        texture_cache,
                        &self.guest_writes,
                    );
                }
                if let Some(t) = t0 {
                    ryujinx_common::performance_counter::perf_prof::record_dma_1d_gob(
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
            } else if let Some((ref mut buffer_cache, ref texture_cache)) = caches {
                let t0 = ryujinx_common::performance_counter::perf_prof::enabled()
                    .then(std::time::Instant::now);
                let src_range = translate_range(mm, src_gpu_va, size);
                let dst_range = translate_range(mm, dst_gpu_va, size);
                flush_texture_range(&src_range, texture_cache);
                flush_partial_textures(&dst_range, texture_cache);
                let cur_frame = self.context.frame_number();
                let dst_urgency = if src_gpu_va != 0 && dst_gpu_va != 0 {
                    copy_buffer_ranges(buffer_cache, &src_range, &dst_range, cur_frame)
                } else {
                    DmaReadbackUrgency::None
                };
                texture_cache.invalidate_sparse_va_range(dst_gpu_va, size);
                invalidate_texture_range(&dst_range, texture_cache);
                if dst_urgency != DmaReadbackUrgency::None {
                    self.readback_sync.maybe_sync(&self.context, dst_urgency);
                }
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

/// Translates a GPU VA range, walking the page table only if it leaves the page.
fn translate_range(mm: &crate::memory::MemoryManager, gpu_va: u64, size: u64) -> MultiRange {
    if size != 0 && (gpu_va ^ gpu_va.wrapping_add(size - 1)) < 0x1000 {
        MultiRange::single(mm.translate(gpu_va), size)
    } else {
        mm.get_physical_regions(gpu_va, size)
    }
}

/// GPU-side copy between buffers at already translated ranges, otherwise the same
/// as [`BufferCache::copy_buffer_gpu_va`].
///
/// Returns the highest [`DmaReadbackUrgency`] across destination buffers
/// written by a GPU-modified copy (`None` if no destination has guest readback
/// history).
fn copy_buffer_ranges(
    buffer_cache: &mut BufferCache,
    src: &MultiRange,
    dst: &MultiRange,
    cur_frame: u64,
) -> DmaReadbackUrgency {
    // All buffers have to exist before copying, as creating one can replace those
    // that it overlaps.
    for range in [src, dst] {
        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            if sub.address() == PTE_UNMAPPED {
                continue;
            }
            if range.count() == 1 {
                buffer_cache.create_buffer(sub.address(), sub.size(), BufferStage::Copy);
            } else {
                buffer_cache.create_buffer_with_alignment(
                    sub.address(),
                    sub.size(),
                    BufferStage::Copy,
                    SPARSE_BUFFER_ALIGNMENT_SIZE,
                );
            }
        }
    }

    let mut max_urgency = DmaReadbackUrgency::None;
    let (mut src_index, mut src_offset) = (0, 0);
    let (mut dst_index, mut dst_offset) = (0, 0);
    while src_index < src.count() && dst_index < dst.count() {
        let src_sub = src.get_sub_range(src_index);
        let dst_sub = dst.get_sub_range(dst_index);
        let size = (src_sub.size() - src_offset).min(dst_sub.size() - dst_offset);
        if src_sub.address() != PTE_UNMAPPED && dst_sub.address() != PTE_UNMAPPED {
            let dst_addr = dst_sub.address() + dst_offset;
            buffer_cache.copy_buffer(src_sub.address() + src_offset, dst_addr, size);
            if max_urgency < DmaReadbackUrgency::UrgentFault && size != 0 {
                if let Some(b) = buffer_cache
                    .find_buffer_arc(dst_addr, size)
                    .filter(|b| b.had_guest_readback() && b.is_modified(dst_addr, size))
                {
                    max_urgency = max_urgency.max(DmaReadbackSyncPacer::classify(&b, cur_frame));
                }
            }
        }

        src_offset += size;
        if src_offset == src_sub.size() {
            src_index += 1;
            src_offset = 0;
        }
        dst_offset += size;
        if dst_offset == dst_sub.size() {
            dst_index += 1;
            dst_offset = 0;
        }
    }
    max_urgency
}

/// GPU-side copy of linear data at a GPU VA to `(layer, level)` of `target`, if the
/// data is in a host buffer that the GPU wrote to. Returns whether it was copied.
#[allow(clippy::too_many_arguments)]
fn copy_modified_buffer_to_texture<R: Renderer + 'static>(
    mm: &crate::memory::MemoryManager,
    src_va: u64,
    size: u64,
    stride: i32,
    target: &Texture<R>,
    layer: i32,
    level: i32,
    buffer_cache: &mut BufferCache,
    texture_cache: &TextureCache<R>,
) -> bool {
    let bytes_per_pixel = i32::from(target.info().format_info.bytes_per_pixel).max(1);
    if size == 0 || stride % bytes_per_pixel != 0 || !target.supports_copy_from_buffer() {
        return false;
    }
    let range = translate_range(mm, src_va, size);
    if range.count() != 1 {
        return false;
    }
    let address = range.get_sub_range(0).address();
    // Guest memory has the latest data if the GPU did not write to the buffer, and a
    // texture could have even newer data than that.
    if address == PTE_UNMAPPED
        || !buffer_cache.is_range_modified(address, size)
        || texture_cache.has_overlap_range(address, size)
    {
        return false;
    }
    let Some((_, _, src)) = buffer_cache.prepare_copy_dst_buffer_gpu_va(mm, src_va, size) else {
        return false;
    };
    if src.offset % bytes_per_pixel != 0 {
        return false;
    }
    prepare_upload(target);
    target.copy_from_buffer(src, layer, level, stride);
    target.signal_modified();
    true
}

/// Computes the narrowed destination byte span `[sub_va, sub_va + sub_len)` for
/// partial block-linear writes and whether the entire narrowed span is overwritten.
#[allow(clippy::too_many_arguments)]
fn compute_narrow_dst_range(
    dst_start_va: u64,
    dst_base_offset: i32,
    dst_size: i32,
    dst_linear: bool,
    complete_dest: bool,
    is_identity_remap: bool,
    writes_whole_texels: bool,
    written_bytes: usize,
    dst_region_x: i32,
    dst_region_y: i32,
    x_count: i32,
    y_count: i32,
    dst_calculator: &OffsetCalculator,
) -> (u64, i32, usize, bool) {
    let mut sub_dst_start_va = dst_start_va;
    let mut sub_dst_base_offset = dst_base_offset;
    let mut sub_dst_len = dst_size as usize;
    let mut skip_dst_readback = !dst_linear
        && complete_dest
        && is_identity_remap
        && writes_whole_texels
        && written_bytes > 0
        && written_bytes == sub_dst_len;
    if !skip_dst_readback && !dst_linear && written_bytes > 0 && dst_size > 16_384 {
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
            skip_dst_readback = writes_whole_texels && written_bytes == sub_dst_len;
        }
    }
    (
        sub_dst_start_va,
        sub_dst_base_offset,
        sub_dst_len,
        skip_dst_readback,
    )
}

/// Appends `[byte_start..byte_start + len)` from relaxed `AtomicU64` linear
/// guest DRAM backing words into `out`.
#[inline]
fn append_bytes_from_atomic_words(
    out: &mut Vec<u8>,
    words: &[std::sync::atomic::AtomicU64],
    byte_start: usize,
    len: usize,
) -> bool {
    let Some(byte_end) = byte_start.checked_add(len) else {
        return false;
    };
    if byte_end > words.len().saturating_mul(8) {
        return false;
    }
    let mut cur = byte_start;
    let lead = cur & 7;
    if lead != 0 {
        let take = (8 - lead).min(byte_end - cur);
        let w = words[cur >> 3]
            .load(std::sync::atomic::Ordering::Relaxed)
            .to_ne_bytes();
        out.extend_from_slice(&w[lead..lead + take]);
        cur += take;
    }
    let full_end = byte_end & !7;
    while cur < full_end {
        let w = words[cur >> 3]
            .load(std::sync::atomic::Ordering::Relaxed)
            .to_ne_bytes();
        out.extend_from_slice(&w);
        cur += 8;
    }
    if cur < byte_end {
        let rem = byte_end - cur;
        let w = words[cur >> 3]
            .load(std::sync::atomic::Ordering::Relaxed)
            .to_ne_bytes();
        out.extend_from_slice(&w[..rem]);
    }
    true
}

/// Zero-copy backing counterpart of [`upload_subrect`] for restorable targets:
/// extracts only `rect.width * rect.height` bytes straight from linear DRAM
/// backing via `MemoryManager::with_backing_slice`, skipping `DMA_SRC_SCRATCH`.
#[allow(clippy::too_many_arguments)]
fn upload_subrect_from_backing<R: Renderer>(
    mm: &crate::memory::MemoryManager,
    src_start_va: u64,
    src_len: usize,
    stride: i32,
    target: &Arc<Texture<R>>,
    layer: i32,
    level: i32,
    slice_va: u64,
    rect: &DmaSubrect,
    written: (u64, u64),
    buffer_cache: &BufferCache,
    texture_cache: &TextureCache<R>,
) -> bool {
    let bytes_per_pixel = i32::from(target.info().format_info.bytes_per_pixel).max(1);
    let is_in_buffer = target.range().ranges().iter().any(|sub| {
        sub.address() != PTE_UNMAPPED && buffer_cache.is_range_modified(sub.address(), sub.size())
    });
    if rect.x % bytes_per_pixel != 0
        || rect.width % bytes_per_pixel != 0
        || is_in_buffer
        || !is_only_newer_copy(mm, target, slice_va, written, buffer_cache, texture_cache)
    {
        return false;
    }

    let row_bytes = rect.width as usize;
    let rows = rect.height as usize;
    let stride_u = stride as usize;
    // Rounding `src_len` up to 8 bytes when `(src_start_va & 7) == 0` never
    // crosses a 4 KiB page boundary because `4096 % 8 == 0`.
    let backing_len = align_up(src_len, 8);
    let Some(data) = mm
        .with_backing_slice(src_start_va, backing_len, |words| {
            let mut data = Vec::with_capacity(row_bytes.saturating_mul(rows));
            for y in 0..rows {
                let row_off = y.saturating_mul(stride_u);
                if row_off.saturating_add(row_bytes) > src_len
                    || !append_bytes_from_atomic_words(&mut data, words, row_off, row_bytes)
                {
                    return None;
                }
            }
            Some(data)
        })
        .flatten()
    else {
        return false;
    };

    target.synchronize_memory();
    let region = Rectangle::new(
        rect.x / bytes_per_pixel,
        rect.y,
        rect.width / bytes_per_pixel,
        rect.height,
    );
    target.set_data_linear_region(data, layer, level, region)
}

/// GPU VA of the first texel of the slice that `calculator` is set to.
fn slice_start_va(gpu_va: u64, calculator: &OffsetCalculator) -> u64 {
    let mut calculator = calculator.clone();
    calculator.set_y(0);
    gpu_va.wrapping_add(calculator.get_offset(0) as u64)
}

/// Whether all of a GPU VA range, inside of the slice of `texture` that starts at
/// `slice_va`, is memory of the texture, and nothing else can have newer data of it than
/// guest memory.
fn is_only_newer_copy<R: Renderer>(
    mm: &crate::memory::MemoryManager,
    texture: &Arc<Texture<R>>,
    slice_va: u64,
    (gpu_va, size): (u64, u64),
    buffer_cache: &BufferCache,
    texture_cache: &TextureCache<R>,
) -> bool {
    let range = translate_range(mm, gpu_va, size);
    // Only the start of the slice was looked up, and the rest may be mapped elsewhere.
    let texture_range = texture.range();
    let offset = mm
        .translate(slice_va)
        .wrapping_sub(texture_range.base_address())
        .wrapping_add(gpu_va.wrapping_sub(slice_va));
    range == texture_range.slice(offset, size)
        && (0..range.count()).all(|i| {
            let sub = range.get_sub_range(i);
            sub.address() != PTE_UNMAPPED
                && !buffer_cache.is_range_modified(sub.address(), sub.size())
                && !texture_cache.has_overlap_beside(texture, sub.address(), sub.size())
        })
}

/// Find the texture with a layer and level that starts at `slice_va`, takes up `size`
/// bytes, and is exactly as large as `surface`. Returns that layer and level along with it.
fn find_whole_slice<R: Renderer>(
    mm: &crate::memory::MemoryManager,
    slice_va: u64,
    surface: &DmaSubrect,
    size: u64,
    buffer_cache: &BufferCache,
    texture_cache: &TextureCache<R>,
) -> Option<(Arc<Texture<R>>, i32, i32)> {
    let (source, layer, level) =
        texture_cache.find_texture_for_dma_subrect(mm, slice_va, surface)?;
    let info = source.info();
    let (width, height, _, _) = level_size(&info, level);
    let is_whole = layer < info.get_slices()
        && level < info.levels
        && surface.width == width * i32::from(info.format_info.bytes_per_pixel)
        && surface.height == height
        && is_only_newer_copy(
            mm,
            &source,
            slice_va,
            (slice_va, size),
            buffer_cache,
            texture_cache,
        );
    is_whole.then_some((source, layer, level))
}

/// Upload linear `rows`, which are `stride` bytes apart, to the part `rect` of the slice at
/// `slice_va`, if a texture has that. Returns `(texture, was_gpu_modified)`. The caller has
/// to signal the texture as modified, unless it writes the rows to guest memory as well and
/// the texture had no other data that is missing there.
///
/// `written` is the GPU VA range, and its size, that the copy writes to.
fn upload_subrect<R: Renderer>(
    mm: &crate::memory::MemoryManager,
    slice_va: u64,
    rect: &DmaSubrect,
    written: (u64, u64),
    rows: &[u8],
    stride: i32,
    buffer_cache: &BufferCache,
    texture_cache: &TextureCache<R>,
) -> Option<(Arc<Texture<R>>, bool)> {
    let (target, layer, level) = texture_cache.find_texture_for_dma_subrect(mm, slice_va, rect)?;
    let was_gpu_modified = target.is_gpu_modified();
    let bytes_per_pixel = i32::from(target.info().format_info.bytes_per_pixel).max(1);
    // All of the texture counts as modified by the GPU afterwards, and would replace what a
    // buffer has for the rest of it.
    let is_in_buffer = target.range().ranges().iter().any(|sub| {
        sub.address() != PTE_UNMAPPED && buffer_cache.is_range_modified(sub.address(), sub.size())
    });
    if rect.x % bytes_per_pixel != 0
        || rect.width % bytes_per_pixel != 0
        || is_in_buffer
        || !is_only_newer_copy(mm, &target, slice_va, written, buffer_cache, texture_cache)
    {
        return None;
    }

    let row_bytes = rect.width as usize;
    let mut data = Vec::with_capacity(row_bytes * rect.height as usize);
    for row in rows.chunks(stride as usize).take(rect.height as usize) {
        data.extend_from_slice(row.get(..row_bytes)?);
    }

    // The same goes for what the guest wrote.
    target.synchronize_memory();
    let region = Rectangle::new(
        rect.x / bytes_per_pixel,
        rect.y,
        rect.width / bytes_per_pixel,
        rect.height,
    );
    target
        .set_data_linear_region(data, layer, level, region)
        .then_some((target, was_gpu_modified))
}

/// Drop what the GPU wrote to buffers inside of a destination GPU VA range that is
/// about to be fully overwritten, without reading it back. *Partially* overlapping
/// textures are still flushed, as they are invalidated as a whole afterwards, while
/// those that are completely enclosed inside the overwritten region are skipped.
fn discard_overwritten_caches_timed<R: Renderer>(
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
    let range = translate_range(mm, gpu_va, size);
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            let t0 = timed.then(std::time::Instant::now);
            let sub_end = sub.address().saturating_add(sub.size());
            for buffer in buffer_cache.find_physical_buffer_overlaps(sub.address(), sub.size()) {
                // Older writes through other mappings must not replace the new data later.
                buffer.copy_from_dependant_virtual_buffers();
                let start = sub.address().max(buffer.address());
                let end = sub_end.min(buffer.end_address());
                if start < end {
                    buffer.clear_modified(start, end - start);
                }
            }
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
    let range = translate_range(mm, gpu_va, size);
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

/// Flush only GPU-modified textures overlapping a translated range.
fn flush_texture_range<R: Renderer>(range: &MultiRange, texture_cache: &TextureCache<R>) {
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            texture_cache.flush_overlapping_range(sub.address(), sub.size());
        }
    }
}

/// Flush only the GPU-modified textures that a translated range overlaps in part, ahead of
/// writing to all of it. They are invalidated as a whole afterwards, which would lose what
/// the GPU drew outside of the range.
fn flush_partial_textures<R: Renderer>(range: &MultiRange, texture_cache: &TextureCache<R>) {
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            texture_cache.flush_partially_overlapping_range(sub.address(), sub.size());
        }
    }
}

/// Invalidate cached buffers and textures overlapping a GPU VA range after a
/// CPU-side DMA write into guest memory, and record the write.
fn invalidate_gpu_va_caches<R: Renderer>(
    mm: &crate::memory::MemoryManager,
    gpu_va: u64,
    size: u64,
    buffer_cache: &mut BufferCache,
    texture_cache: &TextureCache<R>,
    guest_writes: &GuestWriteJournal,
) {
    if size == 0 {
        return;
    }
    texture_cache.invalidate_sparse_va_range(gpu_va, size);
    let range = translate_range(mm, gpu_va, size);
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            buffer_cache.force_dirty_range(sub.address(), sub.size());
            texture_cache.invalidate_overlapping_range(sub.address(), sub.size());
            guest_writes.record(sub.address(), sub.size());
        }
    }
}

/// Like [`invalidate_gpu_va_caches`], but leaves out the textures that overlap the range,
/// for writes that those have got already.
fn invalidate_gpu_va_buffers<R: Renderer>(
    mm: &crate::memory::MemoryManager,
    gpu_va: u64,
    size: u64,
    buffer_cache: &mut BufferCache,
    texture_cache: &TextureCache<R>,
    guest_writes: &GuestWriteJournal,
) {
    if size == 0 {
        return;
    }
    // Sparse textures have their own copy of the data.
    texture_cache.invalidate_sparse_va_range(gpu_va, size);
    let range = translate_range(mm, gpu_va, size);
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            buffer_cache.force_dirty_range(sub.address(), sub.size());
            guest_writes.record(sub.address(), sub.size());
        }
    }
}

/// Invalidate only cached textures overlapping a translated range.
fn invalidate_texture_range<R: Renderer>(range: &MultiRange, texture_cache: &TextureCache<R>) {
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            texture_cache.invalidate_overlapping_range(sub.address(), sub.size());
        }
    }
}

/// Make `target` ready for an upload that replaces all of one of its levels.
fn prepare_upload<R: Renderer>(target: &Texture<R>) {
    if has_single_level_and_layer(&target.info()) {
        target.reprotect_without_upload();
    } else {
        // The other levels have to be up to date too, as all of the texture counts as
        // modified by the GPU afterwards.
        target.synchronize_memory();
    }
}

fn has_single_level_and_layer(info: &TextureInfo) -> bool {
    info.levels == 1 && info.get_layers() == 1
}

/// Size of a level of a texture in pixels, and in blocks.
fn level_size(info: &TextureInfo, level: i32) -> (i32, i32, i32, i32) {
    let width = (info.width >> level).max(1);
    let height = (info.height >> level).max(1);
    (
        width,
        height,
        div_round_up_i32(width, i32::from(info.format_info.block_width)),
        div_round_up_i32(height, i32::from(info.format_info.block_height)),
    )
}

/// Whether a copy with a component remap writes to all components of the destination.
fn writes_all_components(state: &DmaClassState, src_components: i32, dst_components: i32) -> bool {
    let components = [
        state.set_remap_components_dst_x(),
        state.set_remap_components_dst_y(),
        state.set_remap_components_dst_z(),
        state.set_remap_components_dst_w(),
    ];
    components[..dst_components as usize]
        .iter()
        .all(|component| match component {
            SetRemapComponentsDst::SrcX
            | SetRemapComponentsDst::ConstA
            | SetRemapComponentsDst::ConstB => true,
            SetRemapComponentsDst::SrcY => src_components > 1,
            SetRemapComponentsDst::SrcZ => src_components > 2,
            SetRemapComponentsDst::SrcW => src_components > 3,
            SetRemapComponentsDst::NoWrite => false,
        })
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

/// Distances between the 16-byte GOB sectors that make up 64 bytes of a texture
/// row, forward sector-to-sector deltas, and distance to the next 64 bytes.
///
/// The X and Y coordinates contribute to an offset independently of each other, so
/// these hold wherever the X coordinate is aligned to 16-byte sectors (for `steps`)
/// or 64-byte GOB rows (for `runs`/`next`).
struct RowRuns {
    /// Distance of each 16-byte sector from the first one, in ascending order.
    runs: [usize; 4],
    /// Forward delta from 16-byte sector `k` to sector `(k + 1) & 3` (wrapping
    /// from sector 3 into sector 0 of the next 64-byte GOB row).
    steps: [usize; 4],
    /// Distance to the first sector of the next 64 bytes.
    next: usize,
}

impl RowRuns {
    /// Bytes of a row covered by the runs.
    const ROW_BYTES: i32 = 64;
    /// Bytes per 16-byte GOB sector run.
    const RUN_BYTES: usize = 16;

    fn new(params: &TextureParams) -> Self {
        let origin = params.calculator.get_offset(0);
        let distance =
            |byte_x: i32| (params.calculator.get_offset(byte_x / params.bpp) - origin) as usize;
        let runs = [0, distance(16), distance(32), distance(48)];
        let next = distance(Self::ROW_BYTES);
        let steps = [
            runs[1] - runs[0],
            runs[2] - runs[1],
            runs[3] - runs[2],
            next - runs[3],
        ];
        Self { runs, steps, next }
    }

    /// Bytes between the start of the first run and the end of the last one.
    const fn span(&self) -> usize {
        self.runs[3] + Self::RUN_BYTES
    }
}

/// Copies between textures of the same power-of-two bytes per pixel (up to 16), at
/// least one of them block-linear, in 64-byte GOB-row runs and 16-byte GOB sectors
/// that are contiguous in both layouts.
fn copy_rows(
    dst_span: &mut [u8],
    src_span: &[u8],
    dst: &TextureParams,
    src: &TextureParams,
    x_count: i32,
    y_count: i32,
) {
    let bpp = src.bpp;
    let bpp_shift = bpp.trailing_zeros();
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
    let run_bytes = RowRuns::RUN_BYTES as i32;

    for y in 0..y_count {
        src_calc.set_y(src.region_y + y);
        dst_calc.set_y(dst.region_y + y);

        let mut x = 0;
        while x < row_bytes {
            let mut src_offset =
                (src_calc.get_offset(src.region_x + (x >> bpp_shift)) - src.base_offset) as usize;
            let mut dst_offset =
                (dst_calc.get_offset(dst.region_x + (x >> bpp_shift)) - dst.base_offset) as usize;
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

            // 16-byte GOB-sector-vectorized loop when both source and destination
            // are aligned to 16-byte sectors (including mod-64-misaligned block-linear
            // regions and unaligned-start rows after their leading partial sector):
            // steps sector-by-sector via precomputed `RowRuns::steps` without calling
            // `OffsetCalculator::get_offset(x)` per sector or per texel.
            if (src_phase & (run_bytes - 1)) == 0
                && (dst_phase & (run_bytes - 1)) == 0
                && row_bytes - x >= run_bytes
            {
                let mut s_slot = (src_phase >> 4) as usize;
                let mut d_slot = (dst_phase >> 4) as usize;
                let start = x;
                while row_bytes - x >= run_bytes {
                    let (Some(from), Some(to)) = (
                        src_span.get(src_offset..src_offset.saturating_add(RowRuns::RUN_BYTES)),
                        dst_span.get_mut(dst_offset..dst_offset.saturating_add(RowRuns::RUN_BYTES)),
                    ) else {
                        break;
                    };
                    to.copy_from_slice(from);
                    src_offset += src_runs.steps[s_slot];
                    dst_offset += dst_runs.steps[d_slot];
                    s_slot = (s_slot + 1) & 3;
                    d_slot = (d_slot + 1) & 3;
                    x += run_bytes;
                }
                if x != start {
                    continue;
                }
            }

            let len = (row_bytes - x)
                .min(run_bytes - (src_phase & (run_bytes - 1)))
                .min(run_bytes - (dst_phase & (run_bytes - 1)));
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
///
/// The read only has to be `tracked` if the caller did not flush these GOBs before.
fn copy_gob_block_linear_to_linear(
    mm: &crate::memory::MemoryManager,
    src_gpu_va: u64,
    dst_gpu_va: u64,
    size: u64,
    ampere_gob: bool,
    tracked: bool,
) {
    if size == 0 {
        return;
    }
    let src_gob_start = src_gpu_va & !0x1ff;
    let src_gob_end = (src_gpu_va.saturating_add(size).saturating_add(0x1ff)) & !0x1ff;
    let src_len = (src_gob_end - src_gob_start) as usize;
    let mut src_scratch = DmaScratch::take(&DMA_SRC_SCRATCH, src_len);
    mm.read_bytes_into(src_gob_start, src_scratch.as_mut_slice(src_len), tracked);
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
///
/// The read only has to be `tracked` if the caller did not flush the source before.
fn copy_gob_linear_to_block_linear(
    mm: &crate::memory::MemoryManager,
    src_gpu_va: u64,
    dst_gpu_va: u64,
    size: u64,
    ampere_gob: bool,
    tracked: bool,
) {
    if size == 0 {
        return;
    }
    let dst_gob_start = dst_gpu_va & !0x1ff;
    let dst_gob_end = (dst_gpu_va.saturating_add(size).saturating_add(0x1ff)) & !0x1ff;
    let dst_gob_len = (dst_gob_end - dst_gob_start) as usize;
    let mut src_scratch = DmaScratch::take(&DMA_SRC_SCRATCH, size as usize);
    mm.read_bytes_into(src_gpu_va, src_scratch.as_mut_slice(size as usize), tracked);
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

    /// A whole surface of 64x16 pixels, each of four bytes.
    fn copy_surface(is_linear: bool) -> CopySurface {
        CopySurface {
            is_linear,
            stride: 256,
            width: 64,
            height: 16,
            gob_blocks_in_y: 2,
            gob_blocks_in_z: 1,
            bytes_per_pixel: 4,
            x: 0,
            y: 0,
            layer: 0,
            x_count: 64,
            y_count: 16,
        }
    }

    #[test]
    fn surfaces_with_malformed_values_are_invalid() {
        for is_linear in [false, true] {
            let surface = copy_surface(is_linear);
            assert_eq!(surface.size(), Some(64 * 16 * 4));
            for negative in [-1, i32::MIN] {
                let mut surfaces = [surface; 4];
                surfaces[0].x_count = negative;
                surfaces[1].y_count = negative;
                surfaces[2].x = negative;
                surfaces[3].y = negative;
                assert!(surfaces.iter().all(|surface| !surface.is_valid()));
            }
            for (x_count, y_count) in [(i32::MAX, 1), (1, i32::MAX), (i32::MAX, i32::MAX)] {
                let surface = CopySurface {
                    x_count,
                    y_count,
                    ..surface
                };
                assert!(!surface.is_valid(), "{surface:?}");
            }
        }

        // Linear surfaces do not have blocks, and only they have a stride.
        for blocks in [i32::MIN, -1, 0, 33, i32::MAX] {
            for is_linear in [false, true] {
                let mut surfaces = [copy_surface(is_linear); 2];
                surfaces[0].gob_blocks_in_y = blocks;
                surfaces[1].gob_blocks_in_z = blocks;
                for surface in surfaces {
                    assert_eq!(surface.is_valid(), is_linear, "{surface:?}");
                }
            }
        }
        for stride in [i32::MIN, i32::MIN + 1, i32::MAX] {
            for (is_linear, y_count, is_valid) in [
                (false, 16, true),
                (true, 16, false),
                (true, 1, stride != i32::MIN),
            ] {
                let surface = CopySurface {
                    stride,
                    y_count,
                    ..copy_surface(is_linear)
                };
                assert_eq!(surface.is_valid(), is_valid, "{surface:?}");
            }
        }
    }

    #[test]
    fn sizes_of_surfaces_cover_their_rectangles() {
        let mut checked = 0;
        for is_linear in [false, true] {
            for (gob_blocks_in_y, gob_blocks_in_z) in [(1, 1), (2, 4), (16, 1), (32, 32)] {
                for (width, height) in [(1, 1), (64, 16), (100, 300), (16384, 16384)] {
                    for (x, y, layer) in [(0, 0, 0), (3, 9, 1), (70, 200, 5), (0, 0, 2047)] {
                        let surface = CopySurface {
                            is_linear,
                            stride: width * 4,
                            width,
                            height,
                            gob_blocks_in_y,
                            gob_blocks_in_z,
                            bytes_per_pixel: 4,
                            x,
                            y,
                            layer,
                            x_count: width,
                            y_count: height,
                        };
                        let Some(size) = surface.size() else {
                            continue;
                        };
                        let calculator = surface.offset_calculator(false).expect("is valid");
                        let (start, covered) =
                            calculator.get_rectangle_range_z(x, y, layer, width, height);
                        let end = u64::try_from(start + covered).expect("end");
                        assert!(start >= 0 && end <= size, "{end:#x} {size:#x} {surface:?}");
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 64, "only {checked} were valid");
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
    fn copy_typed_16b_gob_sector_vectorized_parity_all_bpps_and_unaligned_regions() {
        const WIDTH_BYTES: i32 = 384;
        const HEIGHT: i32 = 32;

        fn verify_bpp<T: Copy>(ampere_gob: bool) {
            let bpp = size_of::<T>() as i32;
            let width = WIDTH_BYTES / bpp;
            let sec = 16 / bpp;
            let full_data: Vec<u8> = (0..(WIDTH_BYTES * HEIGHT) as usize)
                .map(|i| ((i * 13 + i / 97) ^ 0x5A) as u8)
                .collect();

            // Cover: whole rows, mod-64-misaligned 16B-sector-aligned starts,
            // non-zero unaligned region_x/region_y, and unaligned x_count values.
            let cases = [
                (0, 0, width, 19),
                (0, sec, width - sec, 17),
                (sec, 2 * sec, width - 2 * sec, 15),
                (3 * sec, sec, width - 3 * sec, 13),
                (1, 0, (width - 1).min(17), 11),
                (0, 1, (width - 1).min(15), 11),
                (1, 1, (width - 1).min(63), 9),
                (1, 3, (width - 3).min(65), 9),
                (sec + 1, 2 * sec + 1, (width - 2 * sec - 1).min(31), 7),
                (3, 1, 1, 5),
                (2, 5, (width - 5).min(3), 5),
                (
                    7i32.min(width - 1),
                    2i32.min(width - 1),
                    (width - 7).clamp(1, 7),
                    5,
                ),
            ];

            for (src_linear, dst_linear) in [(true, false), (false, true), (false, false)] {
                for &(src_x, dst_x, x_count, y_count) in &cases {
                    if src_x + x_count > width || dst_x + x_count > width || x_count <= 0 {
                        continue;
                    }
                    let src_calc = OffsetCalculator::new_with_order(
                        width,
                        HEIGHT,
                        WIDTH_BYTES,
                        src_linear,
                        2,
                        1,
                        bpp,
                        ampere_gob,
                    );
                    let dst_calc = OffsetCalculator::new_with_order(
                        width,
                        HEIGHT,
                        WIDTH_BYTES,
                        dst_linear,
                        4,
                        1,
                        bpp,
                        ampere_gob,
                    );
                    let src_y = if src_linear { 0 } else { 2 };
                    let dst_y = if dst_linear { 0 } else { 5 };
                    let (src_base, src_size) =
                        src_calc.get_rectangle_range_z(src_x, src_y, 0, x_count, y_count);
                    let (dst_base, dst_size) =
                        dst_calc.get_rectangle_range_z(dst_x, dst_y, 0, x_count, y_count);
                    let src_slice = &full_data[src_base as usize..(src_base + src_size) as usize];

                    let src_params = TextureParams {
                        region_x: src_x,
                        region_y: src_y,
                        base_offset: src_base,
                        bpp,
                        linear: src_linear,
                        calculator: src_calc.clone(),
                    };
                    let dst_params = TextureParams {
                        region_x: dst_x,
                        region_y: dst_y,
                        base_offset: dst_base,
                        bpp,
                        linear: dst_linear,
                        calculator: dst_calc.clone(),
                    };

                    // Scalar per-texel reference using `OffsetCalculator::get_offset`.
                    let mut expected = vec![0xCCu8; dst_size as usize];
                    let mut s_ref = src_calc;
                    let mut d_ref = dst_calc;
                    for y in 0..y_count {
                        s_ref.set_y(src_y + y);
                        d_ref.set_y(dst_y + y);
                        for x in 0..x_count {
                            let s_off = (s_ref.get_offset(src_x + x) - src_base) as usize;
                            let d_off = (d_ref.get_offset(dst_x + x) - dst_base) as usize;
                            expected[d_off..d_off + bpp as usize]
                                .copy_from_slice(&src_slice[s_off..s_off + bpp as usize]);
                        }
                    }

                    let mut actual = vec![0xCCu8; dst_size as usize];
                    copy_typed::<T>(
                        &mut actual,
                        src_slice,
                        &dst_params,
                        &src_params,
                        x_count,
                        y_count,
                    );
                    assert_eq!(
                        actual, expected,
                        "16B sector parity mismatch: bpp={bpp} ampere={ampere_gob} \
                         linear=({src_linear},{dst_linear}) src_x={src_x} dst_x={dst_x} \
                         x_count={x_count} y_count={y_count} base=({src_base},{dst_base})"
                    );
                }
            }
        }

        for ampere_gob in [false, true] {
            verify_bpp::<u8>(ampere_gob);
            verify_bpp::<u16>(ampere_gob);
            verify_bpp::<u32>(ampere_gob);
            verify_bpp::<u64>(ampere_gob);
            verify_bpp::<u128>(ampere_gob);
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
        let generation = crate::memory::buffer::global_force_dirty_gen();
        engine.write(LAUNCH_DMA_OFFSET, 2 | (1 << 7) | (1 << 8));

        // Verify data was copied.
        let result = mm.get_span(0x2000, 8, false);
        assert_eq!(&result, &[0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44]);
        // There may be handles in it that were read before.
        assert!(crate::memory::buffer::global_force_dirty_gen() > generation);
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

    /// Repeated copies of a linear picture to a block-linear texture, as games do for
    /// every frame of a video.
    mod whole_uploads {
        use super::*;
        use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
        use crate::gpu_context::tests::{MockRenderer, make_test_gpu_context};
        use crate::image::texture_group::TextureGroup;
        use crate::image::{FormatInfo, TextureInfo, TextureSearchFlags};
        use crate::memory::buffer::tests::CountedMemory;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use crate::memory::{PhysicalMemory, PteKind};
        use ryujinx_graphics_gal::{Format, Target};
        use ryujinx_memory::range::MultiRange;

        const SRC: u64 = 0x1000;
        const DST: u64 = 0x4000;
        const WIDTH: u32 = 64;
        const HEIGHT: u32 = 16;
        const SIZE: usize = (WIDTH * HEIGHT) as usize;

        struct Fixture {
            engine: DmaClass<MockRenderer>,
            phys: Arc<PhysicalMemory>,
            buffers: BufferCache,
            textures: TextureCache<MockRenderer>,
            target: Arc<crate::image::texture::Texture<MockRenderer>>,
        }

        impl Fixture {
            fn new() -> Self {
                Self::with_memory(Arc::new(make_test_physical_memory(0x10000)))
            }

            fn with_memory(phys: Arc<PhysicalMemory>) -> Self {
                let ctx = Arc::new(make_test_gpu_context());
                ctx.set_gpu_thread();
                let mm = crate::memory::MemoryManager::new(Box::new(Arc::clone(&phys)));
                mm.map(0x1000, 0x1000, 0xF000, PteKind::Pitch);
                let channel = Arc::new(GpuChannel::new(Arc::new(GPFifoDevice::new())));
                channel.bind_memory(Arc::new(mm));

                let (renderer, buffer_phys, buffer_ctx) = make_test_deps(0x10000);
                let buffers = BufferCache::new(renderer, buffer_phys, buffer_ctx);
                let mut textures = TextureCache::new(Arc::clone(&ctx), Arc::clone(&phys));
                let info = TextureInfo {
                    gpu_address: DST,
                    width: WIDTH as i32,
                    height: HEIGHT as i32,
                    depth_or_layers: 1,
                    levels: 1,
                    samples_in_x: 1,
                    samples_in_y: 1,
                    gob_blocks_in_y: 1,
                    gob_blocks_in_z: 1,
                    gob_blocks_in_tile_x: 1,
                    target: Target::Texture2D,
                    format_info: FormatInfo::new(Format::R8Unorm, 1, 1, 1, 1),
                    ..TextureInfo::default()
                };
                let target = textures
                    .find_or_create_texture(
                        DST,
                        info,
                        TextureSearchFlags::FOR_COPY | TextureSearchFlags::DISCARD_DATA,
                        Some(MultiRange::single(DST, SIZE as u64)),
                        0,
                    )
                    .expect("target");

                let mut engine = DmaClass::new(ctx, channel);
                let state = engine.state.state_mut();
                state.offset_in_lower = SRC as u32;
                state.offset_out_lower = DST as u32;
                state.pitch_in = WIDTH;
                state.line_length_in = WIDTH;
                state.line_count = HEIGHT;
                state.set_dst_width = WIDTH;
                state.set_dst_height = HEIGHT;
                state.set_dst_depth = 1;
                Self {
                    engine,
                    phys,
                    buffers,
                    textures,
                    target,
                }
            }

            /// Copies a picture that only consists of `value`. Returns whether it was
            /// uploaded.
            fn copy(&mut self, value: u8) -> bool {
                const MARKER: u8 = 0xEE;
                self.phys.write_untracked(SRC, &[value; SIZE]);
                let before = self.content();
                self.set_content(MARKER);
                self.engine.dma_copy(
                    2 | (1 << 7) | (1 << 9),
                    Some((&mut self.buffers, &mut self.textures)),
                );
                let uploaded = self.content() != MARKER;
                if !uploaded {
                    self.set_content(before);
                }
                assert_eq!(self.content(), value, "shows the right picture");
                uploaded
            }

            fn content(&self) -> u8 {
                self.target.with_host_texture(|host| {
                    let data = host.expect("host").get_data();
                    // Nothing was uploaded to a new texture yet.
                    data.get(SIZE / 2).copied().unwrap_or(0)
                })
            }

            fn set_content(&self, value: u8) {
                self.target
                    .with_host_texture(|host| host.expect("host").set_data(vec![value; SIZE]));
            }
        }

        #[test]
        fn the_same_picture_is_only_uploaded_once() {
            let mut f = Fixture::new();
            assert!(f.copy(1));
            assert!(f.target.is_gpu_modified());
            assert!(!f.copy(1));
            assert!(!f.copy(1));
            // Also if there were others in between.
            assert!(f.copy(2));
            assert!(f.copy(1));
            assert!(!f.copy(1));
        }

        /// Copies the pictures one after the other, and returns which were uploaded.
        fn copy_all(f: &mut Fixture, values: impl IntoIterator<Item = u8>) -> Vec<bool> {
            values.into_iter().map(|value| f.copy(value)).collect()
        }

        /// Repeated pictures are compared in place with zero copy; new pictures
        /// that record `note_whole_upload` snapshot once through `DMA_SRC_SCRATCH`
        /// so the recorded hash matches the exact uploaded bytes, while
        /// streaming pictures (`!wants_whole_upload_hash()`) upload zero-copy
        /// directly from contiguous linear backing.
        #[test]
        fn repeated_pictures_are_compared_in_place() {
            use std::sync::atomic::Ordering::Relaxed;

            let memory = CountedMemory::new(0x10000);
            let mut f = Fixture::with_memory(Arc::clone(&memory.phys));
            let mut copied = |value: u8| {
                let before = memory.bytes_read.load(Relaxed);
                let uploaded = f.copy(value);
                let bytes = memory.bytes_read.load(Relaxed) - before;
                assert_eq!(bytes, if uploaded { SIZE as u64 } else { 0 });
                uploaded
            };
            assert!(copied(1));
            assert!(!copied(1));
            assert!(!copied(1));
            assert!(copied(2));
            assert!(!copied(2));

            // Without direct access to guest memory, the copy is compared instead.
            memory.has_backing.store(false, Relaxed);
            let before = memory.bytes_read.load(Relaxed);
            assert!(!f.copy(2));
            assert!(memory.bytes_read.load(Relaxed) > before);
            assert!(f.copy(3));
            assert!(!f.copy(3));

            // Once changing frames disable whole-upload hashing, contiguous
            // linear backing uploads directly with zero `DMA_SRC_SCRATCH` copy.
            memory.has_backing.store(true, Relaxed);
            assert_eq!(copy_all(&mut f, 10..100), [true; 90]);
            assert!(!f.target.wants_whole_upload_hash());
            let before = memory.bytes_read.load(Relaxed);
            assert!(f.copy(200));
            assert_eq!(
                memory.bytes_read.load(Relaxed) - before,
                0,
                "streaming upload without whole-upload hash must stay zero-copy"
            );
        }

        /// A video that changes with every frame is not hashed for long, and one that
        /// stays the same is still noticed after that.
        #[test]
        fn pictures_that_keep_changing_are_not_hashed() {
            for has_backing in [false, true] {
                let memory = CountedMemory::new(0x10000);
                let flag = &memory.has_backing;
                flag.store(has_backing, std::sync::atomic::Ordering::Relaxed);
                let mut f = Fixture::with_memory(Arc::clone(&memory.phys));
                assert_eq!(copy_all(&mut f, 0..10), [true; 10]);
                assert!(f.target.wants_whole_upload_hash());
                assert_eq!(copy_all(&mut f, 10..100), [true; 90]);
                assert!(!f.target.wants_whole_upload_hash());

                // The first repetition has to be uploaded, as nothing is known about the
                // picture before it.
                assert_eq!(copy_all(&mut f, [99; 4]), [true, false, false, false]);

                // Showing each picture twice from then on costs nothing extra.
                let twice = (100..150).flat_map(|value| [value; 2]);
                let expected = [true, false].repeat(50);
                assert_eq!(copy_all(&mut f, twice), expected);
            }
        }

        /// Not even if a single byte is different.
        #[test]
        fn small_changes_are_not_mistaken_for_repetitions() {
            let memory = CountedMemory::new(0x10000);
            let mut f = Fixture::with_memory(Arc::clone(&memory.phys));
            assert!(f.copy(1));
            assert!(!f.copy(1));
            for position in [0, 1, SIZE / 2 + 7, SIZE - 1] {
                let mut picture = [1; SIZE];
                picture[position] = 2;
                f.phys.write_untracked(SRC, &picture);
                f.engine.dma_copy(
                    2 | (1 << 7) | (1 << 9),
                    Some((&mut f.buffers, &mut f.textures)),
                );
                let shown = f.target.with_host_texture(|host| host.unwrap().get_data());
                assert!(shown == picture, "byte {position}");
            }
        }

        /// The picture without the padding is uploaded directly, which guest memory at the
        /// destination does not get then.
        #[test]
        fn rows_with_padding_are_uploaded_too() {
            for pitch in [WIDTH, WIDTH + 1, 128, 256] {
                let mut f = Fixture::new();
                let picture: Vec<u8> = (0..SIZE).map(|i| (i % 251) as u8).collect();
                f.phys
                    .write_untracked(SRC, &vec![0xEE; (pitch * HEIGHT) as usize]);
                for (y, row) in (0u64..).zip(picture.chunks_exact(WIDTH as usize)) {
                    f.phys.write_untracked(SRC + y * u64::from(pitch), row);
                }
                f.engine.state.state_mut().pitch_in = pitch;

                f.engine.dma_copy(
                    2 | (1 << 7) | (1 << 9),
                    Some((&mut f.buffers, &mut f.textures)),
                );
                let shown = f.target.with_host_texture(|host| host.unwrap().get_data());
                assert!(shown == picture, "pitch {pitch}");
                assert!(f.target.is_gpu_modified());
                assert_eq!(f.phys.get_span(DST, SIZE, false), [0; SIZE]);
            }
        }

        #[test]
        fn a_target_that_was_written_since_is_uploaded_again() {
            let mut f = Fixture::new();
            assert!(f.copy(1));

            // By a copy, or an image store.
            f.set_content(9);
            f.target.signal_modified();
            assert!(f.copy(1));
            // Is not signalled for other textures that are modified already.
            f.set_content(9);
            f.target.signal_modified_bindless();
            assert!(f.copy(1));
            assert!(!f.copy(1));

            // Draws do not signal anything while it is a render target.
            f.target.signal_modifying(true);
            assert!(f.copy(1));
            assert!(f.copy(1));
            f.set_content(9);
            f.target.signal_modifying(false);
            assert!(f.copy(1));
            assert!(!f.copy(1));
        }

        #[test]
        fn a_target_that_the_guest_wrote_since_is_uploaded_again() {
            let mut f = Fixture::new();
            assert!(f.copy(1));
            assert!(!f.copy(1));

            // Whether the write was loaded in the meantime or not.
            for load in [false, true] {
                f.phys.write_untracked(DST, &[7; SIZE]);
                f.target.with_group(TextureGroup::signal_all_dirty);
                if load {
                    f.target.synchronize_memory();
                }
                assert!(f.copy(1), "load={load}");
                assert!(!f.copy(1), "load={load}");
            }
        }
    }

    #[test]
    fn dma_block_linear_to_linear_uses_gpu_copy_for_mip_and_array_slice() {
        use self::gpu_data::recording::DataCall;
        use self::gpu_data::{DST, Fixture, HEIGHT, SRC, WIDTH, info, r8, take_calls};
        use ryujinx_graphics_gal::Target;

        const LAYERS: i32 = 2;
        const LEVELS: i32 = 2;
        for target in [Target::Texture2D, Target::Texture2DArray] {
            let is_array = target == Target::Texture2DArray;
            let texture_info = TextureInfo {
                target,
                levels: LEVELS,
                depth_or_layers: if is_array { LAYERS } else { 1 },
                ..info(SRC, WIDTH * 2, HEIGHT * 2, r8())
            };
            let size_info = texture_info.calculate_size_info(0);
            assert!(SRC + size_info.total_size as u64 <= DST);

            for layer in 0..texture_info.get_slices() {
                for level in 0..LEVELS {
                    let mut f = Fixture::new();
                    let source = f.add_texture(texture_info);
                    source.signal_modified();
                    let slice = SRC
                        + (layer * size_info.layer_size + size_info.get_mip_offset(level)) as u64;
                    let (width, height) = ((WIDTH * 2) >> level, (HEIGHT * 2) >> level);
                    let size = (width * height) as usize;

                    f.copy_surface_to_rows(slice, width, height);
                    let calls = take_calls(&source);
                    let [DataCall::CopyToBuffer(range, from_layer, from_level, stride)] = calls[..]
                    else {
                        panic!("layer {layer}, level {level}: {calls:?}");
                    };
                    assert_eq!((from_layer, from_level, stride), (layer, level, width));
                    let buffer = f
                        .buffers
                        .get_buffer(DST, size as u64, BufferStage::Copy, false);
                    assert_eq!(range.handle, buffer.handle());
                    assert_eq!(range.offset as u64, DST - buffer.address());
                    assert_eq!(range.size as usize, size);
                    // The guest gets the data with its first access.
                    assert!(f.buffers.is_range_modified(DST, size as u64));
                    assert_eq!(f.guest_data(DST, size), vec![0; size]);
                }
            }
        }

        // The layer may also be given separately from the address.
        let mut f = Fixture::new();
        let source = f.add_texture(TextureInfo {
            target: Target::Texture2DArray,
            depth_or_layers: LAYERS,
            ..info(SRC, WIDTH, HEIGHT, r8())
        });
        source.signal_modified();
        f.engine.state_mut().set_src_layer = 1;
        f.copy_surface_to_rows(SRC, WIDTH, HEIGHT);
        let calls = take_calls(&source);
        assert!(
            matches!(calls[..], [DataCall::CopyToBuffer(_, 1, 0, WIDTH)]),
            "{calls:?}"
        );
    }

    #[test]
    fn dma_partial_linear_to_block_linear_only_uploads_the_subrect_if_there_is_a_texture() {
        use self::gpu_data::recording::DataCall;
        use self::gpu_data::{DST, Fixture, SRC, info, picture, take_calls};
        use crate::image::FormatInfo;
        use ryujinx_graphics_gal::{Format, Target};

        const BPP: i32 = 4;
        /// Bytes from one row of the source to the next, which leaves some padding.
        const PITCH: i32 = 64;
        /// What guest memory has around the rectangle.
        const OLD: u8 = 0xEE;
        let texture_info = TextureInfo {
            target: Target::Texture2DArray,
            depth_or_layers: 2,
            levels: 2,
            gob_blocks_in_y: 2,
            ..info(
                DST,
                32,
                32,
                FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, BPP as u8, 4),
            )
        };
        let size_info = texture_info.calculate_size_info(0);
        let total_size = size_info.total_size as usize;
        // In texels, with rows of several blocks.
        let region = Rectangle::new(3, 5, 10, 11);
        let rows = picture((PITCH * region.height) as usize);
        let row_bytes = (region.width * BPP) as usize;
        let tight_rows: Vec<u8> = rows
            .chunks(PITCH as usize)
            .flat_map(|row| &row[..row_bytes])
            .copied()
            .collect();

        for (layer, level) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let offset = layer * size_info.layer_size + size_info.get_mip_offset(level);
            let rect = DmaSubrect {
                surface_width: (32 >> level) * BPP,
                gob_blocks_in_y: 2,
                gob_blocks_in_z: 1,
                x: region.x * BPP,
                y: region.y,
                width: region.width * BPP,
                height: region.height,
            };
            let new_fixture = || {
                let f = Fixture::new();
                f.memory.phys.write_untracked(SRC, &rows);
                f.memory.phys.write_untracked(DST, &vec![OLD; total_size]);
                f
            };
            let mut expected = vec![OLD; total_size];
            let mut calculator = OffsetCalculator::new_with_order(
                rect.surface_width,
                32 >> level,
                0,
                false,
                rect.gob_blocks_in_y,
                rect.gob_blocks_in_z,
                1,
                false,
            );
            for (y, row) in (rect.y..).zip(tight_rows.chunks(row_bytes)) {
                calculator.set_y(y);
                for (x, &byte) in (rect.x..).zip(row) {
                    expected[(offset + calculator.get_offset(x)) as usize] = byte;
                }
            }

            // Without a texture, only guest memory gets the rows.
            let mut f = new_fixture();
            f.copy_to_subrect(DST + offset as u64, 32 >> level, &rect, PITCH);
            assert!(f.guest_data(DST, total_size) == expected);

            // It does not matter whether the GPU drew to the texture before.
            for is_drawn_to in [false, true] {
                let mut f = new_fixture();
                let target = f.add_texture(texture_info);
                if is_drawn_to {
                    target.signal_modified();
                }

                f.copy_to_subrect(DST + offset as u64, 32 >> level, &rect, PITCH);
                assert_eq!(
                    take_calls(&target),
                    [DataCall::SetRegion(
                        layer,
                        level,
                        region,
                        tight_rows.clone()
                    )]
                );
                // Guest memory gets the rows when the texture is flushed, which the deletion
                // cache does before evicting it.
                assert!(target.is_gpu_modified());
                assert!(target.storage_texture().cache_node().is_some());
                assert_eq!(f.buffer_reads(), 0);
                assert!(f.guest_data(DST, total_size) == vec![OLD; total_size]);
                // It has nothing that the texture would have to load.
                target.synchronize_memory();
                assert_eq!(take_calls(&target), []);
            }
        }
    }

    /// Copies where only the GPU has the latest data of the source or the destination.
    mod gpu_data {
        use std::sync::atomic::{AtomicU64, Ordering};

        use ryujinx_common::configuration::DirtyHacks;
        use ryujinx_graphics_gal::{BufferAccess, BufferHandle, BufferRange, Format, Target};

        use self::recording::{DataCall, RecordingRenderer};
        use super::*;
        use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::{FormatInfo, TextureSearchFlags};
        use crate::memory::PteKind;
        use crate::memory::buffer::BufferRendererOps;
        use crate::memory::buffer::tests::CountedMemory;
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

        /// Not at the start of a buffer, as those are aligned to pages.
        pub(super) const SRC: u64 = 0x1400;
        pub(super) const DST: u64 = 0x4400;
        pub(super) const WIDTH: i32 = 64;
        pub(super) const HEIGHT: i32 = 16;
        const SIZE: usize = (WIDTH * HEIGHT) as usize;

        /// Host buffers that count how often they are read back.
        struct HostBuffers {
            inner: MockRendererOps,
            reads: AtomicU64,
        }

        impl BufferRendererOps for HostBuffers {
            fn create_buffer(&self, size: i32, access: BufferAccess) -> BufferHandle {
                self.inner.create_buffer(size, access)
            }
            fn create_buffer_sparse(&self, storages: &[BufferRange]) -> BufferHandle {
                self.inner.create_buffer_sparse(storages)
            }
            fn delete_buffer(&self, buffer: BufferHandle) {
                self.inner.delete_buffer(buffer);
            }
            fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
                self.inner.set_buffer_data(buffer, offset, data);
            }
            fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.inner.get_buffer_data(buffer, offset, size)
            }
            fn copy_buffer(
                &self,
                src: BufferHandle,
                dst: BufferHandle,
                src_offset: i32,
                dst_offset: i32,
                size: i32,
            ) {
                self.inner
                    .copy_buffer(src, dst, src_offset, dst_offset, size);
            }
            fn wait_sync(&self, sync_number: u64) {
                self.inner.wait_sync(sync_number);
            }
            fn create_sync(&self, id: u64, strict: bool) {
                self.inner.create_sync(id, strict);
            }
            fn background_context_action(&self, action: Box<dyn FnOnce() + Send>) {
                self.inner.background_context_action(action);
            }
        }

        /// Textures and buffers in the same guest memory, whose GPU addresses are the same
        /// as the physical ones.
        pub(super) struct Fixture {
            pub(super) engine: DmaClass<RecordingRenderer>,
            pub(super) memory: CountedMemory,
            host_buffers: Arc<HostBuffers>,
            pub(super) buffers: BufferCache,
            textures: TextureCache<RecordingRenderer>,
        }

        impl Fixture {
            pub(super) fn new() -> Self {
                let memory = CountedMemory::new(0x10000);
                let ctx = Arc::new(GpuContext::new(
                    RecordingRenderer,
                    GraphicsConfig::default(),
                    DirtyHacks::default(),
                ));
                ctx.set_gpu_thread();
                let mm = crate::memory::MemoryManager::new(Box::new(Arc::clone(&memory.phys)));
                mm.map(0x1000, 0x1000, 0xF000, PteKind::Pitch);
                let channel = Arc::new(GpuChannel::new(Arc::new(GPFifoDevice::new())));
                channel.bind_memory(Arc::new(mm));

                let host_buffers = Arc::new(HostBuffers {
                    inner: MockRendererOps::new(),
                    reads: AtomicU64::new(0),
                });
                let buffers = BufferCache::new(
                    host_buffers.clone(),
                    Arc::clone(&memory.phys),
                    Arc::new(MockContextOps::new()),
                );
                let textures = TextureCache::new(Arc::clone(&ctx), Arc::clone(&memory.phys));
                Self {
                    engine: DmaClass::new(ctx, channel),
                    memory,
                    host_buffers,
                    buffers,
                    textures,
                }
            }

            pub(super) fn add_texture(
                &mut self,
                info: TextureInfo,
            ) -> Arc<Texture<RecordingRenderer>> {
                let size = info.calculate_size_info(0).total_size as u64;
                let texture = self
                    .textures
                    .find_or_create_texture(
                        info.gpu_address,
                        info,
                        TextureSearchFlags::FOR_COPY | TextureSearchFlags::DISCARD_DATA,
                        Some(MultiRange::single(info.gpu_address, size)),
                        0,
                    )
                    .expect("texture");
                // Everything that is uploaded from here on is because of a copy.
                texture.synchronize_memory();
                take_calls(&texture);
                texture
            }

            /// Lets the GPU write `data` to a buffer, which guest memory does not get.
            fn write_on_gpu(&mut self, address: u64, data: &[u8]) -> BufferRange {
                let size = data.len() as u64;
                self.buffers.create_buffer(address, size, BufferStage::Copy);
                let buffer = self
                    .buffers
                    .get_buffer(address, size, BufferStage::Copy, true);
                let offset = (address - buffer.address()) as i32;
                self.host_buffers
                    .set_buffer_data(buffer.handle(), offset, data);
                BufferRange::new(buffer.handle(), offset, data.len() as i32)
            }

            pub(super) fn guest_data(&self, address: u64, size: usize) -> Vec<u8> {
                self.memory.phys.get_span(address, size, false)
            }

            pub(super) fn buffer_reads(&self) -> u64 {
                self.host_buffers.reads.load(Ordering::Relaxed)
            }

            /// Copies rows that are `pitch` bytes apart to a block-linear surface at `dst`
            /// that they fill.
            fn copy_to_surface(&mut self, dst: u64, row_bytes: i32, rows: i32, pitch: i32) {
                let state = self.engine.state.state_mut();
                state.offset_in_lower = SRC as u32;
                state.offset_out_lower = dst as u32;
                state.pitch_in = pitch as u32;
                state.line_length_in = row_bytes as u32;
                state.line_count = rows as u32;
                state.set_dst_width = row_bytes as u32;
                state.set_dst_height = rows as u32;
                state.set_dst_depth = 1;
                self.launch(CopyFlags::SRC_LINEAR);
            }

            /// Copies the block-linear surface at [`SRC`] to rows at [`DST`] that have no
            /// padding.
            fn copy_to_rows(&mut self) {
                self.copy_surface_to_rows(SRC, WIDTH, HEIGHT);
            }

            /// Like [`Self::copy_to_rows`], but for a surface at `src` that has `rows` rows
            /// of `row_bytes`.
            pub(super) fn copy_surface_to_rows(&mut self, src: u64, row_bytes: i32, rows: i32) {
                let state = self.engine.state.state_mut();
                state.offset_in_lower = src as u32;
                state.offset_out_lower = DST as u32;
                state.pitch_out = row_bytes as u32;
                state.line_length_in = row_bytes as u32;
                state.line_count = rows as u32;
                state.set_src_width = row_bytes as u32;
                state.set_src_height = rows as u32;
                state.set_src_depth = 1;
                self.launch(CopyFlags::DST_LINEAR);
            }

            /// Copies rows that are `pitch` bytes apart to the part `rect` of a block-linear
            /// surface at `dst` that has `rows` rows.
            pub(super) fn copy_to_subrect(
                &mut self,
                dst: u64,
                rows: i32,
                rect: &DmaSubrect,
                pitch: i32,
            ) {
                let state = self.engine.state.state_mut();
                state.offset_in_lower = SRC as u32;
                state.offset_out_lower = dst as u32;
                state.pitch_in = pitch as u32;
                state.line_length_in = rect.width as u32;
                state.line_count = rect.height as u32;
                state.set_dst_block_size =
                    (rect.gob_blocks_in_y.ilog2() << 4) | (rect.gob_blocks_in_z.ilog2() << 8);
                state.set_dst_width = rect.surface_width as u32;
                state.set_dst_height = rows as u32;
                state.set_dst_depth = 1;
                state.set_dst_origin = rect.x as u32 | ((rect.y as u32) << 16);
                self.launch(CopyFlags::SRC_LINEAR);
            }

            pub(super) fn launch(&mut self, flags: CopyFlags) {
                let flags = flags | CopyFlags::MULTI_LINE_ENABLE;
                self.engine.dma_copy(
                    2 | flags.bits() as i32,
                    Some((&mut self.buffers, &mut self.textures)),
                );
            }
        }

        pub(super) fn take_calls(texture: &Texture<RecordingRenderer>) -> Vec<DataCall> {
            texture.with_host_texture(|host| host.expect("host").take_calls())
        }

        pub(super) fn info(
            address: u64,
            width: i32,
            height: i32,
            format_info: FormatInfo,
        ) -> TextureInfo {
            TextureInfo {
                gpu_address: address,
                width,
                height,
                depth_or_layers: 1,
                levels: 1,
                samples_in_x: 1,
                samples_in_y: 1,
                gob_blocks_in_y: 1,
                gob_blocks_in_z: 1,
                gob_blocks_in_tile_x: 1,
                target: Target::Texture2D,
                format_info,
                ..TextureInfo::default()
            }
        }

        pub(super) fn r8() -> FormatInfo {
            FormatInfo::new(Format::R8Unorm, 1, 1, 1, 1)
        }

        pub(super) fn picture(size: usize) -> Vec<u8> {
            (0..size).map(|i| (i % 251) as u8).collect()
        }

        #[test]
        fn rows_that_the_gpu_wrote_are_not_read_back_to_upload_them() {
            for pitch in [WIDTH, 128] {
                let mut f = Fixture::new();
                let target = f.add_texture(info(DST, WIDTH, HEIGHT, r8()));
                // The last row has no padding.
                let size = (pitch * (HEIGHT - 1) + WIDTH) as usize;
                let src = f.write_on_gpu(SRC, &picture(size));

                f.copy_to_surface(DST, WIDTH, HEIGHT, pitch);
                assert_eq!(
                    take_calls(&target),
                    [DataCall::CopyFromBuffer(src, 0, pitch)]
                );
                assert!(target.is_gpu_modified());
                assert_eq!(f.buffer_reads(), 0);
                // It is still up to the first access of the guest to get the data.
                assert!(f.buffers.is_range_modified(SRC, size as u64));
                assert_eq!(f.guest_data(SRC, size), vec![0; size]);
            }
        }

        /// The buffer may not have the data yet, unlike guest memory.
        #[test]
        fn rows_that_the_guest_wrote_are_uploaded_from_guest_memory() {
            let mut f = Fixture::new();
            let target = f.add_texture(info(DST, WIDTH, HEIGHT, r8()));
            f.buffers.create_buffer(SRC, SIZE as u64, BufferStage::Copy);
            f.memory.phys.write_untracked(SRC, &picture(SIZE));

            f.copy_to_surface(DST, WIDTH, HEIGHT, WIDTH);
            assert_eq!(take_calls(&target), [DataCall::Set(picture(SIZE))]);
            assert!(target.is_gpu_modified());
        }

        #[test]
        fn a_copy_that_fills_a_level_only_uploads_that() {
            for on_gpu in [false, true] {
                let mut f = Fixture::new();
                let mut chain = info(DST, WIDTH * 2, HEIGHT * 2, r8());
                chain.levels = 2;
                let level = DST + chain.calculate_size_info(0).get_mip_offset(1) as u64;
                let target = f.add_texture(chain);
                let expected = if on_gpu {
                    let src = f.write_on_gpu(SRC, &picture(SIZE));
                    DataCall::CopyFromBuffer(src, 1, WIDTH)
                } else {
                    f.memory.phys.write_untracked(SRC, &picture(SIZE));
                    DataCall::SetLevel(1, picture(SIZE))
                };

                f.copy_to_surface(level, WIDTH, HEIGHT, WIDTH);
                assert_eq!(take_calls(&target).last(), Some(&expected));
                assert!(target.is_gpu_modified());
                assert_eq!(f.buffer_reads(), 0);
            }
        }

        /// Those are copied as rows of blocks.
        #[test]
        fn compressed_textures_are_uploaded_too() {
            const ROW_BYTES: i32 = 128;
            const ROWS: i32 = 16;
            let mut f = Fixture::new();
            let bc1 = FormatInfo::new(Format::Bc1RgbaUnorm, 4, 4, 8, 4);
            let target = f.add_texture(info(DST, 64, 64, bc1));
            let blocks = picture((ROW_BYTES * ROWS) as usize);
            f.memory.phys.write_untracked(SRC, &blocks);

            f.copy_to_surface(DST, ROW_BYTES, ROWS, ROW_BYTES);
            assert_eq!(take_calls(&target), [DataCall::Set(blocks)]);
            assert!(target.is_gpu_modified());
        }

        #[test]
        fn readbacks_go_to_a_buffer() {
            let mut f = Fixture::new();
            let source = f.add_texture(info(SRC, WIDTH, HEIGHT, r8()));
            source.signal_modified();

            f.copy_to_rows();
            let calls = take_calls(&source);
            let [DataCall::CopyToBuffer(range, 0, 0, WIDTH)] = calls[..] else {
                panic!("{calls:?}");
            };
            let buffer = f
                .buffers
                .get_buffer(DST, SIZE as u64, BufferStage::Copy, false);
            assert_eq!(range.handle, buffer.handle());
            assert_eq!(range.offset as u64, DST - buffer.address());
            assert_eq!(range.size as usize, SIZE);
            assert!(f.buffers.is_range_modified(DST, SIZE as u64));
            // Which would have to be read back separately.
            assert!(!f.textures.has_overlap_range(DST, SIZE as u64));
        }

        /// The other rows may be needed by the next copy, so that is not a slice to copy.
        #[test]
        fn readbacks_of_a_part_get_the_data_from_the_texture() {
            const ROWS: usize = 8;
            let mut f = Fixture::new();
            let source = f.add_texture(info(SRC, WIDTH, HEIGHT, r8()));
            source.with_host_texture(|host| host.expect("host").set_data(picture(SIZE)));
            source.signal_modified();
            f.copy_to_rows();
            assert_eq!(f.guest_data(DST, SIZE), vec![0; SIZE]);
            f.buffers.flush_range(DST, SIZE as u64);
            take_calls(&source);

            f.engine.state.state_mut().line_count = ROWS as u32;
            f.launch(CopyFlags::DST_LINEAR);
            let calls = take_calls(&source);
            assert!(
                !calls
                    .iter()
                    .any(|call| matches!(call, DataCall::CopyToBuffer(..))),
                "{calls:?}"
            );
            let size = ROWS * WIDTH as usize;
            assert_eq!(f.guest_data(DST, size), picture(size));
        }

        #[test]
        fn readbacks_update_the_linear_texture_that_is_there() {
            let mut f = Fixture::new();
            let source = f.add_texture(info(SRC, WIDTH, HEIGHT, r8()));
            let target = f.add_texture(TextureInfo {
                is_linear: true,
                stride: WIDTH,
                ..info(DST, WIDTH, HEIGHT, r8())
            });
            source.with_host_texture(|host| host.expect("host").set_data(picture(SIZE)));
            source.signal_modified();
            take_calls(&source);

            f.copy_to_rows();
            assert_eq!(take_calls(&source), []);
            let shown = target.with_host_texture(|host| host.expect("host").get_data());
            assert_eq!(shown, picture(SIZE));
            assert!(target.is_gpu_modified());
            assert!(!f.buffers.is_range_modified(DST, SIZE as u64));
        }

        /// What a copy of a single line does.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Line {
            Plain,
            Clear,
            FromBlocks,
            ToBlocks,
        }

        impl Line {
            const ALL: [Self; 4] = [Self::Plain, Self::Clear, Self::FromBlocks, Self::ToBlocks];
            const CLEAR_VALUE: u32 = 0xA1B2_C3D4;

            /// Returns a fixture with only the page mapped as blocks that `self` needs, and
            /// what is copied in guest memory.
            fn fixture(self) -> Fixture {
                let f = Fixture::new();
                let blocks = match self {
                    Self::Plain | Self::Clear => None,
                    Self::FromBlocks => Some(SRC),
                    Self::ToBlocks => Some(DST),
                };
                if let Some(address) = blocks {
                    let page = address & !0xFFF;
                    let mm = f.engine.channel.memory_manager().expect("memory");
                    mm.map(page, page, 0x1000, PteKind::Generic16Bx2);
                }
                f.memory.phys.write_untracked(SRC, &Self::source());
                f
            }

            /// Differs from the [`picture`] everywhere.
            fn source() -> Vec<u8> {
                picture(SIZE).iter().map(|byte| !byte).collect()
            }

            /// Copies `size` bytes from [`SRC`] to `dst`.
            fn launch(self, f: &mut Fixture, dst: u64, size: u64) {
                let state = f.engine.state.state_mut();
                state.offset_in_lower = SRC as u32;
                state.offset_out_lower = dst as u32;
                let mut flags = CopyFlags::empty();
                if self == Self::Clear {
                    flags |= CopyFlags::REMAP_ENABLE;
                    state.line_length_in = (size / 4) as u32;
                    // One component of four bytes, which is constant A.
                    state.set_remap_components = 0x3_4444;
                    state.set_remap_const_a = Self::CLEAR_VALUE;
                } else {
                    state.line_length_in = size as u32;
                }
                f.engine.dma_copy(
                    2 | flags.bits() as i32,
                    Some((&mut f.buffers, &mut f.textures)),
                );
            }

            /// Applies what [`Self::launch`] does to `target`, the memory at [`DST`].
            fn apply(self, target: &mut [u8], dst: u64, size: u64) {
                let in_blocks =
                    |address| convert_gob_linear_to_block_linear_address(address, false) as usize;
                let source = Self::source();
                for i in 0..size {
                    let byte = match self {
                        Self::Clear => Self::CLEAR_VALUE.to_ne_bytes()[i as usize % 4],
                        Self::FromBlocks => source[in_blocks(SRC + i) - SRC as usize],
                        Self::Plain | Self::ToBlocks => source[i as usize],
                    };
                    let address = match self {
                        Self::ToBlocks => in_blocks(dst + i),
                        _ => (dst + i) as usize,
                    };
                    target[address - DST as usize] = byte;
                }
            }
        }

        impl Fixture {
            /// Adds a texture at [`DST`] whose contents guest memory does not have.
            fn add_drawn_texture(&mut self, height: i32) -> Arc<Texture<RecordingRenderer>> {
                let texture = self.add_texture(info(DST, WIDTH, height, r8()));
                let drawn = picture((WIDTH * height) as usize);
                texture.with_host_texture(|host| host.expect("host").set_data(drawn));
                texture.signal_modified();
                texture
            }

            fn bytes_read(&self) -> u64 {
                self.memory.bytes_read.load(Ordering::Relaxed)
            }
        }

        #[test]
        fn lines_keep_what_the_gpu_drew_around_them() {
            // Across both GOBs of a texture, within one of them, and within its only one.
            for (height, dst, size) in [
                (HEIGHT, DST + 0x180, 0x140),
                (HEIGHT, DST + 0x40, 0x80),
                (HEIGHT, DST + 0x200, 0x200),
                (8, DST + 0x80, 0x100),
            ] {
                let bytes = (WIDTH * height) as usize;
                let drawn = {
                    let mut f = Fixture::new();
                    f.add_drawn_texture(height);
                    f.textures.flush_overlapping_range(DST, bytes as u64);
                    f.guest_data(DST, bytes)
                };
                assert_ne!(drawn, vec![0; bytes]);

                for line in Line::ALL {
                    let mut f = line.fixture();
                    let texture = f.add_drawn_texture(height);
                    line.launch(&mut f, dst, size);
                    assert!(!texture.is_gpu_modified(), "{line:?} has newer data");
                    f.buffers.flush_range(DST, bytes as u64);

                    let mut expected = drawn.clone();
                    line.apply(&mut expected, dst, size);
                    let what = format!("{line:?} of {size:#x} bytes to {dst:#x}");
                    assert!(f.guest_data(DST, bytes) == expected, "{what}");
                }
            }
        }

        /// Copies of several rows that replace all of their destination do not read it.
        #[test]
        fn rows_keep_what_the_gpu_drew_around_them() {
            const ROW: usize = WIDTH as usize;
            const ROWS: usize = 4;
            const GOB: usize = ROW * 8;
            let drawn = {
                let mut f = Fixture::new();
                f.add_drawn_texture(HEIGHT);
                f.textures.flush_overlapping_range(DST, SIZE as u64);
                f.guest_data(DST, SIZE)
            };
            let source = Line::source();

            // Without padding in the source, and with it.
            for pitch in [ROW, 2 * ROW] {
                let mut f = Fixture::new();
                f.memory.phys.write_untracked(SRC, &source);
                let texture = f.add_drawn_texture(HEIGHT);
                let offset = 0x80;
                let state = f.engine.state.state_mut();
                state.offset_in_lower = SRC as u32;
                state.offset_out_lower = DST as u32 + offset as u32;
                state.pitch_in = pitch as u32;
                state.pitch_out = ROW as u32;
                state.line_length_in = ROW as u32;
                state.line_count = ROWS as u32;
                f.launch(CopyFlags::SRC_LINEAR | CopyFlags::DST_LINEAR);
                assert!(!texture.is_gpu_modified(), "pitch {pitch}");
                f.buffers.flush_range(DST, SIZE as u64);

                let mut expected = drawn.clone();
                let rows = expected[offset..].chunks_exact_mut(ROW).take(ROWS);
                for (row, source) in rows.zip(source.chunks(pitch)) {
                    row.copy_from_slice(&source[..ROW]);
                }
                assert!(f.guest_data(DST, SIZE) == expected, "pitch {pitch}");
            }

            // Between surfaces of one GOB with the same layout, for either GOB.
            for offset in [0, GOB] {
                let mut f = Fixture::new();
                f.memory.phys.write_untracked(SRC, &source);
                let texture = f.add_drawn_texture(HEIGHT);
                let state = f.engine.state.state_mut();
                state.offset_in_lower = SRC as u32;
                state.offset_out_lower = DST as u32 + offset as u32;
                state.line_length_in = ROW as u32;
                state.line_count = 8;
                (state.set_src_width, state.set_dst_width) = (ROW as u32, ROW as u32);
                (state.set_src_height, state.set_dst_height) = (8, 8);
                (state.set_src_depth, state.set_dst_depth) = (1, 1);
                f.launch(CopyFlags::empty());
                assert!(!texture.is_gpu_modified(), "GOB at {offset:#x}");
                f.buffers.flush_range(DST, SIZE as u64);

                let mut expected = drawn.clone();
                expected[offset..offset + GOB].copy_from_slice(&source[..GOB]);
                assert!(f.guest_data(DST, SIZE) == expected, "GOB at {offset:#x}");
            }
        }

        #[test]
        fn lines_keep_what_the_gpu_wrote_to_the_rest_of_their_blocks() {
            let (dst, size) = (DST + 0x90, 0x2A0);
            let mut f = Line::ToBlocks.fixture();
            f.write_on_gpu(DST, &picture(SIZE));
            Line::ToBlocks.launch(&mut f, dst, size);

            let mut expected = picture(SIZE);
            Line::ToBlocks.apply(&mut expected, dst, size);
            assert!(f.guest_data(DST, SIZE) == expected);
            assert!(!f.buffers.is_range_modified(DST, SIZE as u64));
        }

        /// Reading it back would be for nothing.
        #[test]
        fn lines_replace_a_whole_texture_without_a_flush() {
            let reads = |texture: &Texture<RecordingRenderer>| {
                texture.with_host_texture(|host| host.expect("host").reads())
            };
            for line in Line::ALL {
                for (size, flushes) in [(SIZE, 0), (SIZE - 0x10, 1)] {
                    let mut f = line.fixture();
                    let texture = f.add_drawn_texture(HEIGHT);
                    line.launch(&mut f, DST, size as u64);
                    assert!(!texture.is_gpu_modified());
                    assert_eq!(reads(&texture), flushes, "{line:?} of {size:#x} bytes");

                    f.buffers.flush_range(DST, SIZE as u64);
                    let mut expected = f.guest_data(DST, SIZE);
                    line.apply(&mut expected, DST, size as u64);
                    assert!(f.guest_data(DST, SIZE) == expected, "{line:?}");
                }
            }
        }

        #[test]
        fn lines_of_an_excessive_size_are_ignored() {
            for (line, size) in [
                (Line::Plain, MAX_COPY_BYTES + 1),
                (Line::Plain, u64::from(u32::MAX)),
                (Line::Clear, MAX_COPY_BYTES + 4),
                // The number of bytes does not fit in the register.
                (Line::Clear, u64::from(u32::MAX) * 4),
                (Line::FromBlocks, u64::from(u32::MAX)),
                (Line::ToBlocks, u64::from(u32::MAX)),
            ] {
                let mut f = line.fixture();
                let texture = f.add_drawn_texture(HEIGHT);
                let bytes_read = f.bytes_read();
                line.launch(&mut f, DST, size);
                assert!(texture.is_gpu_modified(), "{line:?}");
                assert!(!f.buffers.is_range_modified(DST, SIZE as u64));
                assert_eq!(f.guest_data(DST, SIZE), vec![0; SIZE]);
                assert_eq!(f.bytes_read(), bytes_read);
            }
        }

        #[test]
        fn malformed_surfaces_are_ignored() {
            type Change = fn(&mut DmaClassState);
            const COUNTS: [Change; 7] = [
                |s| s.line_length_in = u32::MAX,
                |s| s.line_length_in = 1 << 31,
                |s| s.line_length_in = 1 << 30,
                |s| s.line_count = u32::MAX,
                |s| s.line_count = 1 << 31,
                |s| s.line_count = i32::MAX as u32,
                |s| (s.line_length_in, s.line_count) = (1 << 16, 1 << 16),
            ];
            const TO_SURFACE: [Change; 10] = [
                |s| s.pitch_in = 1 << 31,
                |s| s.pitch_in = (1 << 31) + 1,
                |s| s.pitch_in = i32::MAX as u32,
                |s| s.set_dst_width = u32::MAX,
                |s| s.set_dst_width = i32::MAX as u32,
                |s| s.set_dst_height = 1 << 31,
                |s| s.set_dst_height = i32::MAX as u32,
                |s| s.set_dst_layer = u32::MAX,
                |s| s.set_dst_layer = i32::MAX as u32,
                |s| s.set_dst_block_size = 0xFF0,
            ];
            const TO_ROWS: [Change; 10] = [
                |s| s.pitch_out = 1 << 31,
                |s| s.pitch_out = (1 << 31) + 1,
                |s| s.pitch_out = i32::MAX as u32,
                |s| s.set_src_width = u32::MAX,
                |s| s.set_src_width = i32::MAX as u32,
                |s| s.set_src_height = 1 << 31,
                |s| s.set_src_height = i32::MAX as u32,
                |s| s.set_src_layer = u32::MAX,
                |s| s.set_src_layer = i32::MAX as u32,
                |s| s.set_src_block_size = 0xFF0,
            ];

            let check = |flags: CopyFlags, changes: &[Change]| {
                let mut f = Fixture::new();
                f.memory.phys.write_untracked(SRC, &picture(SIZE));
                if flags.contains(CopyFlags::SRC_LINEAR) {
                    f.copy_to_surface(DST, WIDTH, HEIGHT, WIDTH);
                } else {
                    f.copy_to_rows();
                }
                let copied = f.guest_data(DST, SIZE);
                assert_ne!(copied, vec![0; SIZE]);
                f.memory.phys.write_untracked(DST, &[0; SIZE]);

                let valid = *f.engine.state.state();
                let bytes_read = f.bytes_read();
                for (i, change) in COUNTS.iter().chain(changes).enumerate() {
                    change(f.engine.state.state_mut());
                    f.launch(flags);
                    assert_eq!(f.guest_data(DST, SIZE), vec![0; SIZE], "{i}");
                    assert_eq!(f.bytes_read(), bytes_read, "{i}");
                    *f.engine.state.state_mut() = valid;
                }
                // Only too much because there are 16 bytes per pixel.
                let state = f.engine.state.state_mut();
                (state.line_length_in, state.line_count) = (1 << 26, 2);
                state.set_remap_components = 0x0333_3210;
                f.launch(flags | CopyFlags::REMAP_ENABLE);
                assert_eq!(f.bytes_read(), bytes_read);

                *f.engine.state.state_mut() = valid;
                f.launch(flags);
                assert_eq!(f.guest_data(DST, SIZE), copied, "is not affected");
            };
            check(CopyFlags::SRC_LINEAR, &TO_SURFACE);
            check(CopyFlags::DST_LINEAR, &TO_ROWS);
        }

        /// The registers may still have what an earlier copy needed.
        #[test]
        fn rows_are_copied_whatever_the_unused_registers_hold() {
            for (rows, pitch) in [(HEIGHT, WIDTH), (1, i32::MAX), (1, i32::MIN + 1)] {
                for garbage in [i32::MAX as u32, 1 << 31, u32::MAX] {
                    let mut f = Fixture::new();
                    let size = (WIDTH * rows) as usize;
                    f.memory.phys.write_untracked(SRC, &picture(size));
                    let state = f.engine.state.state_mut();
                    state.offset_in_lower = SRC as u32;
                    state.offset_out_lower = DST as u32;
                    (state.pitch_in, state.pitch_out) = (pitch as u32, pitch as u32);
                    (state.line_length_in, state.line_count) = (WIDTH as u32, rows as u32);
                    state.set_src_width = garbage;
                    state.set_src_height = garbage;
                    state.set_src_layer = garbage;
                    state.set_src_block_size = garbage;
                    state.set_dst_width = garbage;
                    state.set_dst_height = garbage;
                    state.set_dst_layer = garbage;
                    state.set_dst_block_size = garbage;
                    f.launch(CopyFlags::SRC_LINEAR | CopyFlags::DST_LINEAR);
                    f.buffers.flush_range(DST, size as u64);
                    assert_eq!(f.guest_data(DST, size), picture(size), "{rows} {pitch}");
                }
            }
        }

        /// The texture does not have that yet, and must not replace it with older data.
        #[test]
        fn a_part_is_not_uploaded_directly_if_a_buffer_has_the_rest() {
            const TEXTURE: u64 = 0x4000;
            /// What the GPU wrote to is tracked by page, so the rest is one of its own.
            const REST: u64 = TEXTURE + 0x1000;
            const LENGTH: i32 = 128;
            const ROWS: i32 = 64;
            let mut f = Fixture::new();
            let target = f.add_texture(info(TEXTURE, LENGTH, ROWS, r8()));
            f.write_on_gpu(REST, &[2; 0x1000]);
            f.memory.phys.write_untracked(SRC, &[7; 0x1000]);

            let rect = DmaSubrect {
                surface_width: LENGTH,
                gob_blocks_in_y: 1,
                gob_blocks_in_z: 1,
                x: 0,
                y: 0,
                width: LENGTH,
                height: 8,
            };
            f.copy_to_subrect(TEXTURE, ROWS, &rect, LENGTH);
            assert_eq!(take_calls(&target), []);
            assert!(!target.is_gpu_modified());
            assert_eq!(f.guest_data(TEXTURE, 1024), [7; 1024]);
            assert!(f.buffers.is_range_modified(REST, 0x1000));
        }

        /// The start of the target is that of the texture, but the rest of it is not.
        #[test]
        fn a_part_that_is_mapped_elsewhere_is_not_uploaded_to_the_texture() {
            const TEXTURE: u64 = 0x4000;
            const ELSEWHERE: u64 = 0x9000;
            /// Two pages.
            const LENGTH: i32 = 128;
            const ROWS: i32 = 64;
            /// Where the GPU does not have anything else.
            const VA: u64 = 0x4_0000;
            let mut f = Fixture::new();
            let target = f.add_texture(info(TEXTURE, LENGTH, ROWS, r8()));
            f.memory.phys.write_untracked(SRC, &[7; 0x1000]);
            let mm = f.engine.channel.memory_manager().expect("memory manager");
            mm.map(TEXTURE, VA, 0x1000, PteKind::Pitch);
            mm.map(ELSEWHERE, VA + 0x1000, 0x1000, PteKind::Pitch);

            let rect = DmaSubrect {
                surface_width: LENGTH,
                gob_blocks_in_y: 1,
                gob_blocks_in_z: 1,
                x: 0,
                y: ROWS / 2,
                width: LENGTH,
                height: 8,
            };
            f.copy_to_subrect(VA, ROWS, &rect, LENGTH);
            assert_eq!(take_calls(&target), []);
            assert_eq!(f.guest_data(ELSEWHERE, 1024), [7; 1024]);
            assert_eq!(f.guest_data(TEXTURE + 0x1000, 1024), [0; 1024]);
        }

        /// Even if it is small.
        #[test]
        fn a_surface_that_is_overwritten_is_not_read() {
            const OTHER: u64 = DST + 0x1000;
            let mut f = Fixture::new();
            f.buffers.create_buffer(DST, 0x1800, BufferStage::Copy);
            f.write_on_gpu(DST, &[1; SIZE]);
            f.write_on_gpu(OTHER, &[2; SIZE]);
            f.memory.phys.write_untracked(SRC, &[7; SIZE]);

            let before = f.memory.bytes_read.load(Ordering::Relaxed);
            f.copy_to_surface(DST, WIDTH, HEIGHT, WIDTH);
            let bytes_read = f.memory.bytes_read.load(Ordering::Relaxed) - before;
            assert_eq!(bytes_read, SIZE as u64, "only the source");
            assert_eq!(f.buffer_reads(), 0);
            assert_eq!(f.guest_data(DST, SIZE), [7; SIZE]);
            assert!(!f.buffers.is_range_modified(DST, SIZE as u64));
            // What the GPU wrote elsewhere is not lost.
            assert!(f.buffers.is_range_modified(OTHER, SIZE as u64));
        }

        #[test]
        fn components_that_are_not_written_are_kept() {
            const DST: u64 = 0x8000;
            /// Large enough to look at the GOBs that are written to.
            const LENGTH: usize = 128;
            const TEXELS: usize = LENGTH * LENGTH;
            // One component to the first one of two, and none to the second.
            const COMPONENTS: u32 = (SetRemapComponentsDst::SrcX as u32)
                | ((SetRemapComponentsDst::NoWrite as u32) << 4)
                | (1 << 24);
            let mut f = Fixture::new();
            f.memory.phys.write_untracked(SRC, &vec![7; TEXELS]);
            f.memory.phys.write_untracked(DST, &vec![5; TEXELS * 2]);

            let state = f.engine.state.state_mut();
            state.set_remap_components = COMPONENTS;
            state.offset_in_lower = SRC as u32;
            state.offset_out_lower = DST as u32;
            state.pitch_in = LENGTH as u32;
            state.line_length_in = LENGTH as u32;
            state.line_count = LENGTH as u32;
            state.set_dst_width = LENGTH as u32;
            state.set_dst_height = LENGTH as u32;
            state.set_dst_depth = 1;
            f.launch(CopyFlags::SRC_LINEAR | CopyFlags::REMAP_ENABLE);
            assert!(f.guest_data(DST, TEXELS * 2) == [7, 5].repeat(TEXELS));
        }

        #[test]
        fn dma_subrect_texture_to_texture_uses_gpu_copy_slice_region() {
            const SRC_TEX: u64 = 0x2000;
            const DST_TEX: u64 = 0x6000;
            const BPP: i32 = 4;
            let rgba8 = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, BPP as u8, 4);
            let mut f = Fixture::new();
            let src_info = TextureInfo {
                gob_blocks_in_y: 2,
                ..info(SRC_TEX, 32, 32, rgba8)
            };
            let dst_info = TextureInfo {
                gob_blocks_in_y: 2,
                ..info(DST_TEX, 32, 32, rgba8)
            };
            let source = f.add_texture(src_info);
            let target = f.add_texture(dst_info);
            source.signal_modified();

            let state = f.engine.state.state_mut();
            state.offset_in_lower = SRC_TEX as u32;
            state.offset_out_lower = DST_TEX as u32;
            state.set_src_block_size = 2i32.ilog2() << 4;
            state.set_dst_block_size = 2i32.ilog2() << 4;
            state.set_src_width = (32 * BPP) as u32;
            state.set_src_height = 32;
            state.set_src_depth = 1;
            state.set_dst_width = (32 * BPP) as u32;
            state.set_dst_height = 32;
            state.set_dst_depth = 1;
            state.set_src_origin = ((4 * BPP) as u32) | (6u32 << 16);
            state.set_dst_origin = ((8 * BPP) as u32) | (10u32 << 16);
            state.line_length_in = (12 * BPP) as u32;
            state.line_count = 9;

            f.launch(CopyFlags::empty());
            assert_eq!(
                take_calls(&target),
                [DataCall::CopyToRegion(
                    ryujinx_graphics_gal::Extents2D::new(4, 6, 16, 15),
                    ryujinx_graphics_gal::Extents2D::new(8, 10, 20, 19),
                )]
            );
            assert!(target.is_gpu_modified());
            assert_eq!(f.buffer_reads(), 0);
        }

        #[test]
        fn dma_modified_linear_buffer_to_array_layer_uses_gpu_copy_from_buffer() {
            let mut f = Fixture::new();
            let array_info = TextureInfo {
                target: Target::Texture2DArray,
                depth_or_layers: 2,
                ..info(DST, WIDTH, HEIGHT, r8())
            };
            let target = f.add_texture(array_info);
            let src = f.write_on_gpu(SRC, &picture(SIZE));

            let state = f.engine.state.state_mut();
            state.offset_in_lower = SRC as u32;
            state.offset_out_lower = DST as u32;
            state.pitch_in = WIDTH as u32;
            state.line_length_in = WIDTH as u32;
            state.line_count = HEIGHT as u32;
            state.set_dst_width = WIDTH as u32;
            state.set_dst_height = HEIGHT as u32;
            state.set_dst_depth = 2;
            state.set_dst_layer = 1;
            f.launch(CopyFlags::SRC_LINEAR);

            assert_eq!(
                take_calls(&target),
                [DataCall::CopyFromBufferLayer(src, 1, 0, WIDTH)]
            );
            assert!(target.is_gpu_modified());
            assert_eq!(f.buffer_reads(), 0);
        }

        #[test]
        fn dma_partial_subrect_upload_reads_zero_copy_from_contiguous_backing() {
            const BPP: i32 = 4;
            const PITCH: i32 = 64;
            let rgba8 = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, BPP as u8, 4);
            let mut f = Fixture::new();
            let target = f.add_texture(TextureInfo {
                gob_blocks_in_y: 2,
                ..info(DST, 32, 32, rgba8)
            });
            let region = Rectangle::new(2, 3, 7, 5);
            let rows = picture((PITCH * region.height) as usize);
            let row_bytes = (region.width * BPP) as usize;
            let tight_rows: Vec<u8> = rows
                .chunks(PITCH as usize)
                .flat_map(|row| &row[..row_bytes])
                .copied()
                .collect();
            f.memory.phys.write_untracked(SRC, &rows);

            let rect = DmaSubrect {
                surface_width: 32 * BPP,
                gob_blocks_in_y: 2,
                gob_blocks_in_z: 1,
                x: region.x * BPP,
                y: region.y,
                width: region.width * BPP,
                height: region.height,
            };
            let before = f.memory.bytes_read.load(Ordering::Relaxed);
            f.copy_to_subrect(DST, 32, &rect, PITCH);
            let bytes_read = f.memory.bytes_read.load(Ordering::Relaxed) - before;
            assert_eq!(
                bytes_read, 0,
                "contiguous linear backing subrect upload must bypass DMA_SRC_SCRATCH"
            );
            assert_eq!(
                take_calls(&target),
                [DataCall::SetRegion(0, 0, region, tight_rows)]
            );
            assert!(target.is_gpu_modified());
        }

        /// A renderer that keeps track of how its textures get their data.
        pub(super) mod recording {
            use std::sync::{Arc, Mutex};

            use ryujinx_graphics_gal::{
                AdvancedBlendDescriptor, AntiAliasing, BackendRenderer, BlendDescriptor,
                BufferAccess, BufferAssignment, BufferHandle, BufferRange, Capabilities, ColorF,
                CompareOp, CounterType, DepthMode, DepthTestDescriptor, Extents2D, Extents2DF,
                Face, FrontFace, GraphicsDebugLevel, HardwareInfo, ImageArray, ImageCrop,
                IndexType, LogicalOp, MultisampleDescriptor, Origin, Pipeline, PolygonMode,
                PolygonModeMask, PrimitiveTopology, Rectangle, SamplerCreateInfo, ScalingFilter,
                ScreenCaptureImageInfo, ShaderInfo, ShaderSource, ShaderStage,
                StencilTestDescriptor, Texture, TextureArray, TextureCreateInfo, VSyncMode,
                VertexAttribDescriptor, VertexBufferDescriptor, Viewport, Window,
            };

            use crate::gpu_context::tests::{MockCounterEvent, MockProgram, MockSampler};

            #[derive(Clone, Debug, PartialEq, Eq)]
            pub enum DataCall {
                Set(Vec<u8>),
                /// Level and data.
                SetLevel(i32, Vec<u8>),
                /// Buffer, level and stride (layer 0).
                CopyFromBuffer(BufferRange, i32, i32),
                /// Buffer, non-zero layer, level and stride.
                CopyFromBufferLayer(BufferRange, i32, i32, i32),
                /// Buffer, layer, level and stride.
                CopyToBuffer(BufferRange, i32, i32, i32),
                /// Source and destination extents for a 1:1 GPU sub-rect copy.
                CopyToRegion(Extents2D, Extents2D),
                /// Layer, level, region and data.
                SetRegion(i32, i32, Rectangle<i32>, Vec<u8>),
            }

            #[derive(Default)]
            struct Contents {
                data: Vec<u8>,
                calls: Vec<DataCall>,
                /// How often the data was read back.
                reads: usize,
            }

            pub struct RecordingTexture {
                width: i32,
                height: i32,
                /// Shared with the views.
                contents: Arc<Mutex<Contents>>,
            }

            impl RecordingTexture {
                /// The calls since the last time.
                pub fn take_calls(&self) -> Vec<DataCall> {
                    std::mem::take(&mut self.contents.lock().unwrap().calls)
                }

                pub fn reads(&self) -> usize {
                    self.contents.lock().unwrap().reads
                }

                fn record(&self, call: DataCall) {
                    self.contents.lock().unwrap().calls.push(call);
                }
            }

            impl Texture for RecordingTexture {
                fn width(&self) -> i32 {
                    self.width
                }
                fn height(&self) -> i32 {
                    self.height
                }
                fn copy_to(&self, dest: &Self, _first_layer: i32, _first_level: i32) {
                    let data = self.get_data();
                    dest.contents.lock().unwrap().data = data;
                }
                fn copy_to_layer(
                    &self,
                    _dest: &Self,
                    _src_layer: i32,
                    _dst_layer: i32,
                    _src_level: i32,
                    _dst_level: i32,
                ) {
                }
                fn copy_to_region(
                    &self,
                    dest: &Self,
                    src_region: Extents2D,
                    dst_region: Extents2D,
                    _linear_filter: bool,
                ) {
                    dest.record(DataCall::CopyToRegion(src_region, dst_region));
                }
                fn copy_to_buffer(&self, range: BufferRange, layer: i32, level: i32, stride: i32) {
                    self.record(DataCall::CopyToBuffer(range, layer, level, stride));
                }
                fn supports_copy_from_buffer(&self) -> bool {
                    true
                }
                fn copy_from_buffer(
                    &self,
                    src: BufferRange,
                    layer: i32,
                    level: i32,
                    row_stride: i32,
                ) {
                    if layer == 0 {
                        self.record(DataCall::CopyFromBuffer(src, level, row_stride));
                    } else {
                        self.record(DataCall::CopyFromBufferLayer(src, layer, level, row_stride));
                    }
                }
                fn create_view(
                    &self,
                    info: TextureCreateInfo,
                    _first_layer: i32,
                    _first_level: i32,
                ) -> Self {
                    Self {
                        width: info.width,
                        height: info.height,
                        contents: Arc::clone(&self.contents),
                    }
                }
                fn get_data(&self) -> Vec<u8> {
                    let mut contents = self.contents.lock().unwrap();
                    contents.reads += 1;
                    contents.data.clone()
                }
                fn get_data_layer_level(&self, _layer: i32, _level: i32) -> Vec<u8> {
                    self.get_data()
                }
                fn set_data(&self, data: Vec<u8>) {
                    self.contents.lock().unwrap().data.clone_from(&data);
                    self.record(DataCall::Set(data));
                }
                fn set_data_layer_level(&self, data: Vec<u8>, _layer: i32, level: i32) {
                    self.record(DataCall::SetLevel(level, data));
                }
                fn set_data_region(
                    &self,
                    data: Vec<u8>,
                    layer: i32,
                    level: i32,
                    region: Rectangle<i32>,
                ) {
                    self.record(DataCall::SetRegion(layer, level, region, data));
                }
                fn set_storage(&self, _buffer: BufferRange) {}
                fn release(&self) {}
            }

            pub struct RecordingRenderer;
            pub struct RecordingPipeline;
            pub struct RecordingWindow;
            pub struct RecordingImageArray;
            pub struct RecordingTextureArray;

            impl Pipeline for RecordingPipeline {
                type Texture = RecordingTexture;
                type Sampler = MockSampler;
                type Program = MockProgram;
                type CounterEvent = MockCounterEvent;
                type ImageArray = RecordingImageArray;
                type TextureArray = RecordingTextureArray;

                fn barrier(&self) {}
                fn begin_transform_feedback(&self, _topology: PrimitiveTopology) {}
                fn clear_buffer(&self, _dest: BufferHandle, _offset: i32, _size: i32, _value: u32) {
                }
                fn clear_render_target_color(
                    &self,
                    _index: i32,
                    _layer: i32,
                    _layer_count: i32,
                    _component_mask: u32,
                    _color: ColorF,
                ) {
                }
                fn clear_render_target_depth_stencil(
                    &self,
                    _layer: i32,
                    _layer_count: i32,
                    _depth_value: f32,
                    _depth_mask: bool,
                    _stencil_value: i32,
                    _stencil_mask: i32,
                ) {
                }
                fn command_buffer_barrier(&self) {}
                fn copy_buffer(
                    &self,
                    _src: BufferHandle,
                    _dst: BufferHandle,
                    _src_offset: i32,
                    _dst_offset: i32,
                    _size: i32,
                ) {
                }
                fn dispatch_compute(&self, _groups_x: i32, _groups_y: i32, _groups_z: i32) {}
                fn draw(
                    &self,
                    _vertex_count: i32,
                    _instance_count: i32,
                    _first_vertex: i32,
                    _first_instance: i32,
                ) {
                }
                fn draw_indexed(
                    &self,
                    _index_count: i32,
                    _instance_count: i32,
                    _first_index: i32,
                    _first_vertex: i32,
                    _first_instance: i32,
                ) {
                }
                fn draw_indexed_indirect(&self, _indirect_buffer: BufferRange) {}
                fn draw_indexed_indirect_count(
                    &self,
                    _indirect_buffer: BufferRange,
                    _parameter_buffer: BufferRange,
                    _max_draw_count: i32,
                    _stride: i32,
                ) {
                }
                fn draw_indirect(&self, _indirect_buffer: BufferRange) {}
                fn draw_indirect_count(
                    &self,
                    _indirect_buffer: BufferRange,
                    _parameter_buffer: BufferRange,
                    _max_draw_count: i32,
                    _stride: i32,
                ) {
                }
                fn draw_texture(
                    &self,
                    _texture: &Self::Texture,
                    _sampler: &Self::Sampler,
                    _src_region: Extents2DF,
                    _dst_region: Extents2DF,
                ) {
                }
                fn end_transform_feedback(&self) {}
                fn set_alpha_test(&self, _enable: bool, _reference: f32, _op: CompareOp) {}
                fn set_blend_state_advanced(&self, _blend: AdvancedBlendDescriptor) {}
                fn set_blend_state(&self, _index: i32, _blend: BlendDescriptor) {}
                fn set_depth_bias(
                    &self,
                    _enables: PolygonModeMask,
                    _factor: f32,
                    _units: f32,
                    _clamp: f32,
                ) {
                }
                fn set_depth_clamp(&self, _clamp: bool) {}
                fn set_depth_mode(&self, _mode: DepthMode) {}
                fn set_depth_test(&self, _depth_test: DepthTestDescriptor) {}
                fn set_face_culling(&self, _enable: bool, _face: Face) {}
                fn set_front_face(&self, _front_face: FrontFace) {}
                fn set_index_buffer(&self, _buffer: BufferRange, _index_type: IndexType) {}
                fn set_image(&self, _stage: ShaderStage, _binding: i32, _texture: &Self::Texture) {}
                fn set_image_array(
                    &self,
                    _stage: ShaderStage,
                    _binding: i32,
                    _array: &Self::ImageArray,
                ) {
                }
                fn set_image_array_separate(
                    &self,
                    _stage: ShaderStage,
                    _set_index: i32,
                    _array: &Self::ImageArray,
                ) {
                }
                fn set_line_parameters(&self, _width: f32, _smooth: bool) {}
                fn set_logic_op_state(&self, _enable: bool, _op: LogicalOp) {}
                fn set_multisample_state(&self, _multisample: MultisampleDescriptor) {}
                fn set_patch_parameters(
                    &self,
                    _vertices: i32,
                    _outer_level: &[f32],
                    _inner_level: &[f32],
                ) {
                }
                fn set_point_parameters(
                    &self,
                    _size: f32,
                    _is_program_point_size: bool,
                    _enable_point_sprite: bool,
                    _origin: Origin,
                ) {
                }
                fn set_polygon_mode(&self, _front_mode: PolygonMode, _back_mode: PolygonMode) {}
                fn set_primitive_restart(&self, _enable: bool, _index: i32) {}
                fn set_primitive_topology(&self, _topology: PrimitiveTopology) {}
                fn set_program(&self, _program: &Self::Program) {}
                fn set_rasterizer_discard(&self, _discard: bool) {}
                fn set_render_target_color_masks(&self, _component_mask: &[u32]) {}
                fn set_render_targets(
                    &self,
                    _colors: &[Option<&Self::Texture>],
                    _depth_stencil: Option<&Self::Texture>,
                ) {
                }
                fn set_scissors(&self, _regions: &[Rectangle<i32>]) {}
                fn set_stencil_test(&self, _stencil_test: StencilTestDescriptor) {}
                fn set_storage_buffers(&self, _buffers: &[BufferAssignment]) {}
                fn set_texture_and_sampler(
                    &self,
                    _stage: ShaderStage,
                    _binding: i32,
                    _texture: &Self::Texture,
                    _sampler: Option<&Self::Sampler>,
                ) {
                }
                fn set_texture_array(
                    &self,
                    _stage: ShaderStage,
                    _binding: i32,
                    _array: &Self::TextureArray,
                ) {
                }
                fn set_texture_array_separate(
                    &self,
                    _stage: ShaderStage,
                    _set_index: i32,
                    _array: &Self::TextureArray,
                ) {
                }
                fn set_transform_feedback_buffers(&self, _buffers: &[BufferRange]) {}
                fn set_uniform_buffers(&self, _buffers: &[BufferAssignment]) {}
                fn set_user_clip_distance(&self, _index: i32, _enable_clip: bool) {}
                fn set_vertex_attribs(&self, _vertex_attribs: &[VertexAttribDescriptor]) {}
                fn set_vertex_buffers(&self, _vertex_buffers: &[VertexBufferDescriptor]) {}
                fn set_viewports(&self, _viewports: &[Viewport]) {}
                fn texture_barrier(&self) {}
                fn texture_barrier_tiled(&self) {}
                fn try_host_conditional_rendering_value(
                    &self,
                    _value: &Self::CounterEvent,
                    _compare: u64,
                    _is_equal: bool,
                ) -> bool {
                    false
                }
                fn try_host_conditional_rendering_event(
                    &self,
                    _value: &Self::CounterEvent,
                    _compare: &Self::CounterEvent,
                    _is_equal: bool,
                ) -> bool {
                    false
                }
                fn end_host_conditional_rendering(&self) {}
            }

            impl Window for RecordingWindow {
                type Texture = RecordingTexture;

                fn present(
                    &self,
                    _texture: &Self::Texture,
                    _crop: ImageCrop,
                    _swap_buffers: Box<dyn FnOnce() + Send>,
                ) {
                }
                fn set_size(&self, _width: i32, _height: i32) {}
                fn change_vsync_mode(&self, _mode: VSyncMode) {}
                fn set_anti_aliasing(&self, _anti_aliasing: AntiAliasing) {}
                fn set_scaling_filter(&self, _filter_type: ScalingFilter) {}
                fn set_scaling_filter_level(&self, _level: f32) {}
                fn set_color_space_passthrough(&self, _enabled: bool) {}
            }

            impl ImageArray for RecordingImageArray {
                type Texture = RecordingTexture;
                fn set_images(&self, _index: i32, _images: &[&Self::Texture]) {}
            }

            impl TextureArray for RecordingTextureArray {
                type Texture = RecordingTexture;
                type Sampler = MockSampler;
                fn set_samplers(&self, _index: i32, _samplers: &[&Self::Sampler]) {}
                fn set_textures(&self, _index: i32, _textures: &[&Self::Texture]) {}
            }

            impl BackendRenderer for RecordingRenderer {
                type Pipeline = RecordingPipeline;
                type Window = RecordingWindow;
                type Texture = RecordingTexture;
                type Program = MockProgram;
                type Sampler = MockSampler;
                type CounterEvent = MockCounterEvent;
                type ImageArray = RecordingImageArray;
                type TextureArray = RecordingTextureArray;
                type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

                fn prefer_threading(&self) -> bool {
                    false
                }
                fn pipeline(&self) -> &Self::Pipeline {
                    &RecordingPipeline
                }
                fn window(&self) -> &Self::Window {
                    &RecordingWindow
                }
                fn program_count(&self) -> u32 {
                    0
                }
                fn initialize(&mut self, _log_level: GraphicsDebugLevel) {}
                fn background_context_action(
                    &self,
                    _action: Box<dyn FnOnce() + Send>,
                    _always_background: bool,
                ) {
                }
                fn create_buffer(&self, _size: i32, _access: BufferAccess) -> BufferHandle {
                    BufferHandle::from_raw(0)
                }
                fn create_buffer_from_host(&self, _pointer: *const u8, _size: i32) -> BufferHandle {
                    BufferHandle::from_raw(0)
                }
                fn create_buffer_sparse(&self, _storage_buffers: &[BufferRange]) -> BufferHandle {
                    BufferHandle::from_raw(0)
                }
                fn create_image_array(&self, _size: i32, _is_buffer: bool) -> Self::ImageArray {
                    RecordingImageArray
                }
                fn create_program(
                    &self,
                    _shaders: &[ShaderSource],
                    _info: ShaderInfo,
                ) -> Self::Program {
                    MockProgram
                }
                fn create_sampler(&self, _info: SamplerCreateInfo) -> Self::Sampler {
                    MockSampler
                }
                fn create_texture(&self, info: TextureCreateInfo) -> Self::Texture {
                    RecordingTexture {
                        width: info.width,
                        height: info.height,
                        contents: Arc::default(),
                    }
                }
                fn create_texture_array(&self, _size: i32, _is_buffer: bool) -> Self::TextureArray {
                    RecordingTextureArray
                }
                fn prepare_host_mapping(&self, _address: usize, _size: u64) -> bool {
                    true
                }
                fn create_sync(&self, _id: u64, _strict: bool) {}
                fn delete_buffer(&self, _buffer: BufferHandle) {}
                fn get_buffer_data(
                    &self,
                    _buffer: BufferHandle,
                    _offset: i32,
                    _size: i32,
                ) -> Vec<u8> {
                    Vec::new()
                }
                fn get_capabilities(&self) -> Capabilities {
                    Capabilities {
                        supports_bc123_compression: true,
                        ..Capabilities::default()
                    }
                }
                fn get_current_sync(&self) -> u64 {
                    0
                }
                fn get_hardware_info(&self) -> HardwareInfo {
                    HardwareInfo {
                        gpu_vendor: String::new(),
                        gpu_model: String::new(),
                        gpu_driver: String::new(),
                    }
                }
                fn load_program_binary(
                    &self,
                    _program_binary: &[u8],
                    _has_fragment_shader: bool,
                    _info: ShaderInfo,
                ) -> Self::Program {
                    MockProgram
                }
                fn set_buffer_data(&self, _buffer: BufferHandle, _offset: i32, _data: &[u8]) {}
                fn update_counters(&self) {}
                fn pre_frame(&self) {}
                fn report_counter(
                    &self,
                    _counter_type: CounterType,
                    _divisor: f32,
                    _host_reserved: bool,
                ) -> Self::CounterEvent {
                    MockCounterEvent
                }
                fn reset_counter(&self, _counter_type: CounterType) {}
                fn wait_sync(&self, _id: u64) {}
                fn set_interrupt_action(&self, _action: Box<Self::InterruptAction>) {}
                fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
                    None
                }
            }
        }
    }
}
