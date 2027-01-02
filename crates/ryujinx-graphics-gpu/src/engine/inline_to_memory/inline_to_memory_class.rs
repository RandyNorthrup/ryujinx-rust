// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Inline-to-Memory engine class.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.InlineToMemory.InlineToMemoryClass`.
//!
//! Receives data pushed word-by-word from the GPU FIFO and performs
//! DMA copies to GPU virtual memory. Supports both linear and
//! block-linear destination layouts.

use std::sync::Arc;

use ryujinx_common::utilities::bit_utils::align_up;
use ryujinx_graphics_device::DeviceState;
use ryujinx_graphics_gal::{Rectangle, Renderer, Texture as GalTexture};
use ryujinx_graphics_texture::GOB_HEIGHT;
use ryujinx_graphics_texture::offset_calculator::OffsetCalculator;
use ryujinx_memory::range::AddressRange;

use super::inline_to_memory_class_state::InlineToMemoryClassState;
use crate::engine::dma::dma_class::CopySurface;
use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::gpu_channel::GpuChannel;
use crate::gpu_context::GpuContext;
use crate::image::texture_cache::TextureCache;
use crate::memory::{BufferCache, MemoryManager, PTE_UNMAPPED};

/// Maximum bytes of a transfer, all of which are buffered (safety guard, 64 MiB). Only
/// malformed commands ask for more.
const MAX_TRANSFER_BYTES: u64 = 64 * 1024 * 1024;
/// Bytes of a line that are always contiguous in a block-linear surface.
const SECTOR_BYTES: usize = 16;

/// Register byte offsets for fields that trigger handler callbacks.
pub(crate) mod offsets {
    /// Launch DMA register.
    pub const LAUNCH_DMA: i32 = 0x1B0;
    /// Load inline data register.
    pub const LOAD_INLINE_DATA: i32 = 0x1B4;
}

/// Inline-to-Memory engine class.
///
/// Receives words of data one at a time via [`load_inline_data`](Self::load_inline_data)
/// and, once the transfer size is reached, copies the data to the GPU
/// virtual address configured by `launch_dma`.
pub struct InlineToMemoryClass<R: Renderer> {
    /// Shared GPU context.
    context: Arc<GpuContext<R>>,
    /// GPU channel this engine is bound to.
    channel: Arc<GpuChannel>,
    /// Backing register state.
    state: DeviceState<InlineToMemoryClassState>,
    /// Where finished transfers are recorded.
    guest_writes: Arc<GuestWriteJournal>,
    /// Physical page of the last transfer that no cached texture overlaps, and
    /// the [`TextureCache::generation`] this was found at.
    last_non_texture_page: Option<(u64, u64)>,

    // -- Transfer state --
    /// Whether the destination layout is linear.
    is_linear: bool,
    /// Current write offset into the buffer (in words).
    offset: usize,
    /// Total transfer size in bytes (aligned to 4).
    size: usize,

    /// Destination GPU virtual address.
    dst_gpu_va: u64,
    /// Destination origin X in bytes.
    dst_x: i32,
    /// Destination origin Y in samples.
    dst_y: i32,
    /// Destination width.
    dst_width: i32,
    /// Destination height.
    dst_height: i32,
    /// Destination stride (pitch) in bytes.
    dst_stride: i32,
    /// GOB blocks in Y for block-linear layout.
    dst_gob_blocks_in_y: i32,
    /// GOB blocks in Z for block-linear layout.
    dst_gob_blocks_in_z: i32,
    /// Line length in bytes.
    line_length_in: i32,
    /// Number of lines.
    line_count: i32,
    /// Whether the transfer is complete.
    finished: bool,
    /// Transfer data buffer (words).
    buffer: Vec<i32>,
}

impl<R: Renderer + 'static> InlineToMemoryClass<R> {
    /// Creates a new Inline-to-Memory engine instance.
    ///
    /// If `initialize_state` is `true`, the internal `DeviceState` is
    /// created fresh. Set to `false` when this engine is embedded inside
    /// another engine (e.g. `ThreedClass`) that manages its own register state.
    pub fn new(
        context: Arc<GpuContext<R>>,
        channel: Arc<GpuChannel>,
        _initialize_state: bool,
    ) -> Self {
        // NOTE: In C#, `initializeState` controls whether DeviceState callbacks
        // are registered. In Rust we handle offsets in `write()` directly,
        // so the flag only documents intent.
        Self {
            context,
            channel,
            state: DeviceState::new(),
            guest_writes: Arc::default(),
            last_non_texture_page: None,
            is_linear: false,
            offset: 0,
            size: 0,
            dst_gpu_va: 0,
            dst_x: 0,
            dst_y: 0,
            dst_width: 0,
            dst_height: 0,
            dst_stride: 0,
            dst_gob_blocks_in_y: 0,
            dst_gob_blocks_in_z: 0,
            line_length_in: 0,
            line_count: 0,
            finished: true,
            buffer: Vec::new(),
        }
    }

    /// Creates a new standalone Inline-to-Memory engine instance.
    pub fn new_standalone(context: Arc<GpuContext<R>>, channel: Arc<GpuChannel>) -> Self {
        Self::new(context, channel, true)
    }

    /// Records finished transfers in `guest_writes` from now on.
    pub fn share_guest_writes(&mut self, guest_writes: Arc<GuestWriteJournal>) {
        self.guest_writes = guest_writes;
    }

    /// Reads a register value at the given byte offset.
    #[must_use]
    pub fn read(&self, offset: i32) -> i32 {
        self.state.read(offset)
    }

    /// Writes a register value at the given byte offset (standalone without
    /// GPU buffer/texture caches; used by unit tests).
    ///
    /// Triggers `LaunchDma` or `LoadInlineData` handling for the
    /// corresponding offsets.
    pub fn write(&mut self, offset: i32, data: i32) {
        self.state.write(offset, data);

        match offset {
            offsets::LAUNCH_DMA => self.launch_dma(data),
            offsets::LOAD_INLINE_DATA => self.load_inline_data_word(data, None),
            _ => {}
        }
    }

    /// Writes a register value at the given byte offset, keeping GPU buffer
    /// and texture caches coherent when inline transfers finish.
    pub fn write_with_caches(
        &mut self,
        offset: i32,
        data: i32,
        buffer_cache: &mut BufferCache,
        texture_cache: &mut TextureCache<R>,
    ) {
        self.state.write(offset, data);

        match offset {
            offsets::LAUNCH_DMA => self.launch_dma(data),
            offsets::LOAD_INLINE_DATA => {
                self.load_inline_data_word(data, Some((buffer_cache, texture_cache)));
            }
            _ => {}
        }
    }

    /// Launches Inline-to-Memory DMA transfer using the current register state.
    pub fn launch_dma_from_state(&mut self, state: &InlineToMemoryClassState, argument: i32) {
        self.launch_dma_inner(state, argument);
    }

    /// Pushes a block of inline data words to the engine (standalone).
    pub fn load_inline_data(&mut self, data: &[i32]) {
        self.load_inline_data_inner(data, None);
    }

    /// Pushes a block of inline data words to the engine, keeping GPU buffer
    /// and texture caches coherent when the transfer finishes.
    pub fn load_inline_data_with_caches(
        &mut self,
        data: &[i32],
        buffer_cache: &mut BufferCache,
        texture_cache: &mut TextureCache<R>,
    ) {
        self.load_inline_data_inner(data, Some((buffer_cache, texture_cache)));
    }

    fn load_inline_data_inner(
        &mut self,
        data: &[i32],
        caches: Option<(&mut BufferCache, &mut TextureCache<R>)>,
    ) {
        if self.finished {
            return;
        }

        let copy_size = data.len().min(self.buffer.len() - self.offset);
        self.buffer[self.offset..self.offset + copy_size].copy_from_slice(&data[..copy_size]);
        self.offset += copy_size;

        if self.offset * 4 >= self.size {
            self.finish_transfer(caches);
        }
    }

    // -----------------------------------------------------------------------
    // Private
    // -----------------------------------------------------------------------

    /// Handles the `LaunchDma` register write using the backing state.
    fn launch_dma(&mut self, argument: i32) {
        // Copy state to satisfy borrow checker (can't borrow &self.state.state()
        // while also passing &mut self to launch_dma_inner).
        let state = *self.state.state();
        self.launch_dma_inner(&state, argument);
    }

    /// Core `LaunchDma` logic, usable with either owned or external state.
    fn launch_dma_inner(&mut self, state: &InlineToMemoryClassState, argument: i32) {
        self.is_linear = (argument & 1) != 0;
        self.offset = 0;

        let line_length = state.line_length_in;
        let line_count = state.line_count;

        let dst_gpu_va =
            ((u64::from(state.offset_out_upper) & 0x1_FFFF) << 32) | u64::from(state.offset_out);

        self.dst_gpu_va = dst_gpu_va;
        self.dst_x = state.set_dst_origin_bytes_x_v();
        self.dst_y = state.set_dst_origin_samples_y_v();
        self.dst_width = state.set_dst_width as i32;
        self.dst_height = state.set_dst_height as i32;
        self.dst_stride = state.pitch_out as i32;
        // The enums of these do not have all values that the guest can set.
        self.dst_gob_blocks_in_y = 1 << ((state.set_dst_block_size >> 4) & 0xF);
        self.dst_gob_blocks_in_z = 1 << ((state.set_dst_block_size >> 8) & 0xF);
        self.line_length_in = line_length as i32;
        self.line_count = line_count as i32;

        // C# calculates: AlignUp(LineLengthIn, 4) * LineCount  (in bytes)
        // then count = size / 4 (in words)
        let size = u64::from(line_length)
            .next_multiple_of(4)
            .checked_mul(u64::from(line_count))
            .filter(|&size| size <= MAX_TRANSFER_BYTES)
            .filter(|_| self.is_single_line() || self.surface().is_valid());
        if size.is_none() {
            tracing::warn!(
                target: "gpu",
                "ignored inline transfer of {line_count:#x} lines of {line_length:#x} bytes to {dst_gpu_va:#x} ({:?})",
                self.surface()
            );
        }
        self.size = size.unwrap_or(0) as usize;
        let count = self.size / 4;

        if self.buffer.len() < count {
            self.buffer.resize(count, 0);
        }
        // There is no data to wait for if it is empty or ignored.
        self.finished = count == 0;
    }

    /// Whether only a single range of memory is written.
    const fn is_single_line(&self) -> bool {
        self.is_linear && self.line_count == 1
    }

    /// Returns where the transfer goes to. Pixels are bytes.
    const fn surface(&self) -> CopySurface {
        CopySurface {
            is_linear: self.is_linear,
            stride: self.dst_stride,
            width: self.dst_width,
            height: self.dst_height,
            gob_blocks_in_y: self.dst_gob_blocks_in_y,
            gob_blocks_in_z: self.dst_gob_blocks_in_z,
            bytes_per_pixel: 1,
            x: self.dst_x,
            y: self.dst_y,
            layer: 0,
            x_count: self.line_length_in,
            y_count: self.line_count,
        }
    }

    /// Handles a single word of inline data.
    fn load_inline_data_word(
        &mut self,
        argument: i32,
        caches: Option<(&mut BufferCache, &mut TextureCache<R>)>,
    ) {
        if self.finished {
            return;
        }

        if self.offset < self.buffer.len() {
            self.buffer[self.offset] = argument;
            self.offset += 1;
        }

        if self.offset * 4 >= self.size {
            self.finish_transfer(caches);
        }
    }

    /// Performs the actual data copy once all inline data has been received.
    fn finish_transfer(&mut self, caches: Option<(&mut BufferCache, &mut TextureCache<R>)>) {
        let mm = match self.channel.memory_manager() {
            Some(mm) => mm,
            None => return,
        };

        // Reinterpret the i32 buffer as bytes.
        let word_count = self.size / 4;
        let data: &[u8] = bytemuck_cast_slice(&self.buffer[..word_count], self.size);

        if self.is_single_line() {
            // Fast path: single linear line.
            let has_caches = caches.is_some();
            let len = self.line_length_in as usize;
            let dst_gpu_va = self.dst_gpu_va;
            mm.write_tracked_resource(dst_gpu_va, &data[..len]);
            let len = len as u64;
            if len != 0 && (dst_gpu_va ^ dst_gpu_va.wrapping_add(len - 1)) < 0x1000 {
                // Constants uploaded ahead of a draw or dispatch: within a page, so
                // that one translation serves everything below.
                let address = mm.translate(dst_gpu_va);
                if address != PTE_UNMAPPED {
                    if let Some((buffer_cache, texture_cache)) = caches {
                        buffer_cache.force_dirty_range(address, len);
                        self.invalidate_textures_in_page(address, len, texture_cache);
                    }
                    self.guest_writes.record(address, len);
                }
            } else {
                if let Some((buffer_cache, texture_cache)) = caches {
                    let range = mm.get_physical_regions(dst_gpu_va, len);
                    for i in 0..range.count() {
                        let sub = range.get_sub_range(i);
                        if sub.address() != PTE_UNMAPPED {
                            buffer_cache.force_dirty_range(sub.address(), sub.size());
                            texture_cache.invalidate_overlapping_range(sub.address(), sub.size());
                        }
                    }
                }
                self.guest_writes.record_gpu_va(&mm, dst_gpu_va, len);
            }
            // When caches were supplied, `force_dirty_range`, `write_tracked_resource`
            // (Pool precise action), texture invalidation, and `guest_writes.record`
            // already notified every affected consumer without churning global `cur_seq`.
            if !has_caches {
                self.guest_writes.advance_sequence(&self.context);
            }
        } else {
            // Block-linear (or multi-line linear) path.
            // Try direct texture region upload for block-linear destinations
            // (C# InlineToMemoryClass.cs:186-209).
            if !self.is_linear {
                if let Some((_, ref texture_cache)) = caches {
                    if let Some(target) = texture_cache.find_texture_for_dma(
                        &mm,
                        self.dst_gpu_va,
                        1,
                        self.dst_stride,
                        self.dst_height,
                        self.line_length_in,
                        self.line_count,
                        self.is_linear,
                        self.dst_gob_blocks_in_y,
                        self.dst_gob_blocks_in_z,
                    ) {
                        let target_info = target.info();
                        let bpp = i32::from(target_info.format_info.bytes_per_pixel).max(1);
                        let host_compatible =
                            !crate::image::texture_compatibility::is_format_host_incompatible(
                                &target_info,
                                self.context.capabilities(),
                                false,
                            );
                        if host_compatible
                            && !target_info.format_info.is_compressed()
                            && (target.scale_factor() - 1.0).abs() <= f32::EPSILON
                            && self.dst_x % bpp == 0
                            && self.line_length_in % bpp == 0
                        {
                            // Inline-to-memory pushes each row 4-byte aligned (`align_up(line_length_in, 4)`),
                            // while `set_data_region` expects tightly packed rows of `line_length_in` bytes.
                            let row_bytes = self.line_length_in as usize;
                            let aligned_row = align_up(row_bytes, 4);
                            let line_count = self.line_count as usize;
                            let packed = if aligned_row == row_bytes {
                                data[..row_bytes.saturating_mul(line_count).min(data.len())]
                                    .to_vec()
                            } else {
                                let mut out =
                                    Vec::with_capacity(row_bytes.saturating_mul(line_count));
                                for row in 0..line_count {
                                    let start = row * aligned_row;
                                    let end = (start + row_bytes).min(data.len());
                                    if start < end {
                                        out.extend_from_slice(&data[start..end]);
                                    }
                                }
                                out
                            };
                            target.synchronize_memory();
                            let uploaded = target.with_host_texture(|host| {
                                if let Some(h) = host {
                                    h.set_data_region(
                                        packed,
                                        0,
                                        0,
                                        Rectangle::new(
                                            self.dst_x / bpp,
                                            self.dst_y,
                                            self.line_length_in / bpp,
                                            self.line_count,
                                        ),
                                    );
                                    true
                                } else {
                                    false
                                }
                            });
                            if uploaded {
                                target.signal_modified();
                                self.finished = true;
                                return;
                            }
                        }
                    }
                }
            }

            let Some(dst_calc) = self.surface().offset_calculator(self.context.is_ampere()) else {
                // Was checked at the launch.
                self.finished = true;
                return;
            };

            let (dst_base_offset, dst_total_size) = dst_calc.get_rectangle_range(
                self.dst_x,
                self.dst_y,
                self.line_length_in,
                self.line_count,
            );
            let dst_start_va = self.dst_gpu_va.wrapping_add(dst_base_offset as u64);

            // Flush any overlapping GPU-modified buffers/textures to guest memory
            // before applying a partial byte-level patch over them.
            if let Some((ref buffer_cache, ref texture_cache)) = caches {
                if dst_total_size > 0 {
                    let range = mm.get_physical_regions(dst_start_va, dst_total_size as u64);
                    for i in 0..range.count() {
                        let sub = range.get_sub_range(i);
                        if sub.address() != PTE_UNMAPPED {
                            buffer_cache.flush_range(sub.address(), sub.size());
                            texture_cache.flush_overlapping_range(sub.address(), sub.size());
                        }
                    }
                }
            }

            self.write_lines(&mm, &dst_calc, data);

            if let Some((buffer_cache, texture_cache)) = caches {
                if dst_total_size > 0 {
                    let range = mm.get_physical_regions(dst_start_va, dst_total_size as u64);
                    for i in 0..range.count() {
                        let sub = range.get_sub_range(i);
                        if sub.address() != PTE_UNMAPPED {
                            buffer_cache.force_dirty_range(sub.address(), sub.size());
                            texture_cache.invalidate_overlapping_range(sub.address(), sub.size());
                            self.guest_writes.record(sub.address(), sub.size());
                        }
                    }
                }
            } else {
                self.guest_writes.invalidate();
                self.guest_writes.advance_sequence(&self.context);
            }
        }

        self.finished = true;
    }

    /// Writes all lines in `data` to guest memory, with as few writes as possible.
    fn write_lines(&self, mm: &MemoryManager, dst_calc: &OffsetCalculator, data: &[u8]) {
        // Lines must be 4-byte aligned (data pushed one word at a time).
        let length = self.line_length_in as usize;
        let aligned_length = align_up(length, 4);
        let lines = (self.dst_y..).zip(data.chunks_exact(aligned_length));

        if self.is_linear {
            let write = |y, line: &[u8]| {
                let dst_offset = dst_calc.get_offset_xy(self.dst_x, y) as u64;
                mm.write(self.dst_gpu_va.wrapping_add(dst_offset), line);
            };
            if length == aligned_length && self.dst_stride == self.line_length_in {
                write(self.dst_y, data);
            } else {
                // In order, as they may overlap.
                for (y, line) in lines {
                    write(y, &line[..length]);
                }
            }
            return;
        }

        // Neighbors within a line are apart in memory, but what is between them belongs to
        // other lines of the same row of blocks.
        let block_height = self.dst_gob_blocks_in_y * GOB_HEIGHT;
        let head_length =
            (align_up(self.dst_x as usize, SECTOR_BYTES) - self.dst_x as usize).min(length);
        let mut sectors = Vec::new();
        for (y, line) in lines {
            if y % block_height == 0 {
                self.write_sectors(mm, &mut sectors);
            }
            let (head, rest) = line[..length].split_at(head_length);
            let mut x = self.dst_x;
            for sector in std::iter::once(head).chain(rest.chunks(SECTOR_BYTES)) {
                if !sector.is_empty() {
                    sectors.push((dst_calc.get_offset_xy(x, y), sector));
                    x += sector.len() as i32;
                }
            }
        }
        self.write_sectors(mm, &mut sectors);
    }

    /// Takes the data of `sectors`, which do not overlap, and writes it to their offsets.
    /// Contiguous ones are written at once.
    fn write_sectors(&self, mm: &MemoryManager, sectors: &mut Vec<(i32, &[u8])>) {
        sectors.sort_unstable_by_key(|&(offset, _)| offset);
        let mut joined = Vec::new();
        for run in sectors.chunk_by(|(offset, data), (next, _)| offset + data.len() as i32 == *next)
        {
            joined.clear();
            for (_, data) in run {
                joined.extend_from_slice(data);
            }
            mm.write(self.dst_gpu_va.wrapping_add(run[0].0 as u64), &joined);
        }
        sectors.clear();
    }

    /// Marks textures overlapping a written range within a physical page dirty.
    ///
    /// Consecutive uploads usually go to the same page of a ring buffer, which
    /// does not have to be looked up again until another texture is cached.
    fn invalidate_textures_in_page(
        &mut self,
        address: u64,
        size: u64,
        texture_cache: &TextureCache<R>,
    ) {
        let page = address >> 12;
        let key = Some((page, texture_cache.generation()));
        if self.last_non_texture_page == key {
            return;
        }
        if texture_cache.has_overlap_range(page << 12, 0x1000) {
            texture_cache.invalidate_overlapping_range(address, size);
        } else {
            self.last_non_texture_page = key;
        }
    }

    /// Provides read access to the backing state.
    #[must_use]
    pub const fn state(&self) -> &InlineToMemoryClassState {
        self.state.state()
    }

    /// Provides mutable access to the backing state.
    pub const fn state_mut(&mut self) -> &mut InlineToMemoryClassState {
        self.state.state_mut()
    }
}

/// Reinterpret `&[i32]` as `&[u8]`, returning at most `max_len` bytes.
///
/// # Safety
///
/// i32 and u8 have compatible alignment (u8 alignment is 1).
fn bytemuck_cast_slice(words: &[i32], max_len: usize) -> &[u8] {
    let byte_len = words.len() * 4;
    let len = byte_len.min(max_len);
    // SAFETY: i32 slice is always validly aligned for u8 reads.
    // The i32 values may be any bit pattern, which is fine for u8.
    let ptr = words.as_ptr().cast::<u8>();
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use crate::gpu_context::GpuContext;
    use crate::memory::MemoryManager;

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    use crate::memory::PhysicalMemoryOps;

    /// Simple physical memory mock backed by a byte array.
    struct MockPhysicalMem {
        data: std::sync::Mutex<Vec<u8>>,
        /// Number of writes.
        writes: Arc<AtomicUsize>,
    }

    impl MockPhysicalMem {
        fn new(size: usize) -> Self {
            Self {
                data: std::sync::Mutex::new(vec![0u8; size]),
                writes: Arc::default(),
            }
        }
    }

    impl PhysicalMemoryOps for MockPhysicalMem {
        fn read(&self, pa: u64, buf: &mut [u8]) {
            let d = self.data.lock().unwrap();
            let start = pa as usize;
            let end = (start + buf.len()).min(d.len());
            buf[..end - start].copy_from_slice(&d[start..end]);
        }

        fn read_tracked(&self, pa: u64, data: &mut [u8]) {
            self.read(pa, data);
        }

        fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
            let d = self.data.lock().unwrap();
            let start = pa as usize;
            let end = (start + size).min(d.len());
            d[start..end].to_vec()
        }

        fn write(&self, pa: u64, buf: &[u8]) {
            self.writes.fetch_add(1, Ordering::Relaxed);
            let mut d = self.data.lock().unwrap();
            let start = pa as usize;
            let end = (start + buf.len()).min(d.len());
            d[start..end].copy_from_slice(&buf[..end - start]);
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

        fn is_mapped(&self, pa: u64) -> bool {
            (pa as usize) < self.data.lock().unwrap().len()
        }
    }

    fn make_context() -> Arc<GpuContext<MockRenderer>> {
        use crate::graphics_config::GraphicsConfig;

        let config = GraphicsConfig::default();
        Arc::new(GpuContext::new(MockRenderer, config, Default::default()))
    }

    fn make_channel_with_mm(phys_mem_size: usize) -> (Arc<GpuChannel>, Arc<MemoryManager>) {
        let (channel, mm, _) = make_channel_counting_writes(phys_mem_size);
        (channel, mm)
    }

    /// Like [`make_channel_with_mm`], but also returns the number of writes to memory.
    fn make_channel_counting_writes(
        phys_mem_size: usize,
    ) -> (Arc<GpuChannel>, Arc<MemoryManager>, Arc<AtomicUsize>) {
        use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
        use crate::memory::PteKind;

        let device = Arc::new(GPFifoDevice::new());
        let channel = Arc::new(GpuChannel::new(device));

        let phys = Box::new(MockPhysicalMem::new(phys_mem_size));
        let writes = Arc::clone(&phys.writes);
        let mm = MemoryManager::new(phys);
        // Map VA 0x1000 -> PA 0x1000, 4 pages.
        mm.map(0x1000, 0x1000, 0x4000, PteKind::Pitch);
        let mm = Arc::new(mm);
        channel.bind_memory(mm.clone());

        (channel, mm, writes)
    }

    // -----------------------------------------------------------------------
    // Tests
    // -----------------------------------------------------------------------

    #[test]
    fn new_engine_has_default_state() {
        let ctx = make_context();
        let device = Arc::new(crate::engine::gpfifo::gpfifo_device::GPFifoDevice::new());
        let channel = Arc::new(GpuChannel::new(device));
        let engine = InlineToMemoryClass::<MockRenderer>::new(ctx, channel, true);

        assert!(!engine.is_linear);
        assert_eq!(engine.offset, 0);
        assert_eq!(engine.size, 0);
        assert!(engine.finished);
    }

    #[test]
    fn launch_dma_configures_transfer() {
        let ctx = make_context();
        let device = Arc::new(crate::engine::gpfifo::gpfifo_device::GPFifoDevice::new());
        let channel = Arc::new(GpuChannel::new(device));
        let mut engine = InlineToMemoryClass::<MockRenderer>::new(ctx, channel, true);

        // Configure state: 8 bytes per line, 1 line, linear.
        engine.state.state_mut().line_length_in = 8;
        engine.state.state_mut().line_count = 1;
        engine.state.state_mut().offset_out_upper = 0;
        engine.state.state_mut().offset_out = 0x1000;
        engine.state.state_mut().set_dst_width = 64;
        engine.state.state_mut().set_dst_height = 64;

        // Write to LaunchDma offset with linear bit set.
        engine.write(offsets::LAUNCH_DMA, 1);

        assert!(engine.is_linear);
        assert_eq!(engine.size, 8); // AlignUp(8, 4) * 1
        assert_eq!(engine.dst_gpu_va, 0x1000);
        assert!(!engine.finished);
    }

    #[test]
    fn load_inline_data_completes_linear_transfer() {
        let ctx = make_context();
        let (channel, mm) = make_channel_with_mm(0x10000);

        let mut engine = InlineToMemoryClass::<MockRenderer>::new(ctx, channel, true);

        // 4 bytes (1 word), linear, 1 line.
        engine.state.state_mut().line_length_in = 4;
        engine.state.state_mut().line_count = 1;
        engine.state.state_mut().offset_out = 0x1000;
        engine.write(offsets::LAUNCH_DMA, 1); // linear

        // Push 1 word.
        engine.write(offsets::LOAD_INLINE_DATA, 0x12345678_u32 as i32);

        assert!(engine.finished);

        // Read back from memory manager.
        let data = mm.get_span(0x1000, 4, false);
        let val = i32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
        assert_eq!(val, 0x12345678_u32 as i32);
    }

    #[test]
    fn multi_word_linear_transfer() {
        let ctx = make_context();
        let (channel, mm) = make_channel_with_mm(0x10000);

        let mut engine = InlineToMemoryClass::<MockRenderer>::new(ctx, channel, true);

        // 8 bytes (2 words), linear, 1 line.
        engine.state.state_mut().line_length_in = 8;
        engine.state.state_mut().line_count = 1;
        engine.state.state_mut().offset_out = 0x1000;
        engine.write(offsets::LAUNCH_DMA, 1);

        assert!(!engine.finished);

        // Push 2 words.
        engine.write(offsets::LOAD_INLINE_DATA, 0xAABBCCDD_u32 as i32);
        assert!(!engine.finished);
        engine.write(offsets::LOAD_INLINE_DATA, 0x11223344_u32 as i32);
        assert!(engine.finished);

        let data = mm.get_span(0x1000, 8, false);
        let w0 = i32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
        let w1 = i32::from_ne_bytes([data[4], data[5], data[6], data[7]]);
        assert_eq!(w0, 0xAABBCCDD_u32 as i32);
        assert_eq!(w1, 0x11223344_u32 as i32);
    }

    /// A finished upload advances the sequence number, but is recorded, so it does
    /// not cause another search for guest writes. Transfers that are not recorded
    /// do.
    #[test]
    fn only_recorded_transfers_avoid_a_search_for_guest_writes() {
        use crate::memory::buffer::tests_support::make_test_deps;

        let (renderer, phys, buffer_ctx) = make_test_deps(0x10000);
        let buffer_cache = BufferCache::new(renderer, phys, buffer_ctx);
        let ctx = make_context();
        let (channel, mm) = make_channel_with_mm(0x10000);
        let journal = Arc::new(GuestWriteJournal::default());
        let mut engine = InlineToMemoryClass::<MockRenderer>::new(Arc::clone(&ctx), channel, true);
        engine.share_guest_writes(Arc::clone(&journal));
        engine.state.state_mut().line_length_in = 8;
        engine.state.state_mut().line_count = 1;
        engine.state.state_mut().offset_out = 0x1000;
        engine.state.state_mut().set_dst_width = 64;
        engine.state.state_mut().set_dst_height = 8;

        let searched = journal.prepare_bda_sync(&ctx, &buffer_cache);
        for value in 1..4 {
            engine.write(offsets::LAUNCH_DMA, 1);
            // Word by word, as macros do.
            engine.write(offsets::LOAD_INLINE_DATA, value);
            engine.write(offsets::LOAD_INLINE_DATA, -value);
            assert_eq!(mm.get_span(0x1000, 4, false), value.to_le_bytes());
            assert_ne!(ctx.sequence_number(), searched);
            assert_eq!(journal.prepare_bda_sync(&ctx, &buffer_cache), searched);
        }

        engine.write(offsets::LAUNCH_DMA, 0);
        engine.load_inline_data(&[1, 2]);
        assert!(engine.finished);
        let current = ctx.sequence_number();
        assert_eq!(journal.prepare_bda_sync(&ctx, &buffer_cache), current);
    }

    /// Transfers of several lines are recorded as well, given that the caches are
    /// at hand.
    #[test]
    fn multi_line_transfers_are_recorded() {
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::physical_memory::tests::make_test_physical_memory;

        let (renderer, phys, buffer_ctx) = make_test_deps(0x10000);
        let mut buffer_cache = BufferCache::new(renderer, phys, buffer_ctx);
        let ctx = make_context();
        ctx.set_gpu_thread();
        let texture_memory = Arc::new(make_test_physical_memory(0x10000));
        let mut texture_cache = TextureCache::new(Arc::clone(&ctx), texture_memory);
        let (channel, mm) = make_channel_with_mm(0x10000);
        let journal = Arc::new(GuestWriteJournal::default());
        let mut engine = InlineToMemoryClass::<MockRenderer>::new(Arc::clone(&ctx), channel, true);
        engine.share_guest_writes(Arc::clone(&journal));
        engine.state.state_mut().line_length_in = 4;
        engine.state.state_mut().line_count = 2;
        engine.state.state_mut().offset_out = 0x1000;
        engine.state.state_mut().pitch_out = 0x40;
        engine.state.state_mut().set_dst_width = 64;
        engine.state.state_mut().set_dst_height = 8;

        let searched = journal.prepare_bda_sync(&ctx, &buffer_cache);
        engine.write(offsets::LAUNCH_DMA, 1);
        engine.load_inline_data_with_caches(&[1, 2], &mut buffer_cache, &mut texture_cache);
        assert!(engine.finished);
        assert_eq!(mm.get_span(0x1040, 4, false), 2i32.to_le_bytes());
        assert_eq!(ctx.sequence_number(), searched);
        assert_eq!(journal.prepare_bda_sync(&ctx, &buffer_cache), searched);
    }

    #[test]
    fn upload_looks_up_textures_once_per_page_until_another_is_cached() {
        use crate::image::{FormatInfo, TextureInfo, TextureSearchFlags};
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use ryujinx_graphics_gal::{DepthStencilMode, Format, SwizzleComponent, Target};
        use ryujinx_memory::range::MultiRange;

        let (renderer, phys, buffer_ctx) = make_test_deps(0x10000);
        let mut buffer_cache = BufferCache::new(renderer, phys, buffer_ctx);
        let ctx = make_context();
        ctx.set_gpu_thread();
        let texture_memory = Arc::new(make_test_physical_memory(0x10000));
        let mut texture_cache = TextureCache::new(Arc::clone(&ctx), texture_memory);
        let (channel, mm) = make_channel_with_mm(0x10000);
        let mut engine = InlineToMemoryClass::<MockRenderer>::new(ctx, channel, true);
        engine.state.state_mut().line_length_in = 4;
        engine.state.state_mut().line_count = 1;

        let mut upload = |va: u32, value: i32, texture_cache: &mut TextureCache<MockRenderer>| {
            engine.state.state_mut().offset_out = va;
            engine.write(offsets::LAUNCH_DMA, 1);
            engine.load_inline_data_with_caches(&[value], &mut buffer_cache, texture_cache);
            assert_eq!(mm.get_span(u64::from(va), 4, false), value.to_le_bytes());
            engine.last_non_texture_page
        };

        assert_eq!(upload(0x1010, 1, &mut texture_cache), Some((1, 0)));
        assert_eq!(upload(0x1020, 2, &mut texture_cache), Some((1, 0)));
        assert_eq!(upload(0x2FFC, 3, &mut texture_cache), Some((2, 0)));

        let info = TextureInfo {
            gpu_address: 0x2000,
            width: 16,
            height: 8,
            depth_or_layers: 1,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            ampere_gob: false,
            target: Target::Texture2D,
            format_info: FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let texture = texture_cache
            .find_or_create_texture(
                0x2000,
                info,
                TextureSearchFlags::NONE,
                Some(MultiRange::single(0x2000, 0x200)),
                0,
            )
            .expect("texture created");
        let generation = texture_cache.generation();
        assert_ne!(generation, 0);

        // Not on the texture, but in its page, which thus is not remembered.
        texture.signal_modified();
        assert_eq!(upload(0x2800, 4, &mut texture_cache), Some((2, 0)));
        assert!(texture.is_gpu_modified());
        // On the texture, right after an upload elsewhere.
        assert_eq!(upload(0x1000, 5, &mut texture_cache), Some((1, generation)));
        assert_eq!(upload(0x2100, 6, &mut texture_cache), Some((1, generation)));
        assert!(!texture.is_gpu_modified());
    }

    #[test]
    fn load_inline_data_block_ignores_after_finished() {
        let ctx = make_context();
        let device = Arc::new(crate::engine::gpfifo::gpfifo_device::GPFifoDevice::new());
        let channel = Arc::new(GpuChannel::new(device));
        let mut engine = InlineToMemoryClass::<MockRenderer>::new(ctx, channel, true);

        // Mark manually as finished.
        engine.finished = true;
        engine.load_inline_data(&[1, 2, 3]);
        // Should not panic or modify offset.
        assert_eq!(engine.offset, 0);
    }

    #[test]
    fn load_inline_data_span_single_copy() {
        let ctx = make_context();
        let (channel, mm) = make_channel_with_mm(0x10000);

        let mut engine = InlineToMemoryClass::<MockRenderer>::new(ctx, channel, true);

        // 8 bytes, linear, 1 line.
        engine.state.state_mut().line_length_in = 8;
        engine.state.state_mut().line_count = 1;
        engine.state.state_mut().offset_out = 0x1000;
        engine.write(offsets::LAUNCH_DMA, 1);

        // Push all at once via span.
        engine.load_inline_data(&[0xDEADBEEF_u32 as i32, 0xCAFEBABE_u32 as i32]);
        assert!(engine.finished);

        let data = mm.get_span(0x1000, 8, false);
        let w0 = u32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
        assert_eq!(w0, 0xDEADBEEF);
    }

    #[test]
    fn bytemuck_cast_slice_limits_length() {
        let words = [1i32, 2, 3];
        let bytes = bytemuck_cast_slice(&words, 5);
        assert_eq!(bytes.len(), 5);
    }

    #[test]
    fn launch_dma_upper_address_bits() {
        let ctx = make_context();
        let device = Arc::new(crate::engine::gpfifo::gpfifo_device::GPFifoDevice::new());
        let channel = Arc::new(GpuChannel::new(device));
        let mut engine = InlineToMemoryClass::<MockRenderer>::new(ctx, channel, true);

        engine.state.state_mut().line_length_in = 4;
        engine.state.state_mut().line_count = 1;
        engine.state.state_mut().offset_out_upper = 0xAB;
        engine.state.state_mut().offset_out = 0xCDEF0000;
        engine.write(offsets::LAUNCH_DMA, 1);

        assert_eq!(engine.dst_gpu_va, 0xAB_CDEF0000);
    }

    #[test]
    fn launch_dma_block_linear_mode() {
        let ctx = make_context();
        let device = Arc::new(crate::engine::gpfifo::gpfifo_device::GPFifoDevice::new());
        let channel = Arc::new(GpuChannel::new(device));
        let mut engine = InlineToMemoryClass::<MockRenderer>::new(ctx, channel, true);

        engine.state.state_mut().line_length_in = 16;
        engine.state.state_mut().line_count = 2;
        engine.state.state_mut().offset_out = 0x2000;
        // Block-linear: argument bit 0 = 0.
        engine.write(offsets::LAUNCH_DMA, 0);

        assert!(!engine.is_linear);
        assert_eq!(engine.size, 16 * 2); // AlignUp(16,4) * 2 = 32
    }

    #[test]
    fn unaligned_line_length_padded() {
        let ctx = make_context();
        let device = Arc::new(crate::engine::gpfifo::gpfifo_device::GPFifoDevice::new());
        let channel = Arc::new(GpuChannel::new(device));
        let mut engine = InlineToMemoryClass::<MockRenderer>::new(ctx, channel, true);

        // 5 bytes per line, 1 line -> AlignUp(5, 4) = 8, size = 8
        engine.state.state_mut().line_length_in = 5;
        engine.state.state_mut().line_count = 1;
        engine.write(offsets::LAUNCH_DMA, 1);

        assert_eq!(engine.size, 8);
    }

    #[test]
    fn malformed_transfers_are_ignored() {
        type Change = fn(&mut InlineToMemoryClassState);
        const SIZES: [Change; 9] = [
            |s| s.line_length_in = u32::MAX,
            |s| s.line_length_in = 1 << 31,
            |s| s.line_length_in = MAX_TRANSFER_BYTES as u32 + 1,
            |s| (s.line_length_in, s.line_count) = (u32::MAX, 1),
            |s| (s.line_length_in, s.line_count) = (1 << 31, 1),
            |s| (s.line_length_in, s.line_count) = (u32::MAX, u32::MAX),
            // The product is zero with 32 bits.
            |s| (s.line_length_in, s.line_count) = (1 << 16, 1 << 16),
            |s| s.line_count = u32::MAX,
            |s| s.line_count = 1 << 31,
        ];
        const LINEAR: [Change; 2] = [|s| s.pitch_out = 1 << 31, |s| s.pitch_out = i32::MAX as u32];
        const BLOCK_LINEAR: [Change; 7] = [
            |s| s.set_dst_width = u32::MAX,
            |s| s.set_dst_width = i32::MAX as u32,
            |s| s.set_dst_height = 1 << 31,
            |s| s.set_dst_height = i32::MAX as u32,
            |s| s.set_dst_block_size = 0x060,
            |s| s.set_dst_block_size = 0x600,
            |s| s.set_dst_block_size = 0xFF0,
        ];

        for (argument, changes) in [(1, &LINEAR[..]), (0, &BLOCK_LINEAR[..])] {
            let (channel, mm, writes) = make_channel_counting_writes(0x10000);
            let mut engine =
                InlineToMemoryClass::<MockRenderer>::new(make_context(), channel, true);
            let state = engine.state.state_mut();
            (state.line_length_in, state.line_count) = (16, 2);
            state.offset_out = 0x1000;
            state.pitch_out = 64;
            (state.set_dst_width, state.set_dst_height) = (64, 8);
            let valid = *state;

            for (i, change) in SIZES.iter().chain(changes).enumerate() {
                change(engine.state.state_mut());
                engine.write(offsets::LAUNCH_DMA, argument);
                assert!(engine.finished, "{argument} {i}");
                assert_eq!((engine.size, engine.buffer.capacity()), (0, 0));
                engine.load_inline_data(&[-1; 16]);
                engine.write(offsets::LOAD_INLINE_DATA, -1);
                assert_eq!(writes.load(Ordering::Relaxed), 0);
                *engine.state.state_mut() = valid;
            }

            engine.write(offsets::LAUNCH_DMA, argument);
            assert!(!engine.finished);
            engine.load_inline_data(&[0x0101_0101; 8]);
            assert!(engine.finished);
            assert_eq!(mm.get_span(0x1000, 16, false), [1; 16]);
        }
    }

    /// The registers may still have what an earlier transfer needed.
    #[test]
    fn linear_transfers_ignore_the_registers_of_others() {
        for lines in [1, 2] {
            let (channel, mm) = make_channel_with_mm(0x10000);
            let mut engine =
                InlineToMemoryClass::<MockRenderer>::new(make_context(), channel, true);
            let state = engine.state.state_mut();
            (state.line_length_in, state.line_count) = (8, lines);
            state.offset_out = 0x1000;
            // Not needed for a single line either.
            state.pitch_out = if lines == 1 { 1 << 31 } else { 8 };
            state.set_dst_width = i32::MAX as u32;
            state.set_dst_height = u32::MAX;
            state.set_dst_block_size = 0xFF0;
            engine.write(offsets::LAUNCH_DMA, 1);
            let words = lines as usize * 2;
            engine.load_inline_data(&vec![0x0202_0202; words]);
            assert!(engine.finished);
            assert_eq!(mm.get_span(0x1000, words * 4, false), vec![2; words * 4]);
        }
    }

    #[test]
    fn empty_transfers_do_not_wait_for_data() {
        let (channel, _, writes) = make_channel_counting_writes(0x10000);
        let mut engine = InlineToMemoryClass::<MockRenderer>::new(make_context(), channel, true);
        for argument in [0, 1] {
            for (length, lines) in [(0, 1), (0, 4), (4, 0), (0, 0), (0, u32::MAX)] {
                let state = engine.state.state_mut();
                (state.line_length_in, state.line_count) = (length, lines);
                engine.write(offsets::LAUNCH_DMA, argument);
                engine.load_inline_data(&[1, 2]);
                assert!(engine.finished);
            }
        }
        assert_eq!(writes.load(Ordering::Relaxed), 0);
    }

    /// Destination of a transfer of several lines.
    #[derive(Clone, Copy, Debug)]
    struct Lines {
        is_linear: bool,
        pitch: i32,
        width: i32,
        height: i32,
        gob_blocks_in_y: i32,
        x: i32,
        y: i32,
        length: i32,
        count: i32,
    }

    /// Checks all of guest memory after a transfer against a copy of each byte on its own,
    /// and returns the number of writes.
    fn check_lines(lines: Lines, is_ampere: bool) -> usize {
        use crate::memory::PteKind;

        const BASE: u64 = 0x1000;
        const MAPPED: usize = 0x20000;
        // Lines with a negative pitch go down from there.
        const DST: u64 = BASE + 0x2200;

        let ctx = make_context();
        ctx.set_ampere_mode(is_ampere);
        let (channel, mm, writes) = make_channel_counting_writes(0x40000);
        mm.map(BASE, BASE, MAPPED as u64, PteKind::Pitch);

        let aligned_length = align_up(lines.length as usize, 4);
        let data: Vec<u8> = (0..aligned_length * lines.count as usize)
            .map(|i| (i % 251) as u8 + 1)
            .collect();
        let calculator = OffsetCalculator::new_with_order(
            lines.width,
            lines.height,
            lines.pitch,
            lines.is_linear,
            lines.gob_blocks_in_y,
            1,
            1,
            is_ampere,
        );
        let mut expected = vec![0; MAPPED];
        for (y, line) in (lines.y..).zip(data.chunks(aligned_length)) {
            for (x, &byte) in (lines.x..lines.x + lines.length).zip(line) {
                let offset = i64::from(calculator.get_offset_xy(x, y));
                expected[((DST - BASE) as i64 + offset) as usize] = byte;
            }
        }

        let mut engine = InlineToMemoryClass::<MockRenderer>::new(ctx, channel, true);
        let state = engine.state.state_mut();
        state.line_length_in = lines.length as u32;
        state.line_count = lines.count as u32;
        state.offset_out = DST as u32;
        state.pitch_out = lines.pitch as u32;
        state.set_dst_width = lines.width as u32;
        state.set_dst_height = lines.height as u32;
        state.set_dst_block_size = lines.gob_blocks_in_y.ilog2() << 4;
        state.set_dst_origin_bytes_x = lines.x as u32;
        state.set_dst_origin_samples_y = lines.y as u32;
        engine.write(offsets::LAUNCH_DMA, i32::from(lines.is_linear));
        let words: Vec<i32> = data
            .chunks_exact(4)
            .map(|word| i32::from_ne_bytes(word.try_into().expect("word")))
            .collect();
        engine.load_inline_data(&words);
        assert!(engine.finished);
        let written = mm.get_span(BASE, MAPPED, false);
        assert!(written == expected, "{lines:?} ampere {is_ampere}");
        writes.load(Ordering::Relaxed)
    }

    #[test]
    fn multi_line_transfers_match_single_byte_copies() {
        for is_ampere in [false, true] {
            for (x, y) in [(0, 0), (16, 8), (5, 3), (30, 17)] {
                for length in [1, 3, 11, 16, 18, 64, 67, 128] {
                    for count in [1, 2, 9, 40] {
                        // The last one is too narrow for most of the lines.
                        for (gob_blocks_in_y, width) in [(1, 200), (2, 200), (16, 200), (2, 64)] {
                            let lines = Lines {
                                is_linear: false,
                                pitch: 0,
                                width,
                                height: 64,
                                gob_blocks_in_y,
                                x,
                                y,
                                length,
                                count,
                            };
                            check_lines(lines, is_ampere);
                        }
                    }
                }
            }
        }
        // Apart, contiguous with and without padding in the data, overlapping, and in
        // reverse order.
        for (pitch, length) in [
            (256, 60),
            (64, 64),
            (67, 67),
            (16, 40),
            (-64, 64),
            (-20, 33),
        ] {
            for (x, y) in [(0, 0), (5, 3)] {
                let lines = Lines {
                    is_linear: true,
                    pitch,
                    width: 0,
                    height: 0,
                    gob_blocks_in_y: 1,
                    x,
                    y,
                    length,
                    count: 9,
                };
                check_lines(lines, false);
            }
        }
    }

    #[test]
    fn contiguous_lines_are_written_at_once() {
        let whole = Lines {
            is_linear: false,
            pitch: 128,
            width: 128,
            height: 64,
            gob_blocks_in_y: 2,
            x: 0,
            y: 0,
            length: 128,
            count: 64,
        };
        for is_ampere in [false, true] {
            // Once per row of blocks.
            assert_eq!(check_lines(whole, is_ampere), 4);
            // The upper GOB of the blocks is apart from the next one.
            let upper_half = Lines { count: 8, ..whole };
            assert_eq!(check_lines(upper_half, is_ampere), 2);
        }

        let linear = Lines {
            is_linear: true,
            ..whole
        };
        assert_eq!(check_lines(linear, false), 1);
        let apart = Lines {
            pitch: 256,
            ..linear
        };
        assert_eq!(check_lines(apart, false), 64);
    }
}
