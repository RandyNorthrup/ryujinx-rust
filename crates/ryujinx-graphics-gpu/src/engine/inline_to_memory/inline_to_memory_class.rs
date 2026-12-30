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

use ryujinx_common::utilities::bit_utils::{align_down_i32, align_up};
use ryujinx_graphics_device::DeviceState;
use ryujinx_graphics_gal::{Rectangle, Renderer, Texture as GalTexture};
use ryujinx_graphics_texture::offset_calculator::OffsetCalculator;
use ryujinx_memory::range::AddressRange;

use super::inline_to_memory_class_state::InlineToMemoryClassState;
use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::gpu_channel::GpuChannel;
use crate::gpu_context::GpuContext;
use crate::image::texture_cache::TextureCache;
use crate::memory::{BufferCache, PTE_UNMAPPED};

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
        self.size = align_up(line_length as usize * 4, 4) / 4 * line_count as usize * 4;

        // C# calculates: AlignUp(LineLengthIn, 4) * LineCount  (in bytes)
        // then count = size / 4 (in words)
        let aligned_line = align_up(line_length as usize, 4);
        self.size = aligned_line * line_count as usize;
        let count = self.size / 4;

        if self.buffer.len() < count {
            self.buffer.resize(count, 0);
        }

        let dst_gpu_va =
            ((u64::from(state.offset_out_upper) & 0x1_FFFF) << 32) | u64::from(state.offset_out);

        self.dst_gpu_va = dst_gpu_va;
        self.dst_x = state.set_dst_origin_bytes_x_v();
        self.dst_y = state.set_dst_origin_samples_y_v();
        self.dst_width = state.set_dst_width as i32;
        self.dst_height = state.set_dst_height as i32;
        self.dst_stride = state.pitch_out as i32;
        self.dst_gob_blocks_in_y = 1 << (state.set_dst_block_size_height() as i32);
        self.dst_gob_blocks_in_z = 1 << (state.set_dst_block_size_depth() as i32);
        self.line_length_in = line_length as i32;
        self.line_count = line_count as i32;
        self.finished = false;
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

        if self.is_linear && self.line_count == 1 {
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

            let dst_calc = OffsetCalculator::new_with_order(
                self.dst_width,
                self.dst_height,
                self.dst_stride,
                self.is_linear,
                self.dst_gob_blocks_in_y,
                self.dst_gob_blocks_in_z,
                1, // bytes_per_pixel = 1 (byte-level addressing)
                self.context.is_ampere(),
            );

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

            let mut src_offset: usize = 0;

            for y in self.dst_y..self.dst_y + self.line_count {
                let x1 = self.dst_x;
                let x2 = self.dst_x + self.line_length_in;
                let x1_round = align_up(x1 as usize, 16) as i32;
                let x2_trunc = align_down_i32(x2, 16);

                let mut x = x1;

                // Byte-by-byte head (unaligned prefix before 16-byte boundary).
                if x1_round <= x2 {
                    while x < x1_round {
                        let dst_offset = dst_calc.get_offset_xy(x, y) as u64;
                        let dst_address = self.dst_gpu_va.wrapping_add(dst_offset);
                        if src_offset < data.len() {
                            mm.write(dst_address, &data[src_offset..=src_offset]);
                        }
                        x += 1;
                        src_offset += 1;
                    }
                }

                // 16-byte aligned middle.
                while x < x2_trunc {
                    let dst_offset = dst_calc.get_offset_xy(x, y) as u64;
                    let dst_address = self.dst_gpu_va.wrapping_add(dst_offset);
                    if src_offset + 16 <= data.len() {
                        mm.write(dst_address, &data[src_offset..src_offset + 16]);
                    }
                    x += 16;
                    src_offset += 16;
                }

                // Byte-by-byte tail.
                while x < x2 {
                    let dst_offset = dst_calc.get_offset_xy(x, y) as u64;
                    let dst_address = self.dst_gpu_va.wrapping_add(dst_offset);
                    if src_offset < data.len() {
                        mm.write(dst_address, &data[src_offset..=src_offset]);
                    }
                    x += 1;
                    src_offset += 1;
                }

                // Lines must be 4-byte aligned (data pushed one word at a time).
                let misalignment = self.line_length_in & 3;
                if misalignment != 0 {
                    src_offset += (4 - misalignment) as usize;
                }
            }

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
    }

    impl MockPhysicalMem {
        fn new(size: usize) -> Self {
            Self {
                data: std::sync::Mutex::new(vec![0u8; size]),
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
        use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
        use crate::memory::PteKind;

        let device = Arc::new(GPFifoDevice::new());
        let channel = Arc::new(GpuChannel::new(device));

        let phys = Box::new(MockPhysicalMem::new(phys_mem_size));
        let mm = MemoryManager::new(phys);
        // Map VA 0x1000 -> PA 0x1000, 4 pages.
        mm.map(0x1000, 0x1000, 0x4000, PteKind::Pitch);
        let mm = Arc::new(mm);
        channel.bind_memory(mm.clone());

        (channel, mm)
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
}
