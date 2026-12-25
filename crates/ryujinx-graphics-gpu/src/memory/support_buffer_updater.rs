// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Support buffer data updater.
//!
//! Wraps a [`BufferUpdater`] and a [`SupportBuffer`] to provide dirty-tracked
//! updates for render scales, viewport data, BGRA flags, alpha test settings,
//! and transform feedback offsets.

use crate::engine::types::SbDescriptor;
use crate::memory::bda_page_table::BdaPageTable;
use crate::memory::buffer_cache::BufferCache;
use crate::memory::buffer_updater::{BufferUpdater, get_element_mut};
use crate::memory::memory_manager::MemoryManager;
use ryujinx_graphics_gal::enums::BufferAccess;
use ryujinx_graphics_gal::{BufferHandle, Renderer};
use ryujinx_graphics_shader::constants::{
    FIELD_SIZE, RENDER_SCALE_MAX_COUNT, SupportBuffer, Vector4,
};
use std::mem;
use std::sync::Arc;

/// Size of one `i32` in bytes.
const SIZEOF_INT: i32 = mem::size_of::<i32>() as i32;

/// Support buffer data updater.
///
/// Tracks modifications to a [`SupportBuffer`] and uploads dirty regions
/// to the GPU via a [`BufferUpdater`].
pub struct SupportBufferUpdater {
    updater: BufferUpdater,
    data: SupportBuffer,
    bda_page_table: BdaPageTable,
    /// Streaming ring uploader for the Ampere (`NVC797`) hardware root table
    /// (`c[24..31]`, 8 x 256-byte push-constant blocks).
    root_table_updater: BufferUpdater,
    /// CPU mirror of the 8 Ampere hardware root tables (`2048` bytes), shared
    /// with its snapshots until the next write.
    root_table_data: Arc<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>,
    /// Selected Ampere root table index (`0..8`) from `NVC797_SET_ROOT_TABLE_SELECTOR`.
    root_table_index: usize,
    /// Current byte offset (`0..256`) within `root_table_index`, auto-incremented by
    /// `NVC797_LOAD_ROOT_TABLE`.
    root_table_offset: usize,
    /// Whether this channel has activated the Ampere root table (`is_ampere` or root-table writes).
    root_table_active: bool,
    /// Uniform buffer binding of the root table, resolved from the (immutable)
    /// host capabilities by the first upload.
    root_table_binding: Option<i32>,
    /// Reusable device-local scratch buffer backing compute shared memory when a
    /// shader requests more than the host's `maxComputeSharedMemorySize` (e.g. 48 KiB
    /// Switch 2 DLSS / MKW kernels on 32 KiB Intel Iris Xe).
    shared_mem_scratch_handle: BufferHandle,
    shared_mem_scratch_bda: u64,
    shared_mem_scratch_size: u64,
}

impl SupportBufferUpdater {
    /// Creates a new support buffer updater with default render scales of 1.0.
    #[must_use]
    pub fn new() -> Self {
        let default_scale = Vector4 {
            x: 1.0f32,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        };

        let mut me = Self {
            updater: BufferUpdater::new(),
            data: SupportBuffer {
                fragment_alpha_test: Vector4::default(),
                fragment_is_bgra: [Vector4::default(); 8],
                viewport_inverse: Vector4::default(),
                viewport_size: Vector4::default(),
                fragment_render_scale_count: Vector4::default(),
                render_scale: [default_scale; RENDER_SCALE_MAX_COUNT],
                tfe_offset: Vector4::default(),
                tfe_vertex_count: Vector4::default(),
                bda_page_table_addr: Vector4::default(),
                shared_mem_scratch_addr: Vector4::default(),
            },
            bda_page_table: BdaPageTable::new(),
            root_table_updater: BufferUpdater::new(),
            root_table_data: Arc::new([0u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]),
            root_table_index: 0,
            root_table_offset: 0,
            root_table_active: false,
            root_table_binding: None,
            shared_mem_scratch_handle: BufferHandle::NULL,
            shared_mem_scratch_bda: 0,
            shared_mem_scratch_size: 0,
        };
        me.dirty_render_scale(0, RENDER_SCALE_MAX_COUNT as i32);
        me
    }

    /// Returns the underlying buffer handle.
    #[must_use]
    pub const fn handle(&self) -> ryujinx_graphics_gal::BufferHandle {
        self.updater.handle()
    }

    // -- private dirty helpers --

    const fn dirty_fragment_render_scale_count(&mut self) {
        self.updater.mark_dirty(
            SupportBuffer::FRAGMENT_RENDER_SCALE_COUNT_OFFSET as i32,
            SIZEOF_INT,
        );
    }

    const fn dirty_generic_field<T>(&mut self, base_offset: usize, offset: i32, count: i32) {
        let elem_size = mem::size_of::<T>() as i32;
        self.updater
            .mark_dirty(base_offset as i32 + offset * elem_size, count * elem_size);
    }

    const fn dirty_render_scale(&mut self, offset: i32, count: i32) {
        self.dirty_generic_field::<Vector4<f32>>(
            SupportBuffer::GRAPHICS_RENDER_SCALE_OFFSET,
            offset,
            count,
        );
    }

    const fn dirty_fragment_is_bgra(&mut self, offset: i32, count: i32) {
        self.dirty_generic_field::<Vector4<i32>>(
            SupportBuffer::FRAGMENT_IS_BGRA_OFFSET,
            offset,
            count,
        );
    }

    // -- public API --

    /// Returns the currently configured output render target scale (`render_scale[0].x`).
    #[inline]
    #[must_use]
    pub const fn render_target_scale(&self) -> f32 {
        self.data.render_scale[0].x
    }

    /// Sets the scale of all output render targets.
    pub fn set_render_target_scale(&mut self, scale: f32) {
        if self.data.render_scale[0].x != scale {
            self.data.render_scale[0].x = scale;
            self.dirty_render_scale(0, 1);
        }
    }

    /// Updates the render scale for a shader input texture or image.
    pub fn update_render_scale(&mut self, index: usize, scale: f32) {
        if self.data.render_scale[1 + index].x != scale {
            self.data.render_scale[1 + index].x = scale;
            self.dirty_render_scale((1 + index) as i32, 1);
        }
    }

    /// Updates the render scale fragment count.
    pub const fn update_render_scale_fragment_count(
        &mut self,
        total_count: i32,
        fragment_count: i32,
    ) {
        if fragment_count != total_count
            && fragment_count != self.data.fragment_render_scale_count.x
        {
            self.data.fragment_render_scale_count.x = fragment_count;
            self.dirty_fragment_render_scale_count();
        }
    }

    /// Sets whether the format of a render target is BGRA.
    pub fn set_render_target_is_bgra(&mut self, index: usize, is_bgra: bool) {
        let current_is_bgra = self.data.fragment_is_bgra[index].x != 0;
        if current_is_bgra != is_bgra {
            self.data.fragment_is_bgra[index].x = i32::from(is_bgra);
            self.dirty_fragment_is_bgra(index as i32, 1);
        }
    }

    /// Sets whether a viewport has transform disabled.
    pub fn set_viewport_transform_disable(
        &mut self,
        viewport_width: f32,
        viewport_height: f32,
        scale: f32,
        disable_transform: bool,
    ) {
        let disable_transform_f = if disable_transform { 1.0f32 } else { 0.0f32 };
        if self.data.viewport_inverse.w != disable_transform_f || disable_transform {
            let new_inv = Vector4 {
                x: scale * 2.0 / viewport_width,
                y: scale * 2.0 / viewport_height,
                z: 1.0,
                w: disable_transform_f,
            };
            if self.data.viewport_inverse != new_inv {
                self.data.viewport_inverse = new_inv;
                self.updater.mark_dirty(
                    SupportBuffer::VIEWPORT_INVERSE_OFFSET as i32,
                    FIELD_SIZE as i32,
                );
            }
        }
    }

    /// Sets the viewport size.
    pub fn set_viewport_size(&mut self, viewport_width: f32, viewport_height: f32) {
        if self.data.viewport_size.x != viewport_width
            || self.data.viewport_size.y != viewport_height
        {
            self.data.viewport_size = Vector4 {
                x: viewport_width,
                y: viewport_height,
                z: 1.0,
                w: 0.0,
            };
            self.updater.mark_dirty(
                SupportBuffer::VIEWPORT_SIZE_OFFSET as i32,
                FIELD_SIZE as i32,
            );
        }
    }

    /// Sets the transform feedback buffer offset.
    pub fn set_tfe_offset(&mut self, buffer_index: usize, offset: i32) {
        let current = get_element_mut(&mut self.data.tfe_offset, buffer_index);
        if *current != offset {
            *current = offset;
            self.updater.mark_dirty(
                SupportBuffer::TFE_OFFSET_OFFSET as i32 + (buffer_index as i32) * SIZEOF_INT,
                SIZEOF_INT,
            );
        }
    }

    /// Sets the vertex count for transform feedback emulation.
    pub const fn set_tfe_vertex_count(&mut self, vertex_count: i32) {
        if self.data.tfe_vertex_count.x != vertex_count {
            self.data.tfe_vertex_count.x = vertex_count;
            self.updater
                .mark_dirty(SupportBuffer::TFE_VERTEX_COUNT_OFFSET as i32, SIZEOF_INT);
        }
    }

    /// Sets the 64-bit host `VkDeviceAddress` of the BDA 2-level page-table L1 directory.
    pub const fn set_bda_page_table_address(&mut self, addr: u64) {
        let lo = addr as u32;
        let hi = (addr >> 32) as u32;
        if self.data.bda_page_table_addr.x != lo || self.data.bda_page_table_addr.y != hi {
            self.data.bda_page_table_addr.x = lo;
            self.data.bda_page_table_addr.y = hi;
            self.updater.mark_dirty(
                SupportBuffer::BDA_PAGE_TABLE_ADDR_OFFSET as i32,
                FIELD_SIZE as i32,
            );
        }
    }

    /// Sets the per-RT 2-bit float blend zero-weight NaN guard mask (`SET_BLEND_FLOAT_OPTION`)
    /// packed into `bda_page_table_addr.z`.
    pub const fn set_blend_zero_mask(&mut self, mask: u32) {
        if self.data.bda_page_table_addr.z != mask {
            self.data.bda_page_table_addr.z = mask;
            self.updater.mark_dirty(
                SupportBuffer::BDA_PAGE_TABLE_ADDR_OFFSET as i32,
                FIELD_SIZE as i32,
            );
        }
    }

    /// Marks the Ampere hardware root table (`c[24..31]`) active so its initial
    /// zeroed 2048-byte UBO is uploaded and bound on the next `commit`.
    pub const fn ensure_root_table_initialized(&mut self) {
        if !self.root_table_active {
            self.root_table_active = true;
            self.root_table_updater
                .mark_dirty(0, crate::constants::AMPERE_ROOT_TABLE_BYTES as i32);
        }
    }

    /// Handles `NVC797_SET_ROOT_TABLE_SELECTOR` (`0x0504`): selects root table
    /// `bits[2:0]` (`0..8` -> `c[24..31]`) and byte offset `bits[15:8]` (`0..256`).
    pub const fn set_root_table_selector(&mut self, argument: u32) {
        self.ensure_root_table_initialized();
        self.root_table_index = (argument & 0x7) as usize;
        self.root_table_offset = ((argument >> 8) & 0xFC) as usize;
    }

    /// Handles `NVC797_LOAD_ROOT_TABLE` (`0x0508`): writes one 32-bit push-constant
    /// word to the selected Ampere root table and advances the byte offset by 4.
    pub fn load_root_table_word(&mut self, word: u32) {
        self.ensure_root_table_initialized();
        if self.root_table_offset + 4 <= crate::constants::AMPERE_ROOT_TABLE_STRIDE {
            let base = self.root_table_index * crate::constants::AMPERE_ROOT_TABLE_STRIDE
                + self.root_table_offset;
            let bytes = word.to_le_bytes();
            if self.root_table_data[base..base + 4] != bytes {
                Arc::make_mut(&mut self.root_table_data)[base..base + 4].copy_from_slice(&bytes);
                self.root_table_updater.mark_dirty(base as i32, 4);
            }
            self.root_table_offset += 4;
        }
    }

    /// Returns a snapshot of the 2048-byte Ampere hardware root table (`c[24..31]`)
    /// when active, or `None` when unused.
    ///
    /// Only takes another reference to the table. It is copied by the next write
    /// that finds the snapshot still alive.
    #[inline]
    #[must_use]
    pub fn root_table_snapshot(
        &self,
    ) -> Option<Arc<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>> {
        self.root_table_active
            .then(|| Arc::clone(&self.root_table_data))
    }

    /// Returns a zero-heap-allocation copy of the 2048-byte Ampere hardware root
    /// table (`c[24..31]`) when active, or `None` when unused.
    #[inline]
    #[must_use]
    pub fn root_table_copy(&self) -> Option<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]> {
        self.root_table_active.then(|| *self.root_table_data)
    }

    /// Reads one 32-bit word from the CPU mirror of the Ampere hardware root table
    /// (`c[24..31]`) at 32-bit word offset `word_offset` (`0..512`).
    #[must_use]
    pub fn read_root_table_word(&self, word_offset: i32) -> i32 {
        let Ok(word_idx) = usize::try_from(word_offset) else {
            return 0;
        };
        let byte_off = word_idx.saturating_mul(4);
        if byte_off + 4 > self.root_table_data.len() {
            return 0;
        }
        i32::from_le_bytes([
            self.root_table_data[byte_off],
            self.root_table_data[byte_off + 1],
            self.root_table_data[byte_off + 2],
            self.root_table_data[byte_off + 3],
        ])
    }

    /// Reads a storage-buffer descriptor from the CPU mirror of the Ampere hardware
    /// root table (`c[24..31]`) starting at 32-bit word offset `word_offset`.
    #[must_use]
    pub fn read_root_table_sb_descriptor(&self, word_offset: i32) -> SbDescriptor {
        SbDescriptor {
            address_low: self.read_root_table_word(word_offset) as u32,
            address_high: self.read_root_table_word(word_offset + 1) as u32,
            size: self.read_root_table_word(word_offset + 2),
            padding: self.read_root_table_word(word_offset + 3),
        }
    }

    /// Submits all pending buffer updates to the GPU.
    pub fn commit<R: Renderer>(&mut self, renderer: &R) {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&raw const self.data).cast::<u8>(),
                mem::size_of::<SupportBuffer>(),
            )
        };
        self.updater
            .commit(renderer, bytes, SupportBuffer::BINDING as i32);
        if self.root_table_active && self.root_table_updater.is_dirty() {
            // Querying the capabilities clones them, strings included.
            let root_binding = *self.root_table_binding.get_or_insert_with(|| {
                crate::constants::ampere_root_table_binding(
                    renderer
                        .get_capabilities()
                        .maximum_uniform_buffers_per_stage,
                )
            });
            self.root_table_updater
                .commit(renderer, &self.root_table_data[..], root_binding);
        }
    }

    /// Synchronizes the GPU-resident 2-level Host-BDA page table for shaders that
    /// dereference raw 64-bit guest pointers via `PhysicalStorageBuffer64`.
    pub fn sync_bda_page_table<R: Renderer>(
        &mut self,
        renderer: &R,
        buffer_cache: &mut BufferCache,
        texture_cache: &crate::image::texture_cache::TextureCache<R>,
        memory_manager: &MemoryManager,
        cur_seq: i32,
    ) {
        let l1_bda = self.bda_page_table.sync(
            renderer,
            buffer_cache,
            memory_manager,
            cur_seq,
            texture_cache.large_block_linear_generation(),
            || texture_cache.collect_large_block_linear_pa_ranges(),
        );
        self.set_bda_page_table_address(l1_bda);
    }

    /// Ensures the compute shared-memory overflow scratch buffer has at least
    /// `next_power_of_two(total_wgs) * stride_bytes` bytes (capped at 256 MiB)
    /// and updates `SupportBuffer.shared_mem_scratch_addr` with `(lo, hi, slot_mask, 0)`.
    pub fn ensure_shared_mem_scratch<R: Renderer>(
        &mut self,
        renderer: &R,
        total_wgs: u64,
        stride_bytes: u64,
    ) {
        const MAX_SCRATCH_BYTES: u64 = 256 * 1024 * 1024;
        const GRANULARITY: u64 = 4 * 1024 * 1024;

        let stride = stride_bytes.max(16);
        let max_cap_slots = (MAX_SCRATCH_BYTES / stride).max(1);
        let max_cap_pow2 = 1u64 << max_cap_slots.ilog2();
        let wanted_pow2 = total_wgs.max(1).next_power_of_two().min(max_cap_pow2);
        let needed_bytes = (wanted_pow2 * stride).min(MAX_SCRATCH_BYTES);

        if self.shared_mem_scratch_handle == BufferHandle::NULL
            || self.shared_mem_scratch_size < needed_bytes
        {
            if self.shared_mem_scratch_handle != BufferHandle::NULL {
                renderer.delete_buffer(self.shared_mem_scratch_handle);
                self.shared_mem_scratch_handle = BufferHandle::NULL;
                self.shared_mem_scratch_bda = 0;
                self.shared_mem_scratch_size = 0;
            }
            let alloc_bytes =
                ((needed_bytes + GRANULARITY - 1) & !(GRANULARITY - 1)).min(MAX_SCRATCH_BYTES);
            let handle = renderer.create_buffer(alloc_bytes as i32, BufferAccess::DEFAULT);
            let bda = renderer.get_buffer_device_address(handle);
            if bda != 0 {
                self.shared_mem_scratch_handle = handle;
                self.shared_mem_scratch_bda = bda;
                self.shared_mem_scratch_size = alloc_bytes;
            } else {
                renderer.delete_buffer(handle);
            }
        }

        let avail_slots = (self.shared_mem_scratch_size / stride).max(1);
        let avail_pow2 = 1u64 << avail_slots.ilog2();
        let slot_mask = (avail_pow2 - 1) as u32;
        let lo = self.shared_mem_scratch_bda as u32;
        let hi = (self.shared_mem_scratch_bda >> 32) as u32;
        if self.data.shared_mem_scratch_addr.x != lo
            || self.data.shared_mem_scratch_addr.y != hi
            || self.data.shared_mem_scratch_addr.z != slot_mask
        {
            self.data.shared_mem_scratch_addr.x = lo;
            self.data.shared_mem_scratch_addr.y = hi;
            self.data.shared_mem_scratch_addr.z = slot_mask;
            self.updater.mark_dirty(
                SupportBuffer::SHARED_MEM_SCRATCH_ADDR_OFFSET as i32,
                FIELD_SIZE as i32,
            );
        }
    }

    /// Destroys the backing buffer.
    pub fn dispose<R: Renderer>(&mut self, renderer: &R) {
        if self.shared_mem_scratch_handle != BufferHandle::NULL {
            renderer.delete_buffer(self.shared_mem_scratch_handle);
            self.shared_mem_scratch_handle = BufferHandle::NULL;
            self.shared_mem_scratch_bda = 0;
            self.shared_mem_scratch_size = 0;
        }
        self.bda_page_table.dispose(renderer);
        self.root_table_updater.dispose(renderer);
        self.updater.dispose(renderer);
    }
}

impl Default for SupportBufferUpdater {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_has_default_render_scale() {
        let u = SupportBufferUpdater::new();
        // All render scales init to 1.0
        for i in 0..RENDER_SCALE_MAX_COUNT {
            assert_eq!(u.data.render_scale[i].x, 1.0);
        }
    }

    #[test]
    fn set_render_target_scale() {
        let mut u = SupportBufferUpdater::new();
        u.set_render_target_scale(2.0);
        assert_eq!(u.data.render_scale[0].x, 2.0);
    }

    #[test]
    fn update_render_scale() {
        let mut u = SupportBufferUpdater::new();
        u.update_render_scale(0, 0.5);
        assert_eq!(u.data.render_scale[1].x, 0.5);
    }

    #[test]
    fn update_render_scale_no_change() {
        let mut u = SupportBufferUpdater::new();
        // Default is 1.0, set to same value
        u.update_render_scale(0, 1.0);
        // Still 1.0
        assert_eq!(u.data.render_scale[1].x, 1.0);
    }

    #[test]
    fn update_render_scale_fragment_count() {
        let mut u = SupportBufferUpdater::new();
        u.update_render_scale_fragment_count(10, 5);
        assert_eq!(u.data.fragment_render_scale_count.x, 5);
    }

    #[test]
    fn update_render_scale_fragment_count_same_as_total_no_update() {
        let mut u = SupportBufferUpdater::new();
        // When fragment_count == total_count, no update
        u.update_render_scale_fragment_count(10, 10);
        assert_eq!(u.data.fragment_render_scale_count.x, 0);
    }

    #[test]
    fn set_render_target_is_bgra() {
        let mut u = SupportBufferUpdater::new();
        u.set_render_target_is_bgra(0, true);
        assert_eq!(u.data.fragment_is_bgra[0].x, 1);
        u.set_render_target_is_bgra(0, false);
        assert_eq!(u.data.fragment_is_bgra[0].x, 0);
    }

    #[test]
    fn set_viewport_transform_disable() {
        let mut u = SupportBufferUpdater::new();
        u.set_viewport_transform_disable(1920.0, 1080.0, 1.0, true);
        assert_eq!(u.data.viewport_inverse.w, 1.0);
        let expected_x = 2.0 / 1920.0;
        assert!((u.data.viewport_inverse.x - expected_x).abs() < 1e-6);
    }

    #[test]
    fn set_viewport_size() {
        let mut u = SupportBufferUpdater::new();
        u.set_viewport_size(1280.0, 720.0);
        assert_eq!(u.data.viewport_size.x, 1280.0);
        assert_eq!(u.data.viewport_size.y, 720.0);
    }

    #[test]
    fn set_viewport_size_no_change() {
        let mut u = SupportBufferUpdater::new();
        u.set_viewport_size(1280.0, 720.0);
        // Set same value again - no change
        u.set_viewport_size(1280.0, 720.0);
        assert_eq!(u.data.viewport_size.x, 1280.0);
    }

    #[test]
    fn set_tfe_offset() {
        let mut u = SupportBufferUpdater::new();
        u.set_tfe_offset(0, 64);
        assert_eq!(u.data.tfe_offset.x, 64);
        u.set_tfe_offset(2, 128);
        assert_eq!(u.data.tfe_offset.z, 128);
    }

    #[test]
    fn set_tfe_vertex_count() {
        let mut u = SupportBufferUpdater::new();
        u.set_tfe_vertex_count(1000);
        assert_eq!(u.data.tfe_vertex_count.x, 1000);
    }

    #[test]
    fn set_blend_zero_mask() {
        let mut u = SupportBufferUpdater::new();
        u.set_blend_zero_mask(0x0000_0005);
        assert_eq!(u.data.bda_page_table_addr.z, 0x0000_0005);
    }

    #[test]
    fn root_table_snapshots_are_shared_until_written() {
        let mut u = SupportBufferUpdater::new();
        assert!(u.root_table_snapshot().is_none());
        assert!(u.root_table_copy().is_none());

        u.set_root_table_selector(1);
        u.load_root_table_word(0x1122_3344);
        let snapshot = u.root_table_snapshot().unwrap();
        assert!(Arc::ptr_eq(&snapshot, &u.root_table_snapshot().unwrap()));
        let base = crate::constants::AMPERE_ROOT_TABLE_STRIDE;
        assert_eq!(snapshot[base..base + 4], 0x1122_3344u32.to_le_bytes());

        // Writing leaves the snapshot alone, repeating a value does not copy.
        u.set_root_table_selector(1);
        u.load_root_table_word(0x1122_3344);
        assert!(Arc::ptr_eq(&snapshot, &u.root_table_snapshot().unwrap()));
        u.set_root_table_selector(1);
        u.load_root_table_word(0x5566_7788);
        assert_eq!(snapshot[base..base + 4], 0x1122_3344u32.to_le_bytes());
        assert_eq!(u.read_root_table_word(base as i32 / 4), 0x5566_7788);
        assert_eq!(
            u.root_table_copy().unwrap()[base..base + 4],
            0x5566_7788u32.to_le_bytes()
        );
    }

    #[test]
    fn struct_size_expected() {
        // fragment_alpha_test(16) + fragment_is_bgra(8*16=128) + viewport_inverse(16)
        // + viewport_size(16) + fragment_render_scale_count(16)
        // + render_scale(73*16=1168) + tfe_offset(16) + tfe_vertex_count(16)
        // + bda_page_table_addr(16) + shared_mem_scratch_addr(16)
        // = 16 + 128 + 16 + 16 + 16 + 1168 + 16 + 16 + 16 + 16 = 1424
        assert_eq!(mem::size_of::<SupportBuffer>(), 1424);
    }

    #[test]
    fn offsets_are_correct() {
        assert_eq!(SupportBuffer::FRAGMENT_ALPHA_TEST_OFFSET, 0);
        assert_eq!(SupportBuffer::FRAGMENT_IS_BGRA_OFFSET, 16);
        assert_eq!(SupportBuffer::VIEWPORT_INVERSE_OFFSET, 16 + 128);
        assert_eq!(SupportBuffer::VIEWPORT_SIZE_OFFSET, 16 + 128 + 16);
        assert_eq!(
            SupportBuffer::FRAGMENT_RENDER_SCALE_COUNT_OFFSET,
            16 + 128 + 16 + 16
        );
        assert_eq!(
            SupportBuffer::GRAPHICS_RENDER_SCALE_OFFSET,
            16 + 128 + 16 + 16 + 16
        );
        assert_eq!(
            SupportBuffer::TFE_OFFSET_OFFSET,
            16 + 128 + 16 + 16 + 16 + 73 * 16
        );
        assert_eq!(
            SupportBuffer::TFE_VERTEX_COUNT_OFFSET,
            16 + 128 + 16 + 16 + 16 + 73 * 16 + 16
        );
        assert_eq!(
            SupportBuffer::BDA_PAGE_TABLE_ADDR_OFFSET,
            16 + 128 + 16 + 16 + 16 + 73 * 16 + 16 + 16
        );
    }
}
