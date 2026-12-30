// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU buffer updater with dirty-region tracking.
//!
//! Tracks which byte ranges have been modified and batches uploads to the GPU
//! when [`commit`](BufferUpdater::commit) is called. Used as a building block
//! by higher-level updaters (support buffer, vertex info, etc.).

use core::ops::Range;

use ryujinx_graphics_gal::{
    BufferAccess, BufferAssignment, BufferHandle, BufferRange, Pipeline, Renderer,
};
use ryujinx_graphics_shader::constants::Vector4;

/// Number of 256-byte-aligned ring slots used when [`BufferUpdater::commit`]
/// owns a uniform-buffer binding (`binding >= 0`). Rotating across fresh slots
/// guarantees every upload lands on a non-hazardous range and writes directly
/// to persistently mapped host memory without breaking an open render pass.
pub(crate) const RING_SLOTS: usize = 4096;
/// Minimum Vulkan `minUniformBufferOffsetAlignment` across desktop/mobile GPUs.
const RING_SLOT_ALIGN: usize = 256;
/// Static zero chunk used to zero-initialize fixed-stride ring buffers on
/// creation via direct host writes (avoiding GPU `clear_buffer` render-pass
/// breaks or whole-buffer GPU hazard latching).
static RING_ZERO_CHUNK: [u8; 65_536] = [0u8; 65_536];

/// Buffer updater with dirty-region tracking.
///
/// Embed this in higher-level updater structs and call `mark_dirty` /
/// `commit` to batch GPU data uploads.
pub struct BufferUpdater {
    handle: BufferHandle,
    start_offset: i32,
    end_offset: i32,
    slot_stride: usize,
    slot_index: usize,
    /// Persistently mapped coherent host address of the dedicated
    /// `BufferAccess::STREAM` ring buffer (`0` when unavailable or uncached).
    mapped_ptr_addr: usize,
    /// Mapped byte capacity of `mapped_ptr_addr`.
    mapped_size: usize,
}

impl BufferUpdater {
    /// Creates a new buffer updater with no backing buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            handle: BufferHandle::NULL,
            start_offset: -1,
            end_offset: -1,
            slot_stride: 0,
            slot_index: 0,
            mapped_ptr_addr: 0,
            mapped_size: 0,
        }
    }

    /// Clears any cached host mapping pointer before deleting or recreating the
    /// backing ring buffer.
    #[inline]
    const fn clear_mapped_ptr(&mut self) {
        self.mapped_ptr_addr = 0;
        self.mapped_size = 0;
    }

    /// Queries and caches a coherent host mapping pointer for the newly created
    /// dedicated `BufferAccess::STREAM` ring buffer `self.handle`.
    #[inline]
    fn cache_stream_mapped_ptr<R: Renderer>(&mut self, renderer: &R, total_size: usize) {
        self.clear_mapped_ptr();
        if let Some((addr, size, is_coherent)) = renderer.get_stream_buffer_mapped_ptr(self.handle)
        {
            if addr != 0 && is_coherent && size >= total_size {
                self.mapped_ptr_addr = addr;
                self.mapped_size = size;
            }
        }
    }

    /// Writes `data` at `byte_offset` into the ring buffer, using the lock-free
    /// persistently mapped coherent host pointer when available and falling back
    /// to [`ryujinx_graphics_gal::BackendRenderer::set_buffer_data`] otherwise.
    #[inline]
    fn write_ring_bytes<R: Renderer>(&self, renderer: &R, byte_offset: usize, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.mapped_ptr_addr != 0
            && byte_offset
                .checked_add(data.len())
                .is_some_and(|end| end <= self.mapped_size)
        {
            // SAFETY: `self.mapped_ptr_addr` was returned by
            // `BackendRenderer::get_stream_buffer_mapped_ptr` for our
            // exclusively owned, persistently mapped, host-coherent `STREAM`
            // ring buffer of `self.mapped_size` bytes, is cleared before
            // `delete_buffer`, and `byte_offset + data.len() <= self.mapped_size`.
            // Under Vulkan §6.9 Host Write Ordering, this coherent write
            // happens-before the subsequent UBO bind + draw command enqueued
            // onto the render stream.
            unsafe {
                let dst = (self.mapped_ptr_addr as *mut u8).add(byte_offset);
                core::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
            }
        } else {
            renderer.set_buffer_data(self.handle, byte_offset as i32, data);
        }
    }

    /// Zero-initializes `[0..total_size)` of a newly created ring buffer.
    fn zero_init_ring<R: Renderer>(&self, renderer: &R, total_size: usize) {
        if self.mapped_ptr_addr != 0 && total_size <= self.mapped_size {
            // SAFETY: same as `write_ring_bytes`; `total_size <= self.mapped_size`
            // on the newly created, not-yet-bound host-coherent ring buffer.
            unsafe {
                core::ptr::write_bytes(self.mapped_ptr_addr as *mut u8, 0, total_size);
            }
        } else {
            let mut off = 0usize;
            while off < total_size {
                let chunk_len = (total_size - off).min(RING_ZERO_CHUNK.len());
                renderer.set_buffer_data(self.handle, off as i32, &RING_ZERO_CHUNK[..chunk_len]);
                off += chunk_len;
            }
        }
    }

    /// Returns the handle to the GPU buffer, or [`BufferHandle::NULL`] if not
    /// yet created.
    #[must_use]
    pub const fn handle(&self) -> BufferHandle {
        self.handle
    }

    /// Whether the next [`commit`](Self::commit) has anything to upload.
    #[inline]
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.start_offset != -1
    }

    /// The bytes that were marked dirty since the last commit, and any between them.
    #[inline]
    #[must_use]
    pub const fn dirty_range(&self) -> Option<Range<usize>> {
        if self.is_dirty() {
            Some(self.start_offset as usize..self.end_offset as usize)
        } else {
            None
        }
    }

    /// Forgets what was marked dirty, for when the GPU has the same data already.
    #[inline]
    pub const fn clear_dirty(&mut self) {
        self.start_offset = -1;
        self.end_offset = -1;
    }

    /// Marks a byte range as dirty so it will be uploaded on the next commit.
    pub const fn mark_dirty(&mut self, start_offset: i32, byte_size: i32) {
        let end_offset = start_offset + byte_size;

        if self.start_offset == -1 {
            self.start_offset = start_offset;
            self.end_offset = end_offset;
        } else {
            if start_offset < self.start_offset {
                self.start_offset = start_offset;
            }
            if end_offset > self.end_offset {
                self.end_offset = end_offset;
            }
        }
    }

    /// Uploads the dirty region to the GPU without binding it on the pipeline,
    /// returning `Some(BufferAssignment)` when `binding >= 0` and an upload took
    /// place (or `None` when clean or `binding < 0`).
    pub fn commit_returning_assignment<R: Renderer>(
        &mut self,
        renderer: &R,
        data: &[u8],
        binding: i32,
    ) -> Option<BufferAssignment> {
        if self.start_offset == -1 {
            return None;
        }
        let assignment = if binding >= 0 {
            let stride = (data.len().max(1) + (RING_SLOT_ALIGN - 1)) & !(RING_SLOT_ALIGN - 1);
            if self.handle == BufferHandle::NULL || self.slot_stride != stride {
                if self.handle != BufferHandle::NULL {
                    self.clear_mapped_ptr();
                    renderer.delete_buffer(self.handle);
                }
                let total_size = stride * RING_SLOTS;
                self.handle = renderer.create_buffer(total_size as i32, BufferAccess::STREAM);
                self.cache_stream_mapped_ptr(renderer, total_size);
                self.slot_stride = stride;
                self.slot_index = 0;
            } else {
                self.slot_index = (self.slot_index + 1) % RING_SLOTS;
            }

            let byte_offset = self.slot_index * self.slot_stride;
            self.write_ring_bytes(renderer, byte_offset, data);
            let range = BufferRange::new(self.handle, byte_offset as i32, data.len() as i32);
            Some(BufferAssignment::new(binding, range))
        } else {
            if self.handle == BufferHandle::NULL {
                self.handle = renderer.create_buffer(data.len() as i32, BufferAccess::STREAM);
                renderer
                    .pipeline()
                    .clear_buffer(self.handle, 0, data.len() as i32, 0);
            }

            let start = self.start_offset as usize;
            let end = self.end_offset as usize;
            renderer.set_buffer_data(self.handle, self.start_offset, &data[start..end]);
            None
        };

        self.clear_dirty();
        assignment
    }

    /// Uploads the dirty region to the GPU.
    ///
    /// * `renderer` - The renderer to use for buffer operations.
    /// * `data` - Complete buffer data. When `binding >= 0`, uploads the full
    ///   struct into the next aligned slot of a ring buffer and rebinds
    ///   `binding` so open render passes are never broken by mid-pass UBO
    ///   updates. When `binding < 0`, only the dirty sub-range is uploaded.
    /// * `binding` - If >= 0, binds the updated slot as uniform buffer `binding`
    ///   on the pipeline.
    pub fn commit<R: Renderer>(&mut self, renderer: &R, data: &[u8], binding: i32) {
        if let Some(assign) = self.commit_returning_assignment(renderer, data, binding) {
            renderer.pipeline().set_uniform_buffers(&[assign]);
        }
    }

    /// Uploads a monotonic prefix `data` into the next `full_slot_len`-sized
    /// ring slot and returns the resulting uniform-buffer [`BufferAssignment`]
    /// for `binding` without calling [`Pipeline::set_uniform_buffers`].
    ///
    /// Returns `None` when nothing is dirty. See [`Self::commit_prefix`] for
    /// the zero-tail and monotonic-prefix invariants.
    pub fn commit_prefix_returning_assignment<R: Renderer>(
        &mut self,
        renderer: &R,
        data: &[u8],
        full_slot_len: usize,
        binding: i32,
    ) -> Option<BufferAssignment> {
        if self.start_offset == -1 {
            return None;
        }
        debug_assert!(binding >= 0);
        debug_assert!(data.len() <= full_slot_len);
        let stride = (full_slot_len.max(1) + (RING_SLOT_ALIGN - 1)) & !(RING_SLOT_ALIGN - 1);
        if self.handle == BufferHandle::NULL || self.slot_stride != stride {
            if self.handle != BufferHandle::NULL {
                self.clear_mapped_ptr();
                renderer.delete_buffer(self.handle);
            }
            let total_size = stride * RING_SLOTS;
            self.handle = renderer.create_buffer(total_size as i32, BufferAccess::STREAM);
            self.cache_stream_mapped_ptr(renderer, total_size);
            if data.len() < full_slot_len {
                self.zero_init_ring(renderer, total_size);
            }
            self.slot_stride = stride;
            self.slot_index = 0;
        } else {
            self.slot_index = (self.slot_index + 1) % RING_SLOTS;
        }

        let byte_offset = self.slot_index * self.slot_stride;
        self.write_ring_bytes(renderer, byte_offset, data);
        let range = BufferRange::new(self.handle, byte_offset as i32, full_slot_len as i32);
        self.clear_dirty();
        Some(BufferAssignment::new(binding, range))
    }

    /// Uploads a monotonic prefix `data` into the next `full_slot_len`-sized
    /// ring slot and binds the full `full_slot_len` byte range at `binding`.
    ///
    /// On ring creation, when `data.len() < full_slot_len`, every slot in the
    /// ring is zero-initialized once via direct host writes so un-uploaded tail
    /// bytes `(data.len()..full_slot_len)` are guaranteed zero. Callers must
    /// ensure `data.len()` is monotonically non-decreasing across the lifetime
    /// of the ring so wrapped slots never expose stale tail bytes from earlier
    /// uploads.
    pub fn commit_prefix<R: Renderer>(
        &mut self,
        renderer: &R,
        data: &[u8],
        full_slot_len: usize,
        binding: i32,
    ) {
        if let Some(assign) =
            self.commit_prefix_returning_assignment(renderer, data, full_slot_len, binding)
        {
            renderer.pipeline().set_uniform_buffers(&[assign]);
        }
    }

    /// Destroys the backing buffer, if any.
    pub fn dispose<R: Renderer>(&mut self, renderer: &R) {
        if self.handle != BufferHandle::NULL {
            self.clear_mapped_ptr();
            renderer.delete_buffer(self.handle);
            self.handle = BufferHandle::NULL;
            self.slot_stride = 0;
            self.slot_index = 0;
        }
    }
}

impl Default for BufferUpdater {
    fn default() -> Self {
        Self::new()
    }
}

/// Returns a mutable reference to element `index` (0..4) of a [`Vector4`].
///
/// # Panics
///
/// Panics if `index` is not in `0..4`.
pub fn get_element_mut<T>(vector: &mut Vector4<T>, index: usize) -> &mut T {
    match index {
        0 => &mut vector.x,
        1 => &mut vector.y,
        2 => &mut vector.z,
        3 => &mut vector.w,
        _ => panic!("element index {index} out of range 0..4"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_graphics_shader::constants::Vector4;

    #[test]
    fn new_updater_has_null_handle() {
        let u = BufferUpdater::new();
        assert_eq!(u.handle(), BufferHandle::NULL);
        assert!(!u.is_dirty());
    }

    #[test]
    fn mark_dirty_tracks_range() {
        let mut u = BufferUpdater::new();
        u.mark_dirty(10, 20);
        assert!(u.is_dirty());
        assert_eq!(u.start_offset, 10);
        assert_eq!(u.end_offset, 30);
        assert_eq!(u.dirty_range(), Some(10..30));

        u.clear_dirty();
        assert!(!u.is_dirty());
        assert_eq!(u.dirty_range(), None);
    }

    #[test]
    fn mark_dirty_expands_range() {
        let mut u = BufferUpdater::new();
        u.mark_dirty(10, 20);
        u.mark_dirty(5, 10);
        assert_eq!(u.start_offset, 5);
        assert_eq!(u.end_offset, 30);

        u.mark_dirty(25, 20);
        assert_eq!(u.start_offset, 5);
        assert_eq!(u.end_offset, 45);
    }

    #[test]
    fn get_element_mut_accesses_correct_field() {
        let mut v = Vector4 {
            x: 1,
            y: 2,
            z: 3,
            w: 4,
        };
        *get_element_mut(&mut v, 0) = 10;
        *get_element_mut(&mut v, 3) = 40;
        assert_eq!(v.x, 10);
        assert_eq!(v.y, 2);
        assert_eq!(v.z, 3);
        assert_eq!(v.w, 40);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn get_element_mut_panics_out_of_range() {
        let mut v = Vector4 {
            x: 0,
            y: 0,
            z: 0,
            w: 0,
        };
        get_element_mut::<i32>(&mut v, 4);
    }

    #[test]
    fn ring_slots_is_4096_and_commit_prefix_zero_inits_and_rotates_full_ring() {
        use std::sync::Mutex;

        use crate::null_renderer::{
            NullCounterEvent, NullImageArray, NullProgram, NullSampler, NullTexture,
            NullTextureArray, NullWindow,
        };
        use ryujinx_graphics_gal::enums::{
            CompareOp, CounterType, DepthMode, Face, FrontFace, IndexType, LogicalOp, Origin,
            PolygonMode, PolygonModeMask, PrimitiveTopology,
        };
        use ryujinx_graphics_gal::traits::{
            BackendRenderer, GraphicsDebugLevel, ShaderInfo, ShaderSource, ShaderStage,
        };
        use ryujinx_graphics_gal::types::{
            AdvancedBlendDescriptor, BlendDescriptor, Capabilities, ColorF, DepthTestDescriptor,
            Extents2DF, HardwareInfo, MultisampleDescriptor, Rectangle, SamplerCreateInfo,
            ScreenCaptureImageInfo, StencilTestDescriptor, TextureCreateInfo,
            VertexAttribDescriptor, VertexBufferDescriptor, Viewport,
        };

        assert_eq!(RING_SLOTS, 4096);

        #[derive(Default)]
        struct RecState {
            created_sizes: Vec<i32>,
            writes: Vec<(i32, usize)>,
            bound_ubos: Vec<(i32, i32, i32)>,
        }

        struct RecPipeline(Mutex<RecState>);
        impl Pipeline for RecPipeline {
            type Texture = NullTexture;
            type Sampler = NullSampler;
            type Program = NullProgram;
            type TextureArray = NullTextureArray;
            type ImageArray = NullImageArray;
            type CounterEvent = NullCounterEvent;
            fn barrier(&self) {}
            fn begin_transform_feedback(&self, _t: PrimitiveTopology) {}
            fn clear_buffer(&self, _d: BufferHandle, _o: i32, _s: i32, _v: u32) {}
            fn clear_render_target_color(&self, _i: i32, _l: i32, _c: i32, _m: u32, _v: ColorF) {}
            fn clear_render_target_depth_stencil(
                &self,
                _l: i32,
                _c: i32,
                _d: f32,
                _dm: bool,
                _s: i32,
                _sm: i32,
            ) {
            }
            fn command_buffer_barrier(&self) {}
            fn copy_buffer(&self, _s: BufferHandle, _d: BufferHandle, _so: i32, _do: i32, _l: i32) {
            }
            fn dispatch_compute(&self, _x: i32, _y: i32, _z: i32) {}
            fn draw(&self, _vc: i32, _ic: i32, _fv: i32, _fi: i32) {}
            fn draw_indexed(&self, _ic: i32, _inc: i32, _fi: i32, _fv: i32, _finst: i32) {}
            fn draw_indexed_indirect(&self, _b: BufferRange) {}
            fn draw_indexed_indirect_count(
                &self,
                _b: BufferRange,
                _c: BufferRange,
                _m: i32,
                _s: i32,
            ) {
            }
            fn draw_indirect(&self, _b: BufferRange) {}
            fn draw_indirect_count(&self, _b: BufferRange, _c: BufferRange, _m: i32, _s: i32) {}
            fn draw_texture(
                &self,
                _s: &Self::Texture,
                _smp: &Self::Sampler,
                _sr: Extents2DF,
                _dr: Extents2DF,
            ) {
            }
            fn end_transform_feedback(&self) {}
            fn set_alpha_test(&self, _e: bool, _r: f32, _o: CompareOp) {}
            fn set_blend_state_advanced(&self, _b: AdvancedBlendDescriptor) {}
            fn set_blend_state(&self, _i: i32, _b: BlendDescriptor) {}
            fn set_depth_bias(&self, _e: PolygonModeMask, _f: f32, _u: f32, _c: f32) {}
            fn set_depth_clamp(&self, _c: bool) {}
            fn set_depth_mode(&self, _m: DepthMode) {}
            fn set_depth_test(&self, _d: DepthTestDescriptor) {}
            fn set_face_culling(&self, _e: bool, _f: Face) {}
            fn set_front_face(&self, _f: FrontFace) {}
            fn set_index_buffer(&self, _b: BufferRange, _t: IndexType) {}
            fn set_image(&self, _s: ShaderStage, _b: i32, _t: &Self::Texture) {}
            fn set_image_array(&self, _s: ShaderStage, _b: i32, _a: &Self::ImageArray) {}
            fn set_image_array_separate(&self, _s: ShaderStage, _i: i32, _a: &Self::ImageArray) {}
            fn set_line_parameters(&self, _w: f32, _s: bool) {}
            fn set_logic_op_state(&self, _e: bool, _o: LogicalOp) {}
            fn set_multisample_state(&self, _m: MultisampleDescriptor) {}
            fn set_patch_parameters(&self, _v: i32, _ol: &[f32], _il: &[f32]) {}
            fn set_point_parameters(&self, _s: f32, _p: bool, _e: bool, _o: Origin) {}
            fn set_polygon_mode(&self, _f: PolygonMode, _b: PolygonMode) {}
            fn set_primitive_restart(&self, _e: bool, _i: i32) {}
            fn set_primitive_topology(&self, _t: PrimitiveTopology) {}
            fn set_program(&self, _p: &Self::Program) {}
            fn set_rasterizer_discard(&self, _d: bool) {}
            fn set_render_target_color_masks(&self, _m: &[u32]) {}
            fn set_render_targets(
                &self,
                _c: &[Option<&Self::Texture>],
                _ds: Option<&Self::Texture>,
            ) {
            }
            fn set_scissors(&self, _s: &[Rectangle<i32>]) {}
            fn set_stencil_test(&self, _s: StencilTestDescriptor) {}
            fn set_storage_buffers(&self, _b: &[BufferAssignment]) {}
            fn set_texture_and_sampler(
                &self,
                _s: ShaderStage,
                _b: i32,
                _t: &Self::Texture,
                _smp: Option<&Self::Sampler>,
            ) {
            }
            fn set_texture_array(&self, _s: ShaderStage, _b: i32, _a: &Self::TextureArray) {}
            fn set_texture_array_separate(
                &self,
                _s: ShaderStage,
                _i: i32,
                _a: &Self::TextureArray,
            ) {
            }
            fn set_transform_feedback_buffers(&self, _b: &[BufferRange]) {}
            fn set_uniform_buffers(&self, buffers: &[BufferAssignment]) {
                let mut st = self.0.lock().unwrap();
                for a in buffers {
                    st.bound_ubos
                        .push((a.binding, a.range.offset, a.range.size));
                }
            }
            fn set_user_clip_distance(&self, _i: i32, _e: bool) {}
            fn set_vertex_attribs(&self, _a: &[VertexAttribDescriptor]) {}
            fn set_vertex_buffers(&self, _b: &[VertexBufferDescriptor]) {}
            fn set_viewports(&self, _v: &[Viewport]) {}
            fn texture_barrier(&self) {}
            fn texture_barrier_tiled(&self) {}
            fn try_host_conditional_rendering_value(
                &self,
                _v: &Self::CounterEvent,
                _c: u64,
                _e: bool,
            ) -> bool {
                false
            }
            fn try_host_conditional_rendering_event(
                &self,
                _v: &Self::CounterEvent,
                _c: &Self::CounterEvent,
                _e: bool,
            ) -> bool {
                false
            }
            fn end_host_conditional_rendering(&self) {}
        }

        struct RecRenderer(RecPipeline);
        impl BackendRenderer for RecRenderer {
            type Pipeline = RecPipeline;
            type Window = NullWindow;
            type Texture = NullTexture;
            type Sampler = NullSampler;
            type Program = NullProgram;
            type TextureArray = NullTextureArray;
            type ImageArray = NullImageArray;
            type CounterEvent = NullCounterEvent;
            type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

            fn prefer_threading(&self) -> bool {
                false
            }
            fn pipeline(&self) -> &Self::Pipeline {
                &self.0
            }
            fn window(&self) -> &Self::Window {
                &NullWindow
            }
            fn program_count(&self) -> u32 {
                0
            }
            fn initialize(&mut self, _l: GraphicsDebugLevel) {}
            fn background_context_action(
                &self,
                action: Box<dyn FnOnce() + Send>,
                _always_background: bool,
            ) {
                action();
            }
            fn create_buffer(&self, size: i32, _access: BufferAccess) -> BufferHandle {
                self.0.0.lock().unwrap().created_sizes.push(size);
                BufferHandle::from_raw(1)
            }
            fn create_buffer_from_host(&self, _pointer: *const u8, _size: i32) -> BufferHandle {
                BufferHandle::NULL
            }
            fn create_buffer_sparse(&self, _storage_buffers: &[BufferRange]) -> BufferHandle {
                BufferHandle::NULL
            }
            fn create_image_array(&self, _s: i32, _b: bool) -> Self::ImageArray {
                NullImageArray
            }
            fn create_program(&self, _s: &[ShaderSource], _i: ShaderInfo) -> Self::Program {
                NullProgram
            }
            fn create_sampler(&self, _i: SamplerCreateInfo) -> Self::Sampler {
                NullSampler
            }
            fn create_texture(&self, _i: TextureCreateInfo) -> Self::Texture {
                NullTexture
            }
            fn create_texture_array(&self, _s: i32, _b: bool) -> Self::TextureArray {
                NullTextureArray
            }
            fn prepare_host_mapping(&self, _address: usize, _size: u64) -> bool {
                false
            }
            fn create_sync(&self, _i: u64, _s: bool) {}
            fn delete_buffer(&self, _buffer: BufferHandle) {}
            fn get_buffer_data(&self, _b: BufferHandle, _o: i32, _s: i32) -> Vec<u8> {
                Vec::new()
            }
            fn get_capabilities(&self) -> Capabilities {
                Capabilities::default()
            }
            fn get_current_sync(&self) -> u64 {
                0
            }
            fn get_hardware_info(&self) -> HardwareInfo {
                HardwareInfo {
                    gpu_vendor: "Test".to_owned(),
                    gpu_model: "RecRenderer".to_owned(),
                    gpu_driver: "test".to_owned(),
                }
            }
            fn load_program_binary(&self, _d: &[u8], _c: bool, _i: ShaderInfo) -> Self::Program {
                NullProgram
            }
            fn set_buffer_data(&self, _b: BufferHandle, offset: i32, data: &[u8]) {
                self.0.0.lock().unwrap().writes.push((offset, data.len()));
            }
            fn update_counters(&self) {}
            fn pre_frame(&self) {}
            fn report_counter(&self, _t: CounterType, _h: f32, _d: bool) -> Self::CounterEvent {
                NullCounterEvent
            }
            fn reset_counter(&self, _t: CounterType) {}
            fn wait_sync(&self, _i: u64) {}
            fn set_interrupt_action(&self, _a: Box<Self::InterruptAction>) {}
            fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
                None
            }
        }

        let r = RecRenderer(RecPipeline(Mutex::new(RecState::default())));
        let mut updater = BufferUpdater::new();
        let data = [0xAAu8; 256];
        updater.mark_dirty(0, 4);
        updater.commit_prefix(&r, &data, 2048, 17);
        {
            let mut st = r.0.0.lock().unwrap();
            assert_eq!(st.created_sizes, vec![2048 * 4096]);
            // Final write is the 256-byte prefix at offset 0 (preceded by zero-init chunks).
            assert_eq!(st.writes.last(), Some(&(0, 256)));
            // Bound UBO covers the full 2048-byte slot.
            assert_eq!(st.bound_ubos, vec![(17, 0, 2048)]);
            st.writes.clear();
            st.bound_ubos.clear();
        }

        // Rotate past old 1024-slot limit without wrapping back to offset 0 until 4096.
        for i in 1..1500usize {
            updater.mark_dirty(0, 4);
            updater.commit_prefix(&r, &data, 2048, 17);
            let st = r.0.0.lock().unwrap();
            let expected_off = (i * 2048) as i32;
            assert_eq!(st.writes.last(), Some(&(expected_off, 256)));
            assert_eq!(st.bound_ubos.last(), Some(&(17, expected_off, 2048)));
        }
        assert_eq!(r.0.0.lock().unwrap().created_sizes.len(), 1);
    }

    #[test]
    fn mapped_stream_ring_writes_directly_and_returns_assignments() {
        use std::sync::Mutex;

        use crate::null_renderer::{
            NullCounterEvent, NullImageArray, NullPipeline, NullProgram, NullSampler, NullTexture,
            NullTextureArray, NullWindow,
        };
        use ryujinx_graphics_gal::enums::CounterType;
        use ryujinx_graphics_gal::traits::{
            BackendRenderer, GraphicsDebugLevel, ShaderInfo, ShaderSource,
        };
        use ryujinx_graphics_gal::types::{
            Capabilities, HardwareInfo, SamplerCreateInfo, ScreenCaptureImageInfo,
            TextureCreateInfo,
        };

        struct MappedRenderer {
            pipeline: NullPipeline,
            backing: Mutex<Vec<u8>>,
            set_data_calls: Mutex<usize>,
        }
        impl BackendRenderer for MappedRenderer {
            type Pipeline = NullPipeline;
            type Window = NullWindow;
            type Texture = NullTexture;
            type Sampler = NullSampler;
            type Program = NullProgram;
            type TextureArray = NullTextureArray;
            type ImageArray = NullImageArray;
            type CounterEvent = NullCounterEvent;
            type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

            fn prefer_threading(&self) -> bool {
                false
            }
            fn pipeline(&self) -> &Self::Pipeline {
                &self.pipeline
            }
            fn window(&self) -> &Self::Window {
                &NullWindow
            }
            fn program_count(&self) -> u32 {
                0
            }
            fn initialize(&mut self, _l: GraphicsDebugLevel) {}
            fn background_context_action(
                &self,
                action: Box<dyn FnOnce() + Send>,
                _always_background: bool,
            ) {
                action();
            }
            fn create_buffer(&self, size: i32, _access: BufferAccess) -> BufferHandle {
                *self.backing.lock().unwrap() = vec![0xCCu8; size as usize];
                BufferHandle::from_raw(42)
            }
            fn create_buffer_from_host(&self, _pointer: *const u8, _size: i32) -> BufferHandle {
                BufferHandle::NULL
            }
            fn create_buffer_sparse(&self, _storage_buffers: &[BufferRange]) -> BufferHandle {
                BufferHandle::NULL
            }
            fn create_image_array(&self, _s: i32, _b: bool) -> Self::ImageArray {
                NullImageArray
            }
            fn create_program(&self, _s: &[ShaderSource], _i: ShaderInfo) -> Self::Program {
                NullProgram
            }
            fn create_sampler(&self, _i: SamplerCreateInfo) -> Self::Sampler {
                NullSampler
            }
            fn create_texture(&self, _i: TextureCreateInfo) -> Self::Texture {
                NullTexture
            }
            fn create_texture_array(&self, _s: i32, _b: bool) -> Self::TextureArray {
                NullTextureArray
            }
            fn prepare_host_mapping(&self, _address: usize, _size: u64) -> bool {
                false
            }
            fn create_sync(&self, _i: u64, _s: bool) {}
            fn delete_buffer(&self, _buffer: BufferHandle) {}
            fn get_buffer_data(&self, _b: BufferHandle, _o: i32, _s: i32) -> Vec<u8> {
                Vec::new()
            }
            fn get_capabilities(&self) -> Capabilities {
                Capabilities::default()
            }
            fn get_current_sync(&self) -> u64 {
                0
            }
            fn get_hardware_info(&self) -> HardwareInfo {
                HardwareInfo {
                    gpu_vendor: "Test".to_owned(),
                    gpu_model: "MappedRenderer".to_owned(),
                    gpu_driver: "test".to_owned(),
                }
            }
            fn load_program_binary(&self, _d: &[u8], _c: bool, _i: ShaderInfo) -> Self::Program {
                NullProgram
            }
            fn set_buffer_data(&self, _b: BufferHandle, _offset: i32, _data: &[u8]) {
                *self.set_data_calls.lock().unwrap() += 1;
            }
            fn get_stream_buffer_mapped_ptr(
                &self,
                handle: BufferHandle,
            ) -> Option<(usize, usize, bool)> {
                if handle == BufferHandle::from_raw(42) {
                    let mut buf = self.backing.lock().unwrap();
                    Some((buf.as_mut_ptr() as usize, buf.len(), true))
                } else {
                    None
                }
            }
            fn update_counters(&self) {}
            fn pre_frame(&self) {}
            fn report_counter(&self, _t: CounterType, _h: f32, _d: bool) -> Self::CounterEvent {
                NullCounterEvent
            }
            fn reset_counter(&self, _t: CounterType) {}
            fn wait_sync(&self, _i: u64) {}
            fn set_interrupt_action(&self, _a: Box<Self::InterruptAction>) {}
            fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
                None
            }
        }

        let r = MappedRenderer {
            pipeline: NullPipeline,
            backing: Mutex::new(Vec::new()),
            set_data_calls: Mutex::new(0),
        };
        let mut updater = BufferUpdater::new();
        assert_eq!(
            updater.commit_prefix_returning_assignment(&r, &[1; 16], 512, 17),
            None
        );

        updater.mark_dirty(0, 16);
        let a0 = updater
            .commit_prefix_returning_assignment(&r, &[0x5Au8; 64], 512, 17)
            .expect("first slot");
        assert_eq!(a0.binding, 17);
        assert_eq!(a0.range.offset, 0);
        assert_eq!(a0.range.size, 512);
        assert_eq!(*r.set_data_calls.lock().unwrap(), 0);
        {
            let mem = r.backing.lock().unwrap();
            assert_eq!(&mem[..64], &[0x5Au8; 64]);
            assert_eq!(&mem[64..512], &[0u8; 448]);
        }

        updater.mark_dirty(0, 16);
        let a1 = updater
            .commit_prefix_returning_assignment(&r, &[0xA5u8; 32], 512, 17)
            .expect("second slot");
        assert_eq!(a1.range.offset, 512);
        assert_eq!(*r.set_data_calls.lock().unwrap(), 0);
        {
            let mem = r.backing.lock().unwrap();
            assert_eq!(&mem[512..544], &[0xA5u8; 32]);
            assert_eq!(&mem[544..1024], &[0u8; 480]);
        }

        updater.dispose(&r);
        assert_eq!(updater.mapped_ptr_addr, 0);
        assert_eq!(updater.mapped_size, 0);
    }
}
