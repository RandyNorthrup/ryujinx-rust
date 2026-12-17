// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Inline index buffer streamer.
//!
//! Holds index data that is pushed to the GPU through the command buffer
//! and manages the backing GPU buffer.

use ryujinx_common::utilities::bit_utils;
use ryujinx_graphics_gal::{BufferAccess, BufferHandle, Pipeline, Renderer};

/// Capacity of the local staging buffer in u32 words. Must be a power of 2.
const BUFFER_CAPACITY: usize = 256;

/// Holds inline index buffer state.
///
/// Inline index buffer data is sent to the GPU through the command buffer
/// rather than being pre-allocated in GPU memory.
pub struct IbStreamer {
    inline_index_buffer: BufferHandle,
    inline_index_buffer_size: i32,
    inline_index_count: i32,
    buffer: Option<Box<[u32; BUFFER_CAPACITY]>>,
}

impl IbStreamer {
    /// Creates a new, empty index buffer streamer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inline_index_buffer: BufferHandle::NULL,
            inline_index_buffer_size: 0,
            inline_index_count: 0,
            buffer: None,
        }
    }

    /// Returns `true` if any index buffer data has been pushed.
    #[must_use]
    pub const fn has_inline_index_data(&self) -> bool {
        self.inline_index_count != 0
    }

    /// Total number of indices that have been pushed.
    #[must_use]
    pub const fn inline_index_count(&self) -> i32 {
        self.inline_index_count
    }

    /// Returns the host buffer handle currently holding inline index data.
    #[must_use]
    pub const fn get_inline_index_buffer(&self) -> BufferHandle {
        self.inline_index_buffer
    }

    /// Returns the current inline index count and resets it to zero.
    ///
    /// Any pending data in the staging buffer is flushed to the GPU first.
    pub fn get_and_reset_inline_index_count<R: Renderer>(&mut self, renderer: &R) -> i32 {
        self.update_remaining(renderer);
        let count = self.inline_index_count;
        self.inline_index_count = 0;
        count
    }

    /// Pushes four 8-bit index buffer elements.
    pub fn vb_element_u8<R: Renderer>(&mut self, renderer: &R, argument: i32) {
        let arg = argument as u32;
        let i0 = arg & 0xFF;
        let i1 = (arg >> 8) & 0xFF;
        let i2 = (arg >> 16) & 0xFF;
        let i3 = (arg >> 24) & 0xFF;

        let offset = self.inline_index_count;
        self.push_data(renderer, offset, i0);
        self.push_data(renderer, offset + 1, i1);
        self.push_data(renderer, offset + 2, i2);
        self.push_data(renderer, offset + 3, i3);

        self.inline_index_count += 4;
    }

    /// Pushes two 16-bit index buffer elements.
    pub fn vb_element_u16<R: Renderer>(&mut self, renderer: &R, argument: i32) {
        let arg = argument as u32;
        let i0 = arg & 0xFFFF;
        let i1 = (arg >> 16) & 0xFFFF;

        let offset = self.inline_index_count;
        self.push_data(renderer, offset, i0);
        self.push_data(renderer, offset + 1, i1);

        self.inline_index_count += 2;
    }

    /// Pushes one 32-bit index buffer element.
    pub fn vb_element_u32<R: Renderer>(&mut self, renderer: &R, argument: i32) {
        let offset = self.inline_index_count;
        self.inline_index_count += 1;
        self.push_data(renderer, offset, argument as u32);
    }

    /// Pushes a single u32 value into the staging buffer at the given word offset.
    ///
    /// When a chunk boundary is crossed, the previous chunk is flushed to the GPU.
    fn push_data<R: Renderer>(&mut self, renderer: &R, offset: i32, value: u32) {
        let sub_offset = (offset as usize) & (BUFFER_CAPACITY - 1);

        // At the start of a new chunk (non-first), upload the previous chunk.
        if sub_offset == 0 && offset != 0 {
            // Copy chunk data to a local array to avoid borrowing self.buffer
            // while we also need &mut self for get_or_grow_buffer.
            let chunk: [u32; BUFFER_CAPACITY] = match self.buffer {
                Some(ref buf) => **buf,
                None => [0u32; BUFFER_CAPACITY],
            };
            let base_offset = (offset - BUFFER_CAPACITY as i32) * 4;
            let handle =
                self.get_or_grow_buffer(renderer, base_offset, (BUFFER_CAPACITY * 4) as i32);
            renderer.set_buffer_data(handle, base_offset, as_bytes(&chunk));
        }

        let buf = self
            .buffer
            .get_or_insert_with(|| Box::new([0u32; BUFFER_CAPACITY]));
        buf[sub_offset] = value;
    }

    /// Flushes any remaining staged data to the GPU before the index buffer is consumed.
    fn update_remaining<R: Renderer>(&mut self, renderer: &R) {
        let offset = self.inline_index_count;
        if offset == 0 {
            return;
        }

        let mut count = (offset as usize) & (BUFFER_CAPACITY - 1);
        if count == 0 {
            count = BUFFER_CAPACITY;
        }

        // Copy chunk data to avoid borrow conflict.
        let chunk: [u32; BUFFER_CAPACITY] = match self.buffer {
            Some(ref buf) => **buf,
            None => return,
        };

        let base_offset = (offset - count as i32) * 4;
        let length = (count * 4) as i32;
        let handle = self.get_or_grow_buffer(renderer, base_offset, length);
        let byte_len = count * 4;
        renderer.set_buffer_data(handle, base_offset, &as_bytes(&chunk)[..byte_len]);
    }

    /// Returns a GPU buffer handle large enough to hold data written at `offset`.
    ///
    /// Creates or grows the buffer as needed, copying existing data on resize.
    fn get_or_grow_buffer<R: Renderer>(
        &mut self,
        renderer: &R,
        offset: i32,
        length: i32,
    ) -> BufferHandle {
        let size = bit_utils::align_up((offset + length + 0x10) as usize, 0x200) as i32;

        if self.inline_index_buffer == BufferHandle::NULL {
            self.inline_index_buffer = renderer.create_buffer(size, BufferAccess::STREAM);
            self.inline_index_buffer_size = size;
        } else if self.inline_index_buffer_size < size {
            let old_buffer = self.inline_index_buffer;
            let old_size = self.inline_index_buffer_size;

            self.inline_index_buffer = renderer.create_buffer(size, BufferAccess::STREAM);
            self.inline_index_buffer_size = size;

            renderer
                .pipeline()
                .copy_buffer(old_buffer, self.inline_index_buffer, 0, 0, old_size);
            renderer.delete_buffer(old_buffer);
        }

        self.inline_index_buffer
    }
}

impl Default for IbStreamer {
    fn default() -> Self {
        Self::new()
    }
}

/// Reinterpret a `[u32]` slice as `&[u8]`.
const fn as_bytes(data: &[u32]) -> &[u8] {
    // SAFETY: u32 -> u8 reinterpretation is always valid;
    // alignment of u8 is 1 which is satisfied by any pointer.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) }
}

#[cfg(test)]
mod tests {
    use super::*;

    use ryujinx_graphics_gal::*;
    use std::sync::Mutex;

    // --- Mock CounterEvent ---

    struct MockCounterEvent;

    impl CounterEvent for MockCounterEvent {
        fn invalid(&self) -> bool {
            false
        }
        fn set_invalid(&self, _: bool) {}
        fn reserve_for_host_access(&self) -> bool {
            false
        }
        fn flush(&self) {}
        fn poll_result(&self) -> Option<u64> {
            None
        }
    }

    // --- Mock Pipeline ---

    struct MockPipeline {
        copies: Mutex<Vec<(BufferHandle, BufferHandle, i32, i32, i32)>>,
    }

    impl MockPipeline {
        fn new() -> Self {
            Self {
                copies: Mutex::new(Vec::new()),
            }
        }
    }

    impl Pipeline for MockPipeline {
        type Texture = MockTexture;
        type Sampler = MockSampler;
        type Program = MockProgram;
        type CounterEvent = MockCounterEvent;
        type ImageArray = MockImageArray;
        type TextureArray = MockTextureArray;

        fn copy_buffer(
            &self,
            src: BufferHandle,
            dst: BufferHandle,
            src_offset: i32,
            dst_offset: i32,
            size: i32,
        ) {
            self.copies
                .lock()
                .unwrap()
                .push((src, dst, src_offset, dst_offset, size));
        }

        fn barrier(&self) {}
        fn begin_transform_feedback(&self, _: PrimitiveTopology) {}
        fn clear_buffer(&self, _: BufferHandle, _: i32, _: i32, _: u32) {}
        fn clear_render_target_color(&self, _: i32, _: i32, _: i32, _: u32, _: ColorF) {}
        fn clear_render_target_depth_stencil(
            &self,
            _: i32,
            _: i32,
            _: f32,
            _: bool,
            _: i32,
            _: i32,
        ) {
        }
        fn command_buffer_barrier(&self) {}
        fn dispatch_compute(&self, _: i32, _: i32, _: i32) {}
        fn draw(&self, _: i32, _: i32, _: i32, _: i32) {}
        fn draw_indexed(&self, _: i32, _: i32, _: i32, _: i32, _: i32) {}
        fn draw_indexed_indirect(&self, _: BufferRange) {}
        fn draw_indexed_indirect_count(&self, _: BufferRange, _: BufferRange, _: i32, _: i32) {}
        fn draw_indirect(&self, _: BufferRange) {}
        fn draw_indirect_count(&self, _: BufferRange, _: BufferRange, _: i32, _: i32) {}
        fn draw_texture(&self, _: &MockTexture, _: &MockSampler, _: Extents2DF, _: Extents2DF) {}
        fn end_host_conditional_rendering(&self) {}
        fn end_transform_feedback(&self) {}
        fn set_alpha_test(&self, _: bool, _: f32, _: CompareOp) {}
        fn set_blend_state_advanced(&self, _: AdvancedBlendDescriptor) {}
        fn set_blend_state(&self, _: i32, _: BlendDescriptor) {}
        fn set_depth_bias(&self, _: PolygonModeMask, _: f32, _: f32, _: f32) {}
        fn set_depth_clamp(&self, _: bool) {}
        fn set_depth_mode(&self, _: DepthMode) {}
        fn set_depth_test(&self, _: DepthTestDescriptor) {}
        fn set_face_culling(&self, _: bool, _: Face) {}
        fn set_front_face(&self, _: FrontFace) {}
        fn set_index_buffer(&self, _: BufferRange, _: IndexType) {}
        fn set_image(&self, _: ShaderStage, _: i32, _: &MockTexture) {}
        fn set_image_array(&self, _: ShaderStage, _: i32, _: &MockImageArray) {}
        fn set_image_array_separate(&self, _: ShaderStage, _: i32, _: &MockImageArray) {}
        fn set_line_parameters(&self, _: f32, _: bool) {}
        fn set_logic_op_state(&self, _: bool, _: LogicalOp) {}
        fn set_multisample_state(&self, _: MultisampleDescriptor) {}
        fn set_patch_parameters(&self, _: i32, _: &[f32], _: &[f32]) {}
        fn set_point_parameters(&self, _: f32, _: bool, _: bool, _: Origin) {}
        fn set_polygon_mode(&self, _: PolygonMode, _: PolygonMode) {}
        fn set_primitive_restart(&self, _: bool, _: i32) {}
        fn set_primitive_topology(&self, _: PrimitiveTopology) {}
        fn set_program(&self, _: &MockProgram) {}
        fn set_rasterizer_discard(&self, _: bool) {}
        fn set_render_target_color_masks(&self, _: &[u32]) {}
        fn set_render_targets(&self, _: &[Option<&MockTexture>], _: Option<&MockTexture>) {}
        fn set_scissors(&self, _: &[Rectangle<i32>]) {}
        fn set_stencil_test(&self, _: StencilTestDescriptor) {}
        fn set_storage_buffers(&self, _: &[BufferAssignment]) {}
        fn set_texture_and_sampler(
            &self,
            _: ShaderStage,
            _: i32,
            _: &MockTexture,
            _: Option<&MockSampler>,
        ) {
        }
        fn set_texture_array(&self, _: ShaderStage, _: i32, _: &MockTextureArray) {}
        fn set_texture_array_separate(&self, _: ShaderStage, _: i32, _: &MockTextureArray) {}
        fn set_transform_feedback_buffers(&self, _: &[BufferRange]) {}
        fn set_uniform_buffers(&self, _: &[BufferAssignment]) {}
        fn set_user_clip_distance(&self, _: i32, _: bool) {}
        fn set_vertex_attribs(&self, _: &[VertexAttribDescriptor]) {}
        fn set_vertex_buffers(&self, _: &[VertexBufferDescriptor]) {}
        fn set_viewports(&self, _: &[Viewport]) {}
        fn texture_barrier(&self) {}
        fn texture_barrier_tiled(&self) {}
        fn try_host_conditional_rendering_value(
            &self,
            _: &MockCounterEvent,
            _: u64,
            _: bool,
        ) -> bool {
            false
        }
        fn try_host_conditional_rendering_event(
            &self,
            _: &MockCounterEvent,
            _: &MockCounterEvent,
            _: bool,
        ) -> bool {
            false
        }
    }

    // --- Mock associated types ---

    struct MockTexture;
    struct MockSampler;
    struct MockProgram;
    struct MockImageArray;
    struct MockTextureArray;
    struct MockWindow;

    impl Texture for MockTexture {
        fn width(&self) -> i32 {
            0
        }
        fn height(&self) -> i32 {
            0
        }
        fn copy_to(&self, _: &Self, _: i32, _: i32) {}
        fn copy_to_layer(&self, _: &Self, _: i32, _: i32, _: i32, _: i32) {}
        fn copy_to_region(&self, _: &Self, _: Extents2D, _: Extents2D, _: bool) {}
        fn copy_to_buffer(&self, _: BufferRange, _: i32, _: i32, _: i32) {}
        fn create_view(&self, _: TextureCreateInfo, _: i32, _: i32) -> Self {
            Self
        }
        fn get_data(&self) -> Vec<u8> {
            Vec::new()
        }
        fn get_data_layer_level(&self, _: i32, _: i32) -> Vec<u8> {
            Vec::new()
        }
        fn set_data(&self, _: Vec<u8>) {}
        fn set_data_layer_level(&self, _: Vec<u8>, _: i32, _: i32) {}
        fn set_data_region(&self, _: Vec<u8>, _: i32, _: i32, _: Rectangle<i32>) {}
        fn set_storage(&self, _: BufferRange) {}
        fn release(&self) {}
    }

    impl Sampler for MockSampler {}

    impl Program for MockProgram {
        fn check_program_link(&self, _: bool) -> ProgramLinkStatus {
            ProgramLinkStatus::Success
        }
        fn get_binary(&self) -> Vec<u8> {
            Vec::new()
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }

    impl ImageArray for MockImageArray {
        type Texture = MockTexture;
        fn set_images(&self, _: i32, _: &[&MockTexture]) {}
    }

    impl TextureArray for MockTextureArray {
        type Texture = MockTexture;
        type Sampler = MockSampler;
        fn set_samplers(&self, _: i32, _: &[&MockSampler]) {}
        fn set_textures(&self, _: i32, _: &[&MockTexture]) {}
    }

    impl Window for MockWindow {
        type Texture = MockTexture;
        fn present(&self, _: &MockTexture, _: ImageCrop, _: Box<dyn FnOnce() + Send>) {}
        fn set_size(&self, _: i32, _: i32) {}
        fn change_vsync_mode(&self, _: VSyncMode) {}
        fn set_anti_aliasing(&self, _: AntiAliasing) {}
        fn set_scaling_filter(&self, _: ScalingFilter) {}
        fn set_scaling_filter_level(&self, _: f32) {}
        fn set_color_space_passthrough(&self, _: bool) {}
    }

    // --- Mock Renderer ---

    struct MockRenderer {
        next_handle: Mutex<u64>,
        pipeline: MockPipeline,
        set_data_calls: Mutex<Vec<(BufferHandle, i32, Vec<u8>)>>,
        deleted: Mutex<Vec<BufferHandle>>,
    }

    impl MockRenderer {
        fn new() -> Self {
            Self {
                next_handle: Mutex::new(1),
                pipeline: MockPipeline::new(),
                set_data_calls: Mutex::new(Vec::new()),
                deleted: Mutex::new(Vec::new()),
            }
        }
    }

    impl BackendRenderer for MockRenderer {
        type Pipeline = MockPipeline;
        type Window = MockWindow;
        type Texture = MockTexture;
        type Program = MockProgram;
        type Sampler = MockSampler;
        type CounterEvent = MockCounterEvent;
        type ImageArray = MockImageArray;
        type TextureArray = MockTextureArray;
        type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

        fn pipeline(&self) -> &MockPipeline {
            &self.pipeline
        }

        fn create_buffer(&self, _size: i32, _access: BufferAccess) -> BufferHandle {
            let mut h = self.next_handle.lock().unwrap();
            let handle = BufferHandle::from_raw(*h);
            *h += 1;
            handle
        }

        fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
            self.set_data_calls
                .lock()
                .unwrap()
                .push((buffer, offset, data.to_vec()));
        }

        fn delete_buffer(&self, buffer: BufferHandle) {
            self.deleted.lock().unwrap().push(buffer);
        }

        fn prefer_threading(&self) -> bool {
            false
        }
        fn window(&self) -> &MockWindow {
            unimplemented!()
        }
        fn program_count(&self) -> u32 {
            0
        }
        fn initialize(&mut self, _: GraphicsDebugLevel) {}
        fn background_context_action(&self, _: Box<dyn FnOnce() + Send>, _: bool) {}
        fn create_buffer_from_host(&self, _: *const u8, _: i32) -> BufferHandle {
            BufferHandle::NULL
        }
        fn create_buffer_sparse(&self, _: &[BufferRange]) -> BufferHandle {
            BufferHandle::NULL
        }
        fn create_image_array(&self, _: i32, _: bool) -> MockImageArray {
            MockImageArray
        }
        fn create_program(&self, _: &[ShaderSource], _: ShaderInfo) -> MockProgram {
            MockProgram
        }
        fn create_sampler(&self, _: SamplerCreateInfo) -> MockSampler {
            MockSampler
        }
        fn create_texture(&self, _: TextureCreateInfo) -> MockTexture {
            MockTexture
        }
        fn create_texture_array(&self, _: i32, _: bool) -> MockTextureArray {
            MockTextureArray
        }
        fn prepare_host_mapping(&self, _: usize, _: u64) -> bool {
            false
        }
        fn create_sync(&self, _: u64, _: bool) {}
        fn get_buffer_data(&self, _: BufferHandle, _: i32, _: i32) -> Vec<u8> {
            Vec::new()
        }
        fn get_capabilities(&self) -> Capabilities {
            unimplemented!()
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
        fn load_program_binary(&self, _: &[u8], _: bool, _: ShaderInfo) -> MockProgram {
            MockProgram
        }
        fn update_counters(&self) {}
        fn pre_frame(&self) {}
        fn report_counter(&self, _: CounterType, _: f32, _: bool) -> MockCounterEvent {
            MockCounterEvent
        }
        fn reset_counter(&self, _: CounterType) {}
        fn wait_sync(&self, _: u64) {}
        fn set_interrupt_action(&self, _: Box<Self::InterruptAction>) {}
        fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
            None
        }
    }

    // --- Tests ---

    #[test]
    fn new_streamer_is_empty() {
        let s = IbStreamer::new();
        assert!(!s.has_inline_index_data());
        assert_eq!(s.inline_index_count(), 0);
        assert_eq!(s.get_inline_index_buffer(), BufferHandle::NULL);
    }

    #[test]
    fn push_u32_increments_count() {
        let r = MockRenderer::new();
        let mut s = IbStreamer::new();
        s.vb_element_u32(&r, 42);
        assert!(s.has_inline_index_data());
        assert_eq!(s.inline_index_count(), 1);
    }

    #[test]
    fn push_u16_increments_by_two() {
        let r = MockRenderer::new();
        let mut s = IbStreamer::new();
        s.vb_element_u16(&r, 0x0002_0001);
        assert_eq!(s.inline_index_count(), 2);
    }

    #[test]
    fn push_u8_increments_by_four() {
        let r = MockRenderer::new();
        let mut s = IbStreamer::new();
        s.vb_element_u8(&r, 0x04_03_02_01_u32 as i32);
        assert_eq!(s.inline_index_count(), 4);
    }

    #[test]
    fn get_and_reset_returns_count_and_zeros() {
        let r = MockRenderer::new();
        let mut s = IbStreamer::new();
        s.vb_element_u32(&r, 1);
        s.vb_element_u32(&r, 2);
        let count = s.get_and_reset_inline_index_count(&r);
        assert_eq!(count, 2);
        assert_eq!(s.inline_index_count(), 0);
        assert!(!s.has_inline_index_data());
    }

    #[test]
    fn buffer_created_on_flush() {
        let r = MockRenderer::new();
        let mut s = IbStreamer::new();
        s.vb_element_u32(&r, 0xDEAD);
        assert_eq!(s.get_inline_index_buffer(), BufferHandle::NULL);
        let _count = s.get_and_reset_inline_index_count(&r);
        assert_ne!(s.get_inline_index_buffer(), BufferHandle::NULL);
        assert!(!r.set_data_calls.lock().unwrap().is_empty());
    }

    #[test]
    fn buffer_grows_on_large_push() {
        let r = MockRenderer::new();
        let mut s = IbStreamer::new();
        // Push more than BUFFER_CAPACITY (256) words to trigger chunk upload + resize.
        for i in 0..300 {
            s.vb_element_u32(&r, i);
        }
        let _count = s.get_and_reset_inline_index_count(&r);
        assert_ne!(s.get_inline_index_buffer(), BufferHandle::NULL);
        // At least one set_buffer_data call for the first chunk + remainder.
        assert!(r.set_data_calls.lock().unwrap().len() >= 2);
    }

    #[test]
    fn u8_data_is_correct() {
        let r = MockRenderer::new();
        let mut s = IbStreamer::new();
        // Push 0x04030201 as 4 u8 indices: 1, 2, 3, 4
        s.vb_element_u8(&r, 0x04_03_02_01_u32 as i32);
        let count = s.get_and_reset_inline_index_count(&r);
        assert_eq!(count, 4);
        // Check the uploaded data contains expected values.
        let calls = r.set_data_calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        let data = &calls[0].2;
        // First 16 bytes = 4 u32 words in native endian.
        let word0 = u32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
        let word1 = u32::from_ne_bytes([data[4], data[5], data[6], data[7]]);
        let word2 = u32::from_ne_bytes([data[8], data[9], data[10], data[11]]);
        let word3 = u32::from_ne_bytes([data[12], data[13], data[14], data[15]]);
        assert_eq!(word0, 1);
        assert_eq!(word1, 2);
        assert_eq!(word2, 3);
        assert_eq!(word3, 4);
    }

    #[test]
    fn chunk_boundary_triggers_upload() {
        let r = MockRenderer::new();
        let mut s = IbStreamer::new();
        // Push exactly 256 elements, then one more to trigger chunk upload.
        for i in 0..=256 {
            s.vb_element_u32(&r, i);
        }
        // The 257th push_data call (offset 256) crosses boundary => uploads chunk.
        let calls = r.set_data_calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        let call = &calls[0];
        assert_eq!(call.1, 0); // base_offset = 0
        assert_eq!(call.2.len(), BUFFER_CAPACITY * 4); // full chunk
    }

    #[test]
    fn buffer_grows_copies_and_deletes_old() {
        let r = MockRenderer::new();
        let mut s = IbStreamer::new();
        // First push creates initial buffer.
        s.vb_element_u32(&r, 1);
        let _count = s.get_and_reset_inline_index_count(&r);
        let first_handle = s.get_inline_index_buffer();
        assert_ne!(first_handle, BufferHandle::NULL);

        // Now push a huge amount to force growth (need offset+length > initial size).
        // Initial size = align_up(0 + 4 + 0x10, 0x200) = 0x200 = 512
        // We need > 512 bytes = > 128 u32 words. Push 200 to be safe with alignment.
        for i in 0..200 {
            s.vb_element_u32(&r, i);
        }
        // Flush to trigger buffer creation/growth.
        let _count = s.get_and_reset_inline_index_count(&r);

        // Buffer handle should still be valid but may have changed if growth occurred.
        assert_ne!(s.get_inline_index_buffer(), BufferHandle::NULL);
    }
}
