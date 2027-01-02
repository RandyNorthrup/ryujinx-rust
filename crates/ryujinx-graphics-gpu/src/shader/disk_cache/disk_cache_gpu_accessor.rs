// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU state and memory accessor for cached shader recompilation.
//!
//! [`DiskCacheGpuAccessor`] implements the shader crate's
//! [`GpuAccessor`](ryujinx_graphics_shader::gpu_accessor::GpuAccessor) trait
//! using cached data from disk instead of live GPU memory.

use std::sync::Arc;

use parking_lot::Mutex;
use ryujinx_graphics_gal::types::{Capabilities, TargetApi};
use ryujinx_graphics_shader::descriptors::SetBindingPair;
use ryujinx_graphics_shader::enums::{SamplerType, ShaderStage, TextureFormat};
use ryujinx_graphics_shader::gpu_accessor::GpuAccessor as GpuAccessorTrait;
use ryujinx_graphics_shader::program::GpuGraphicsState;

use crate::image::TextureTargetConverter;
use crate::shader::disk_cache::{DiskCacheLoadError, DiskCacheLoadResult};
use crate::shader::{GpuAccessorBase, ResourceCounts, ShaderSpecializationState};

/// GPU accessor that reads from cached shader data on disk.
///
/// Used during cache re-translation to provide the shader compiler with the
/// same GPU state that was active when the shader was originally compiled.
/// Reads shader code and constant buffer data from pre-loaded byte buffers,
/// and forwards state queries to the cached [`ShaderSpecializationState`].
///
/// If a required piece of cached data is missing, the error is stored
/// internally and can be retrieved via [`take_error`](Self::take_error)
/// after translation completes.
pub struct DiskCacheGpuAccessor {
    base: GpuAccessorBase,
    /// Pre-converted shader code as u64 words.
    data: Vec<u64>,
    /// Constant buffer 1 raw byte data.
    cb1_data: Vec<u8>,
    /// Cached specialization state (read-only source of truth).
    old_spec_state: Arc<ShaderSpecializationState>,
    /// New specialization state being built during recompilation.
    new_spec_state: Arc<Mutex<ShaderSpecializationState>>,
    stage_index: i32,
    is_vulkan: bool,
    has_geometry_shader: bool,
    supports_quads: bool,
    /// First error encountered during a trait method. The trait returns plain
    /// values (no `Result`), so errors are stored here for the caller to check
    /// after shader translation completes.
    error: Arc<Mutex<Option<DiskCacheLoadError>>>,
}

impl DiskCacheGpuAccessor {
    /// Creates a new disk cache GPU accessor.
    ///
    /// # Parameters
    /// - `capabilities`: Host GPU capabilities.
    /// - `data`: Raw shader code bytes from the cache.
    /// - `cb1_data`: Constant buffer 1 bytes from the cache.
    /// - `old_spec_state`: Cached specialization state from the original compilation.
    /// - `new_spec_state`: New specialization state being recorded for the recompilation.
    /// - `counts`: Shared resource counts across shader stages.
    /// - `stage_index`: Shader stage index (0-based).
    /// - `has_geometry_shader`: Whether a geometry shader is present in the pipeline.
    #[must_use]
    pub fn new(
        capabilities: Capabilities,
        data: Vec<u8>,
        cb1_data: Vec<u8>,
        old_spec_state: Arc<ShaderSpecializationState>,
        new_spec_state: Arc<Mutex<ShaderSpecializationState>>,
        counts: ResourceCounts,
        stage_index: i32,
        has_geometry_shader: bool,
    ) -> Self {
        let is_vulkan = capabilities.api == TargetApi::Vulkan;
        let supports_quads = capabilities.supports_quads;
        let base = GpuAccessorBase::new(capabilities, counts, stage_index);

        if stage_index == (ShaderStage::Geometry as i32) - 1 {
            // Only geometry shaders require the primitive topology.
            new_spec_state.lock().record_primitive_topology();
        }

        // Pre-convert byte data to u64 words for get_code.
        let code_words: Vec<u64> = data
            .chunks(8)
            .map(|chunk| {
                let mut buf = [0u8; 8];
                let len = chunk.len().min(8);
                buf[..len].copy_from_slice(&chunk[..len]);
                u64::from_le_bytes(buf)
            })
            .collect();

        Self {
            base,
            data: code_words,
            cb1_data,
            old_spec_state,
            new_spec_state,
            stage_index,
            is_vulkan,
            has_geometry_shader,
            supports_quads,
            error: Arc::new(Mutex::new(None)),
        }
    }

    /// Returns a shared handle to the internal error slot so callers that box
    /// this accessor into `Box<dyn GpuAccessor>` can inspect load failures
    /// after decode/translation finishes.
    #[must_use]
    pub fn error_slot(&self) -> Arc<Mutex<Option<DiskCacheLoadError>>> {
        Arc::clone(&self.error)
    }

    /// Takes the stored error, if any. Call after shader translation to check
    /// whether a cache load failure occurred.
    pub fn take_error(&self) -> Option<DiskCacheLoadError> {
        self.error.lock().take()
    }

    /// Stores an error if none has been set yet.
    fn set_error(&self, result: DiskCacheLoadResult) {
        let mut err = self.error.lock();
        if err.is_none() {
            *err = Some(DiskCacheLoadError::from_result(result));
        }
    }

    /// Gets the cached texture or sampler pool capacity.
    fn query_array_length_from_pool(&self, is_sampler: bool) -> i32 {
        if !self
            .old_spec_state
            .texture_array_from_pool_registered(is_sampler)
        {
            self.set_error(DiskCacheLoadResult::MissingTextureArrayLength);
            return 0;
        }

        let array_length = self
            .old_spec_state
            .get_texture_array_from_pool_length(is_sampler);
        self.new_spec_state
            .lock()
            .register_texture_array_length_from_pool(is_sampler, array_length);

        array_length
    }
}

impl GpuAccessorTrait for DiskCacheGpuAccessor {
    fn constant_buffer_1_read(&self, offset: i32) -> u32 {
        let off = offset as usize;
        if off + 4 > self.cb1_data.len() {
            self.set_error(DiskCacheLoadResult::InvalidCb1DataLength);
            return 0;
        }
        // Bounds checked above, so the 4-byte read cannot fail.
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(&self.cb1_data[off..off + 4]);
        u32::from_le_bytes(bytes)
    }

    fn log(&self, message: &str) {
        tracing::warn!(target: "gpu", "Shader translator: {}", message);
    }

    fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
        let word_offset = (address as usize) / 8;
        if word_offset >= self.data.len() {
            return &[];
        }
        &self.data[word_offset..]
    }

    fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
        self.base.create_constant_buffer_binding(index)
    }

    fn create_image_binding(&self, count: i32, is_buffer: bool) -> SetBindingPair {
        self.base.create_image_binding(count, is_buffer)
    }

    fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
        self.base.create_storage_buffer_binding(index)
    }

    fn create_texture_binding(&self, count: i32, is_buffer: bool) -> SetBindingPair {
        self.base.create_texture_binding(count, is_buffer)
    }

    fn create_extra_set(&self) -> i32 {
        self.base.create_extra_set()
    }

    fn query_compute_local_size_x(&self) -> i32 {
        self.old_spec_state.compute_state.local_size_x
    }

    fn query_compute_local_size_y(&self) -> i32 {
        self.old_spec_state.compute_state.local_size_y
    }

    fn query_compute_local_size_z(&self) -> i32 {
        self.old_spec_state.compute_state.local_size_z
    }

    fn query_compute_local_memory_size(&self) -> i32 {
        self.old_spec_state.compute_state.local_memory_size
    }

    fn query_compute_shared_memory_size(&self) -> i32 {
        self.old_spec_state.compute_state.shared_memory_size
    }

    fn query_constant_buffer_use(&self) -> u32 {
        let use_mask = self.old_spec_state.constant_buffer_use[self.stage_index as usize];
        self.new_spec_state
            .lock()
            .record_constant_buffer_use(self.stage_index as usize, use_mask);
        use_mask
    }

    fn query_graphics_state(&self) -> GpuGraphicsState {
        self.old_spec_state
            .graphics_state
            .create_shader_graphics_state(
                !self.is_vulkan,
                self.supports_quads,
                self.has_geometry_shader,
                self.is_vulkan || self.old_spec_state.graphics_state.y_negate_enabled,
            )
    }

    fn query_has_constant_buffer_draw_parameters(&self) -> bool {
        self.old_spec_state
            .graphics_state
            .has_constant_buffer_draw_parameters
    }

    fn query_has_unaligned_storage_buffer(&self) -> bool {
        self.old_spec_state
            .graphics_state
            .has_unaligned_storage_buffer
            || self
                .old_spec_state
                .compute_state
                .has_unaligned_storage_buffer
    }

    fn query_host_gather_bias_precision(&self) -> i32 {
        self.base.query_host_gather_bias_precision()
    }

    fn query_host_reduced_precision(&self) -> bool {
        self.base.query_host_reduced_precision()
    }

    fn query_host_has_front_facing_bug(&self) -> bool {
        self.base.query_host_has_front_facing_bug()
    }

    fn query_host_has_vector_indexing_bug(&self) -> bool {
        self.base.query_host_has_vector_indexing_bug()
    }

    fn query_host_storage_buffer_offset_alignment(&self) -> i32 {
        self.base.query_host_storage_buffer_offset_alignment()
    }

    fn query_host_subgroup_size(&self) -> i32 {
        self.base.query_host_subgroup_size()
    }

    fn query_host_maximum_compute_shared_memory_size(&self) -> i32 {
        self.base.query_host_maximum_compute_shared_memory_size()
    }

    fn query_host_supports_bgra_format(&self) -> bool {
        self.base.query_host_supports_bgra_format()
    }

    fn query_host_supports_fragment_shader_interlock(&self) -> bool {
        self.base.query_host_supports_fragment_shader_interlock()
    }

    fn query_host_supports_fragment_shader_ordering_intel(&self) -> bool {
        self.base
            .query_host_supports_fragment_shader_ordering_intel()
    }

    fn query_host_supports_geometry_shader(&self) -> bool {
        self.base.query_host_supports_geometry_shader()
    }

    fn query_host_supports_geometry_shader_passthrough(&self) -> bool {
        self.base.query_host_supports_geometry_shader_passthrough()
    }

    fn query_host_supports_image_load_formatted(&self) -> bool {
        self.base.query_host_supports_image_load_formatted()
    }

    fn query_host_supports_layer_vertex_tessellation(&self) -> bool {
        self.base.query_host_supports_layer_vertex_tessellation()
    }

    fn query_host_supports_non_constant_texture_offset(&self) -> bool {
        self.base.query_host_supports_non_constant_texture_offset()
    }

    fn query_host_supports_scaled_vertex_formats(&self) -> bool {
        self.base.query_host_supports_scaled_vertex_formats()
    }

    fn query_host_supports_separate_sampler(&self) -> bool {
        self.base.query_host_supports_separate_sampler()
    }

    fn query_host_supports_shader_ballot(&self) -> bool {
        self.base.query_host_supports_shader_ballot()
    }

    fn query_host_supports_shader_barrier_divergence(&self) -> bool {
        self.base.query_host_supports_shader_barrier_divergence()
    }

    fn query_host_supports_shader_float16(&self) -> bool {
        self.base.query_host_supports_shader_float16()
    }

    fn query_host_supports_demote_to_helper_invocation(&self) -> bool {
        self.base.query_host_supports_demote_to_helper_invocation()
    }

    fn query_host_supports_subgroup_quad(&self) -> bool {
        self.base.query_host_supports_subgroup_quad()
    }

    fn query_host_supports_subgroup_arithmetic(&self) -> bool {
        self.base.query_host_supports_subgroup_arithmetic()
    }

    fn query_host_supports_buffer_device_address(&self) -> bool {
        self.base.query_host_supports_buffer_device_address()
    }

    fn query_host_supports_shader_float64(&self) -> bool {
        self.base.query_host_supports_shader_float64()
    }

    fn query_host_supports_shader_non_uniform_indexing(&self) -> bool {
        self.base.query_host_supports_shader_non_uniform_indexing()
    }

    fn query_host_supports_snorm_buffer_texture_format(&self) -> bool {
        self.base.query_host_supports_snorm_buffer_texture_format()
    }

    fn query_host_supports_texture_gather_offsets(&self) -> bool {
        self.base.query_host_supports_texture_gather_offsets()
    }

    fn query_host_supports_texture_shadow_lod(&self) -> bool {
        self.base.query_host_supports_texture_shadow_lod()
    }

    fn query_host_supports_transform_feedback(&self) -> bool {
        self.base.query_host_supports_transform_feedback()
    }

    fn query_host_supports_viewport_index_vertex_tessellation(&self) -> bool {
        self.base
            .query_host_supports_viewport_index_vertex_tessellation()
    }

    fn query_host_supports_viewport_mask(&self) -> bool {
        self.base.query_host_supports_viewport_mask()
    }

    fn query_host_supports_depth_clip_control(&self) -> bool {
        self.base.query_host_supports_depth_clip_control()
    }

    fn query_sampler_array_length_from_pool(&self) -> i32 {
        self.query_array_length_from_pool(true)
    }

    fn query_sampler_type(&self, handle: i32, cbuf_slot: i32) -> SamplerType {
        if !self
            .old_spec_state
            .texture_registered(self.stage_index, handle, cbuf_slot)
        {
            self.set_error(DiskCacheLoadResult::MissingTextureDescriptor);
            return SamplerType::TEXTURE_2D;
        }
        self.new_spec_state
            .lock()
            .record_texture_sampler_type(self.stage_index, handle, cbuf_slot);
        let target = self
            .old_spec_state
            .get_texture_target(self.stage_index, handle, cbuf_slot);
        TextureTargetConverter::convert_sampler_type(target)
    }

    fn query_texture_array_length_from_buffer(&self, slot: i32) -> i32 {
        if !self
            .old_spec_state
            .texture_array_from_buffer_registered(self.stage_index, 0, slot)
        {
            self.set_error(DiskCacheLoadResult::MissingTextureArrayLength);
            return 0;
        }

        let array_length =
            self.old_spec_state
                .get_texture_array_from_buffer_length(self.stage_index, 0, slot);
        self.new_spec_state
            .lock()
            .register_texture_array_length_from_buffer(self.stage_index, 0, slot, array_length);

        array_length
    }

    fn query_texture_array_length_from_pool(&self) -> i32 {
        self.query_array_length_from_pool(false)
    }

    fn query_texture_format(&self, handle: i32, cbuf_slot: i32) -> TextureFormat {
        if !self
            .old_spec_state
            .texture_registered(self.stage_index, handle, cbuf_slot)
        {
            self.set_error(DiskCacheLoadResult::MissingTextureDescriptor);
            return TextureFormat::Unknown;
        }
        self.new_spec_state
            .lock()
            .record_texture_format(self.stage_index, handle, cbuf_slot);
        let (format, format_srgb) =
            self.old_spec_state
                .get_format(self.stage_index, handle, cbuf_slot);
        GpuAccessorBase::convert_to_texture_format(format, format_srgb)
    }

    fn query_texture_coord_normalized(&self, handle: i32, cbuf_slot: i32) -> bool {
        if !self
            .old_spec_state
            .texture_registered(self.stage_index, handle, cbuf_slot)
        {
            self.set_error(DiskCacheLoadResult::MissingTextureDescriptor);
            return true;
        }
        self.new_spec_state.lock().record_texture_coord_normalized(
            self.stage_index,
            handle,
            cbuf_slot,
        );
        self.old_spec_state
            .get_coord_normalized(self.stage_index, handle, cbuf_slot)
    }

    fn query_transform_feedback_enabled(&self) -> bool {
        self.old_spec_state.transform_feedback_descriptors.is_some()
    }

    fn query_transform_feedback_varying_locations(&self, buffer_index: i32) -> &[u8] {
        match &self.old_spec_state.transform_feedback_descriptors {
            Some(descs) => descs[buffer_index as usize].as_bytes(),
            None => &[],
        }
    }

    fn query_transform_feedback_stride(&self, buffer_index: i32) -> i32 {
        match &self.old_spec_state.transform_feedback_descriptors {
            Some(descs) => descs[buffer_index as usize].stride,
            None => 0,
        }
    }

    fn register_texture(&self, handle: i32, cbuf_slot: i32) {
        if !self
            .old_spec_state
            .texture_registered(self.stage_index, handle, cbuf_slot)
        {
            self.set_error(DiskCacheLoadResult::MissingTextureDescriptor);
            return;
        }

        let (format, format_srgb) =
            self.old_spec_state
                .get_format(self.stage_index, handle, cbuf_slot);
        let target = self
            .old_spec_state
            .get_texture_target(self.stage_index, handle, cbuf_slot);
        let coord_normalized =
            self.old_spec_state
                .get_coord_normalized(self.stage_index, handle, cbuf_slot);
        self.new_spec_state.lock().register_texture_raw(
            self.stage_index,
            handle,
            cbuf_slot,
            format,
            format_srgb,
            target,
            coord_normalized,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::TextureTarget;
    use crate::shader::{
        GpuChannelComputeState, GpuChannelGraphicsState, TransformFeedbackDescriptor,
    };
    use ryujinx_graphics_gal::types::TargetApi;

    fn test_caps() -> Capabilities {
        Capabilities {
            api: TargetApi::Vulkan,
            maximum_uniform_buffers_per_stage: 18,
            maximum_storage_buffers_per_stage: 16,
            maximum_textures_per_stage: 32,
            maximum_images_per_stage: 8,
            uniform_buffer_set_index: 0,
            storage_buffer_set_index: 1,
            texture_set_index: 2,
            image_set_index: 3,
            supports_quads: false,
            supports_transform_feedback: true,
            ..Capabilities::default()
        }
    }

    fn test_old_spec_state_compute() -> Arc<ShaderSpecializationState> {
        let compute_state = GpuChannelComputeState {
            local_size_x: 128,
            local_size_y: 2,
            local_size_z: 1,
            local_memory_size: 0x800,
            shared_memory_size: 0x4000,
            has_unaligned_storage_buffer: true,
        };
        let mut state = ShaderSpecializationState::new_compute(&compute_state);
        state.constant_buffer_use[0] = 0xFF;
        Arc::new(state)
    }

    fn test_old_spec_state_graphics() -> Arc<ShaderSpecializationState> {
        let gfx = GpuChannelGraphicsState {
            has_constant_buffer_draw_parameters: true,
            has_unaligned_storage_buffer: false,
            y_negate_enabled: true,
            ..GpuChannelGraphicsState::default()
        };
        let tfd = TransformFeedbackDescriptor::new(0, 64, 4, [0u32; 32]);
        let mut state = ShaderSpecializationState::new_graphics(&gfx, None, Some(vec![tfd]));
        state.constant_buffer_use[1] = 0x0F;
        Arc::new(state)
    }

    fn new_spec_state() -> Arc<Mutex<ShaderSpecializationState>> {
        Arc::new(Mutex::new(ShaderSpecializationState::new_compute(
            &GpuChannelComputeState::default(),
        )))
    }

    #[test]
    fn get_code_returns_u64_words() {
        // 16 bytes -> 2 u64 words
        let data = vec![1u8, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0];
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            data,
            vec![],
            test_old_spec_state_compute(),
            new_spec_state(),
            ResourceCounts::default(),
            0,
            false,
        );
        let code = accessor.get_code(0, 16);
        assert_eq!(code.len(), 2);
        assert_eq!(code[0], 1);
        assert_eq!(code[1], 2);

        // Offset by 8 bytes -> skip first word
        let code_offset = accessor.get_code(8, 8);
        assert_eq!(code_offset.len(), 1);
        assert_eq!(code_offset[0], 2);
    }

    #[test]
    fn get_code_out_of_range_returns_empty() {
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![0u8; 8],
            vec![],
            test_old_spec_state_compute(),
            new_spec_state(),
            ResourceCounts::default(),
            0,
            false,
        );
        let code = accessor.get_code(64, 8);
        assert_eq!(code, []);
    }

    #[test]
    fn constant_buffer_1_read_ok() {
        let cb1 = vec![0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44];
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            cb1,
            test_old_spec_state_compute(),
            new_spec_state(),
            ResourceCounts::default(),
            0,
            false,
        );

        assert_eq!(accessor.constant_buffer_1_read(0), 0xDDCCBBAA);
        assert_eq!(accessor.constant_buffer_1_read(4), 0x44332211);
        assert!(accessor.take_error().is_none());
    }

    #[test]
    fn constant_buffer_1_read_out_of_range_sets_error() {
        let cb1 = vec![0u8; 2];
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            cb1,
            test_old_spec_state_compute(),
            new_spec_state(),
            ResourceCounts::default(),
            0,
            false,
        );

        let val = accessor.constant_buffer_1_read(0);
        assert_eq!(val, 0);
        let err = accessor.take_error().expect("should have error");
        assert_eq!(err.result, DiskCacheLoadResult::InvalidCb1DataLength);
    }

    #[test]
    fn error_slot_observes_invalid_cb1_after_boxing() {
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            vec![],
            test_old_spec_state_compute(),
            new_spec_state(),
            ResourceCounts::default(),
            0,
            false,
        );
        let error_slot = accessor.error_slot();
        let boxed: Box<dyn GpuAccessorTrait> = Box::new(accessor);
        assert_eq!(boxed.constant_buffer_1_read(0), 0);
        let err = error_slot
            .lock()
            .take()
            .expect("error_slot must capture InvalidCb1DataLength");
        assert_eq!(err.result, DiskCacheLoadResult::InvalidCb1DataLength);
    }

    #[test]
    fn compute_state_queries() {
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            vec![],
            test_old_spec_state_compute(),
            new_spec_state(),
            ResourceCounts::default(),
            0,
            false,
        );

        assert_eq!(accessor.query_compute_local_size_x(), 128);
        assert_eq!(accessor.query_compute_local_size_y(), 2);
        assert_eq!(accessor.query_compute_local_size_z(), 1);
        assert_eq!(accessor.query_compute_local_memory_size(), 0x800);
        assert_eq!(accessor.query_compute_shared_memory_size(), 0x4000);
    }

    #[test]
    fn host_maximum_compute_shared_memory_size_delegates_to_capabilities() {
        let mut caps = test_caps();
        caps.maximum_compute_shared_memory_size = 32768;
        let accessor = DiskCacheGpuAccessor::new(
            caps,
            vec![],
            vec![],
            test_old_spec_state_compute(),
            new_spec_state(),
            ResourceCounts::default(),
            0,
            false,
        );

        assert_eq!(
            accessor.query_host_maximum_compute_shared_memory_size(),
            32768
        );
    }

    #[test]
    fn constant_buffer_use_records_to_new_state() {
        let ns = new_spec_state();
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            vec![],
            test_old_spec_state_compute(),
            ns.clone(),
            ResourceCounts::default(),
            0,
            false,
        );

        let mask = accessor.query_constant_buffer_use();
        assert_eq!(mask, 0xFF);
        assert_eq!(ns.lock().constant_buffer_use[0], 0xFF);
    }

    #[test]
    fn graphics_state_queries() {
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            vec![],
            test_old_spec_state_graphics(),
            new_spec_state(),
            ResourceCounts::default(),
            1,
            false,
        );

        assert!(accessor.query_has_constant_buffer_draw_parameters());
        assert!(!accessor.query_has_unaligned_storage_buffer());
    }

    #[test]
    fn unaligned_storage_buffer_from_compute_state() {
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            vec![],
            test_old_spec_state_compute(),
            new_spec_state(),
            ResourceCounts::default(),
            0,
            false,
        );

        assert!(accessor.query_has_unaligned_storage_buffer());
    }

    #[test]
    fn transform_feedback_queries() {
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            vec![],
            test_old_spec_state_graphics(),
            new_spec_state(),
            ResourceCounts::default(),
            1,
            false,
        );

        assert!(accessor.query_transform_feedback_enabled());
        assert_eq!(accessor.query_transform_feedback_stride(0), 64);

        let locs = accessor.query_transform_feedback_varying_locations(0);
        assert_ne!(locs, []);
    }

    #[test]
    fn pool_length_missing_sets_error() {
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            vec![],
            test_old_spec_state_compute(),
            new_spec_state(),
            ResourceCounts::default(),
            0,
            false,
        );

        let len = accessor.query_sampler_array_length_from_pool();
        assert_eq!(len, 0);
        let err = accessor.take_error().expect("should have error");
        assert_eq!(err.result, DiskCacheLoadResult::MissingTextureArrayLength);
    }

    #[test]
    fn buffer_array_length_missing_sets_error() {
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            vec![],
            test_old_spec_state_compute(),
            new_spec_state(),
            ResourceCounts::default(),
            0,
            false,
        );

        let len = accessor.query_texture_array_length_from_buffer(5);
        assert_eq!(len, 0);
        let err = accessor.take_error().expect("should have error");
        assert_eq!(err.result, DiskCacheLoadResult::MissingTextureArrayLength);
    }

    #[test]
    fn register_texture_missing_sets_error() {
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            vec![],
            test_old_spec_state_compute(),
            new_spec_state(),
            ResourceCounts::default(),
            0,
            false,
        );

        accessor.register_texture(42, 0);
        let err = accessor.take_error().expect("should have error");
        assert_eq!(err.result, DiskCacheLoadResult::MissingTextureDescriptor);
    }

    #[test]
    fn texture_queries_with_registered_textures() {
        // Build an old spec state with a registered texture.
        let gfx = GpuChannelGraphicsState::default();
        let mut state = ShaderSpecializationState::new_graphics(&gfx, None, None);
        state.register_texture_raw(0, 10, 0, 0x2A, true, TextureTarget::Texture2D, true);
        let old = Arc::new(state);

        let ns = new_spec_state();
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            vec![],
            old,
            ns,
            ResourceCounts::default(),
            0,
            false,
        );

        // query_sampler_type
        let st = accessor.query_sampler_type(10, 0);
        assert_eq!(st, SamplerType::TEXTURE_2D);

        // query_texture_format
        let fmt = accessor.query_texture_format(10, 0);
        let expected = GpuAccessorBase::convert_to_texture_format(0x2A, true);
        assert_eq!(fmt, expected);

        // query_texture_coord_normalized
        assert!(accessor.query_texture_coord_normalized(10, 0));

        // register_texture -> should succeed
        accessor.register_texture(10, 0);
        assert!(accessor.take_error().is_none());
    }

    #[test]
    fn geometry_stage_records_primitive_topology() {
        let ns = new_spec_state();
        let _accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            vec![],
            test_old_spec_state_graphics(),
            ns.clone(),
            ResourceCounts::default(),
            (ShaderStage::Geometry as i32) - 1,
            true,
        );

        assert!(ns.lock().is_primitive_topology_queried());
    }

    #[test]
    fn binding_allocation_through_base() {
        let accessor = DiskCacheGpuAccessor::new(
            test_caps(),
            vec![],
            vec![],
            test_old_spec_state_compute(),
            new_spec_state(),
            ResourceCounts::default(),
            0,
            false,
        );

        let cb = accessor.create_constant_buffer_binding(0);
        assert_eq!(cb.set_index, 0);

        let sb = accessor.create_storage_buffer_binding(0);
        assert_eq!(sb.set_index, 1);

        let tex = accessor.create_texture_binding(1, false);
        assert_eq!(tex.set_index, 2);

        let img = accessor.create_image_binding(1, false);
        assert_eq!(img.set_index, 3);
    }
}
