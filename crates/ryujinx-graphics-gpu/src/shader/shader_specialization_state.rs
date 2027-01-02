// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader specialization state for matching cached shaders against current GPU state.
//!
//! Tracks which GPU state fields a shader depends on, so cached shaders can
//! be reused when that specific state matches.

use std::collections::HashMap;
use std::io::{self, Read, Write};

use ryujinx_graphics_gal::{Capabilities, DepthMode, ProgramPipelineState};
use ryujinx_graphics_shader::enums::AttributeType;

use crate::image::{ITextureDescriptor, TextureTarget};
use crate::shader::disk_cache::BinarySerializer;
use crate::shader::{
    CachedShaderStage, GpuChannelComputeState, GpuChannelGraphicsState, GpuChannelPoolState,
    TransformFeedbackDescriptor,
};

/// Serialization magic: compute state.
const COMS_MAGIC: u32 = u32::from_le_bytes(*b"COMS");
/// Serialization magic: graphics state.
const GFXS_MAGIC: u32 = u32::from_le_bytes(*b"GFXS");
/// Serialization magic: transform feedback descriptor.
const TFBD_MAGIC: u32 = u32::from_le_bytes(*b"TFBD");
/// Serialization magic: texture key.
const TEXK_MAGIC: u32 = u32::from_le_bytes(*b"TEXK");
/// Serialization magic: texture specialization state.
const TEXS_MAGIC: u32 = u32::from_le_bytes(*b"TEXS");
/// Serialization magic: program pipeline state.
const PGPS_MAGIC: u32 = u32::from_le_bytes(*b"PGPS");

// ---------------------------------------------------------------------------
// Flags
// ---------------------------------------------------------------------------

bitflags::bitflags! {
    /// Flags indicating GPU state that is used by the shader.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct QueriedStateFlags: u32 {
        /// Primitive topology was queried.
        const PRIMITIVE_TOPOLOGY    = 1 << 1;
        /// Transform feedback state was queried.
        const TRANSFORM_FEEDBACK    = 1 << 3;
        /// Texture array length from buffer was queried.
        const TEXTURE_ARRAY_FROM_BUFFER = 1 << 4;
        /// Texture array length from pool was queried.
        const TEXTURE_ARRAY_FROM_POOL   = 1 << 5;
        /// Tessellation mode was queried (TES stage present).
        const TESSELLATION_MODE         = 1 << 6;
        /// Patch control points were queried (passthrough TCS synthesized).
        const PATCH_CONTROL_POINTS      = 1 << 7;
    }
}

bitflags::bitflags! {
    /// Flags indicating which texture state fields the shader depends on.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    struct QueriedTextureStateFlags: u32 {
        /// Texture format was queried.
        const TEXTURE_FORMAT   = 1 << 0;
        /// Sampler type was queried.
        const SAMPLER_TYPE     = 1 << 1;
        /// Coordinate normalization was queried.
        const COORD_NORMALIZED = 1 << 2;
    }
}

// ---------------------------------------------------------------------------
// Texture specialization data
// ---------------------------------------------------------------------------

/// State of a texture or image that is accessed by the shader.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
struct TextureSpecializationState {
    /// Flags indicating which state fields are relevant.
    queried_flags: QueriedTextureStateFlags,
    /// Encoded texture format value.
    format: u32,
    /// True if the texture format is sRGB.
    format_srgb: bool,
    /// Texture target.
    texture_target: TextureTarget,
    /// Whether coordinates are normalized (0..1) or not (0..Width/Height).
    coord_normalized: bool,
}

/// Texture binding key identifying a specific texture accessed by the shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
struct TextureKey {
    /// Shader stage index.
    stage_index: i32,
    /// Handle offset in words on the texture buffer.
    handle: i32,
    /// Constant buffer slot of the texture buffer (-1 for the texture buffer index register).
    cbuf_slot: i32,
}

impl TextureKey {
    const fn new(stage_index: i32, handle: i32, cbuf_slot: i32) -> Self {
        Self {
            stage_index,
            handle,
            cbuf_slot,
        }
    }
}

// ---------------------------------------------------------------------------
// Main struct
// ---------------------------------------------------------------------------

/// Shader specialization state.
///
/// Records which GPU state a compiled shader depends on, enabling cache
/// lookups without recompilation when the relevant state matches.
#[derive(Debug, Clone)]
pub struct ShaderSpecializationState {
    queried_state: QueriedStateFlags,
    compute: bool,
    constant_buffer_use_per_stage: u8,

    /// Compute engine state.
    pub compute_state: GpuChannelComputeState,
    /// 3D engine state.
    pub graphics_state: GpuChannelGraphicsState,
    /// Constant buffer use masks, per stage (up to 5).
    pub constant_buffer_use: [u32; 5],
    /// Pipeline state captured at shader compilation time.
    pub pipeline_state: Option<ProgramPipelineState>,
    /// Transform feedback descriptors active at shader compilation time.
    pub transform_feedback_descriptors: Option<Vec<TransformFeedbackDescriptor>>,
    /// Bitmask of vertex input attributes consumed by the vertex stage
    /// (`u32::MAX` when unknown / all attributes must be checked).
    used_vertex_attributes: u32,

    // Texture specialization tracking
    texture_specialization: HashMap<TextureKey, Box<TextureSpecializationState>>,
    texture_array_from_buffer_specialization: HashMap<TextureKey, i32>,
    texture_array_from_pool_specialization: HashMap<bool, i32>,

    // Pre-built lookup tables for fast matching (populated by `prepare`)
    all_textures: Vec<(TextureKey, Box<TextureSpecializationState>)>,
    texture_by_binding: Vec<Vec<Option<Box<TextureSpecializationState>>>>,
    image_by_binding: Vec<Vec<Option<Box<TextureSpecializationState>>>>,
    stage_has_texture_spec: [bool; 6],
    stage_has_image_spec: [bool; 6],
}

impl ShaderSpecializationState {
    // -------------------------------------------------------------------
    // Constructors
    // -------------------------------------------------------------------

    /// Creates an empty specialization state (used by deserialization).
    fn new_empty() -> Self {
        Self {
            queried_state: QueriedStateFlags::empty(),
            compute: false,
            constant_buffer_use_per_stage: 0,
            compute_state: GpuChannelComputeState::default(),
            graphics_state: GpuChannelGraphicsState::default(),
            constant_buffer_use: [0; 5],
            pipeline_state: None,
            transform_feedback_descriptors: None,
            used_vertex_attributes: u32::MAX,
            texture_specialization: HashMap::new(),
            texture_array_from_buffer_specialization: HashMap::new(),
            texture_array_from_pool_specialization: HashMap::new(),
            all_textures: Vec::new(),
            texture_by_binding: Vec::new(),
            image_by_binding: Vec::new(),
            stage_has_texture_spec: [false; 6],
            stage_has_image_spec: [false; 6],
        }
    }

    /// Creates a new specialization state for a compute shader.
    #[must_use]
    pub fn new_compute(state: &GpuChannelComputeState) -> Self {
        let mut s = Self::new_empty();
        s.compute_state = *state;
        s.compute = true;
        s
    }

    /// Creates a new specialization state for a graphics shader.
    #[must_use]
    pub fn new_graphics(
        state: &GpuChannelGraphicsState,
        pipeline_state: Option<ProgramPipelineState>,
        descriptors: Option<Vec<TransformFeedbackDescriptor>>,
    ) -> Self {
        let mut s = Self::new_empty();
        s.graphics_state = *state;
        s.compute = false;
        if descriptors.is_some() {
            s.queried_state |= QueriedStateFlags::TRANSFORM_FEEDBACK;
        }
        s.transform_feedback_descriptors = descriptors;
        s.pipeline_state = pipeline_state;
        s
    }

    /// Returns whether this is a compute shader specialization.
    #[must_use]
    pub const fn is_compute(&self) -> bool {
        self.compute
    }

    // -------------------------------------------------------------------
    // Prepare for binding lookups
    // -------------------------------------------------------------------

    /// Prepares the specialization state for quick binding lookups.
    pub fn prepare(&mut self, stages: &[Option<CachedShaderStage>]) {
        self.all_textures = self
            .texture_specialization
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect();

        self.texture_by_binding = Vec::with_capacity(stages.len());
        self.image_by_binding = Vec::with_capacity(stages.len());
        self.stage_has_texture_spec = [false; 6];
        self.stage_has_image_spec = [false; 6];

        for (i, stage_opt) in stages.iter().enumerate() {
            if let Some(stage) = stage_opt {
                if let Some(ref info) = stage.info {
                    let stage_index = if i == 0 { 0 } else { (i as i32) - 1 }.max(0);

                    let tex_bindings: Vec<Option<Box<TextureSpecializationState>>> = info
                        .textures
                        .iter()
                        .map(|tex| {
                            self.get_texture_spec_state(
                                stage_index,
                                tex.handle_index,
                                tex.cbuf_slot,
                            )
                            .cloned()
                        })
                        .collect();

                    let img_bindings: Vec<Option<Box<TextureSpecializationState>>> = info
                        .images
                        .iter()
                        .map(|img| {
                            self.get_texture_spec_state(
                                stage_index,
                                img.handle_index,
                                img.cbuf_slot,
                            )
                            .cloned()
                        })
                        .collect();

                    if i < self.stage_has_texture_spec.len() {
                        self.stage_has_texture_spec[i] = tex_bindings.iter().any(Option::is_some);
                    }
                    if i < self.stage_has_image_spec.len() {
                        self.stage_has_image_spec[i] = img_bindings.iter().any(Option::is_some);
                    }
                    self.texture_by_binding.push(tex_bindings);
                    self.image_by_binding.push(img_bindings);
                } else {
                    self.texture_by_binding.push(Vec::new());
                    self.image_by_binding.push(Vec::new());
                }
            } else {
                self.texture_by_binding.push(Vec::new());
                self.image_by_binding.push(Vec::new());
            }
        }
    }

    /// Returns `true` if `stage_idx` (index into `stages`: `0` = compute/vertexA,
    /// `1..=5` = graphics stages) has any per-texture specialization entries.
    #[must_use]
    pub fn stage_has_texture_spec(&self, stage_idx: usize) -> bool {
        self.stage_has_texture_spec
            .get(stage_idx)
            .copied()
            .unwrap_or(false)
    }

    /// Returns `true` if `stage_idx` (index into `stages`: `0` = compute/`vertexA`,
    /// `1..=5` = graphics stages) has any per-image specialization entries.
    #[must_use]
    pub fn stage_has_image_spec(&self, stage_idx: usize) -> bool {
        self.stage_has_image_spec
            .get(stage_idx)
            .copied()
            .unwrap_or(false)
    }

    // -------------------------------------------------------------------
    // Record / Register methods
    // -------------------------------------------------------------------

    /// Records that the shader accesses the primitive topology state.
    pub fn record_primitive_topology(&mut self) {
        self.queried_state |= QueriedStateFlags::PRIMITIVE_TOPOLOGY;
    }

    /// Records that the shader depends on the tessellation mode (TES present).
    pub fn record_tessellation_mode(&mut self) {
        self.queried_state |= QueriedStateFlags::TESSELLATION_MODE;
    }

    /// Records that the shader depends on `patch_control_points` (passthrough TCS active).
    pub fn record_patch_control_points(&mut self) {
        self.queried_state |= QueriedStateFlags::PATCH_CONTROL_POINTS;
    }

    /// Records the bitmask of vertex input attributes actually read by the vertex stage.
    pub const fn record_used_vertex_attributes(&mut self, mask: u32) {
        self.used_vertex_attributes = mask;
    }

    /// Records that the shader accesses the constant buffer use state.
    pub const fn record_constant_buffer_use(&mut self, stage_index: usize, use_mask: u32) {
        if stage_index < 5 {
            self.constant_buffer_use[stage_index] = use_mask;
            self.constant_buffer_use_per_stage |= 1 << stage_index;
        }
    }

    /// Registers a texture accessed by the shader (from a descriptor).
    pub fn register_texture<D: ITextureDescriptor>(
        &mut self,
        stage_index: i32,
        handle: i32,
        cbuf_slot: i32,
        descriptor: &D,
    ) {
        let state = self.get_or_create_texture_spec_state(stage_index, handle, cbuf_slot);
        state.format = descriptor.unpack_format();
        state.format_srgb = descriptor.unpack_srgb();
        state.texture_target = descriptor.unpack_texture_target();
        state.coord_normalized = descriptor.unpack_texture_coord_normalized();
    }

    /// Registers a texture accessed by the shader (from raw values).
    #[allow(clippy::too_many_arguments)]
    pub fn register_texture_raw(
        &mut self,
        stage_index: i32,
        handle: i32,
        cbuf_slot: i32,
        format: u32,
        format_srgb: bool,
        target: TextureTarget,
        coord_normalized: bool,
    ) {
        let state = self.get_or_create_texture_spec_state(stage_index, handle, cbuf_slot);
        state.format = format;
        state.format_srgb = format_srgb;
        state.texture_target = target;
        state.coord_normalized = coord_normalized;
    }

    /// Registers the length of a texture array calculated from a constant buffer size.
    pub fn register_texture_array_length_from_buffer(
        &mut self,
        stage_index: i32,
        handle: i32,
        cbuf_slot: i32,
        length: i32,
    ) {
        self.texture_array_from_buffer_specialization
            .insert(TextureKey::new(stage_index, handle, cbuf_slot), length);
        self.queried_state |= QueriedStateFlags::TEXTURE_ARRAY_FROM_BUFFER;
    }

    /// Registers the length of a texture array calculated from a texture or sampler pool capacity.
    pub fn register_texture_array_length_from_pool(&mut self, is_sampler: bool, length: i32) {
        self.texture_array_from_pool_specialization
            .insert(is_sampler, length);
        self.queried_state |= QueriedStateFlags::TEXTURE_ARRAY_FROM_POOL;
    }

    /// Records that the texture format was queried during shader translation.
    pub fn record_texture_format(&mut self, stage_index: i32, handle: i32, cbuf_slot: i32) {
        let state = self.get_or_create_texture_spec_state(stage_index, handle, cbuf_slot);
        state.queried_flags |= QueriedTextureStateFlags::TEXTURE_FORMAT;
    }

    /// Records that the sampler type was queried during shader translation.
    pub fn record_texture_sampler_type(&mut self, stage_index: i32, handle: i32, cbuf_slot: i32) {
        let state = self.get_or_create_texture_spec_state(stage_index, handle, cbuf_slot);
        state.queried_flags |= QueriedTextureStateFlags::SAMPLER_TYPE;
    }

    /// Records that the coordinate normalization of a texture was queried during shader translation.
    pub fn record_texture_coord_normalized(
        &mut self,
        stage_index: i32,
        handle: i32,
        cbuf_slot: i32,
    ) {
        let state = self.get_or_create_texture_spec_state(stage_index, handle, cbuf_slot);
        state.queried_flags |= QueriedTextureStateFlags::COORD_NORMALIZED;
    }

    // -------------------------------------------------------------------
    // Query methods
    // -------------------------------------------------------------------

    /// Checks if primitive topology was queried by the shader.
    #[must_use]
    pub const fn is_primitive_topology_queried(&self) -> bool {
        self.queried_state
            .contains(QueriedStateFlags::PRIMITIVE_TOPOLOGY)
    }

    /// Checks if a given texture was registered on this specialization state.
    #[must_use]
    pub fn texture_registered(&self, stage_index: i32, handle: i32, cbuf_slot: i32) -> bool {
        self.get_texture_spec_state(stage_index, handle, cbuf_slot)
            .is_some()
    }

    /// Checks if a given texture array (from constant buffer) was registered.
    #[must_use]
    pub fn texture_array_from_buffer_registered(
        &self,
        stage_index: i32,
        handle: i32,
        cbuf_slot: i32,
    ) -> bool {
        self.texture_array_from_buffer_specialization
            .contains_key(&TextureKey::new(stage_index, handle, cbuf_slot))
    }

    /// Checks if a given texture array (from a sampler/texture pool) was registered.
    #[must_use]
    pub fn texture_array_from_pool_registered(&self, is_sampler: bool) -> bool {
        self.texture_array_from_pool_specialization
            .contains_key(&is_sampler)
    }

    /// Gets the recorded format of a given texture.
    #[must_use]
    pub fn get_format(&self, stage_index: i32, handle: i32, cbuf_slot: i32) -> (u32, bool) {
        let state = &self.texture_specialization[&TextureKey::new(stage_index, handle, cbuf_slot)];
        (state.format, state.format_srgb)
    }

    /// Gets the recorded target of a given texture.
    #[must_use]
    pub fn get_texture_target(
        &self,
        stage_index: i32,
        handle: i32,
        cbuf_slot: i32,
    ) -> TextureTarget {
        self.texture_specialization[&TextureKey::new(stage_index, handle, cbuf_slot)].texture_target
    }

    /// Gets the recorded coordinate normalization state of a given texture.
    #[must_use]
    pub fn get_coord_normalized(&self, stage_index: i32, handle: i32, cbuf_slot: i32) -> bool {
        self.texture_specialization[&TextureKey::new(stage_index, handle, cbuf_slot)]
            .coord_normalized
    }

    /// Gets the recorded length of a given texture array (from constant buffer).
    #[must_use]
    pub fn get_texture_array_from_buffer_length(
        &self,
        stage_index: i32,
        handle: i32,
        cbuf_slot: i32,
    ) -> i32 {
        self.texture_array_from_buffer_specialization
            [&TextureKey::new(stage_index, handle, cbuf_slot)]
    }

    /// Gets the recorded length of a given texture array (from a sampler or texture pool).
    #[must_use]
    pub fn get_texture_array_from_pool_length(&self, is_sampler: bool) -> i32 {
        self.texture_array_from_pool_specialization[&is_sampler]
    }

    // -------------------------------------------------------------------
    // Matching methods
    // -------------------------------------------------------------------

    /// Checks if the recorded state matches the current GPU 3D engine state.
    ///
    /// This checks all non-texture graphics state fields.
    /// Returns `false` if any recorded state field differs from current state.
    #[allow(clippy::too_many_arguments)]
    pub fn matches_graphics(
        &self,
        capabilities: &Capabilities,
        _pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        vertex_as_compute: bool,
        uses_draw_parameters: bool,
        _check_textures: bool,
        may_convert_vtg_to_compute: bool,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> bool {
        if graphics_state.viewport_transform_disable
            != self.graphics_state.viewport_transform_disable
        {
            return false;
        }

        let this_a2c_dither = self.graphics_state.alpha_to_coverage_enable
            && self.graphics_state.alpha_to_coverage_dither_enable;
        let other_a2c_dither = graphics_state.alpha_to_coverage_enable
            && graphics_state.alpha_to_coverage_dither_enable;

        if other_a2c_dither != this_a2c_dither {
            return false;
        }

        if graphics_state.depth_mode != self.graphics_state.depth_mode {
            return false;
        }

        if graphics_state.alpha_test_enable != self.graphics_state.alpha_test_enable {
            return false;
        }

        if self.graphics_state.alpha_test_enable
            && (graphics_state.alpha_test_compare != self.graphics_state.alpha_test_compare
                || graphics_state.alpha_test_reference != self.graphics_state.alpha_test_reference)
        {
            return false;
        }

        if self
            .queried_state
            .contains(QueriedStateFlags::TESSELLATION_MODE)
            && graphics_state.tessellation_mode != self.graphics_state.tessellation_mode
        {
            return false;
        }

        if self
            .queried_state
            .contains(QueriedStateFlags::PATCH_CONTROL_POINTS)
            && graphics_state.patch_control_points.clamp(1, 32)
                != self.graphics_state.patch_control_points.clamp(1, 32)
        {
            return false;
        }

        if may_convert_vtg_to_compute && !vertex_as_compute {
            for index in 0..graphics_state.attribute_types.len() {
                let l_type =
                    filter_attribute_type(capabilities, graphics_state.attribute_types[index]);
                let r_type =
                    filter_attribute_type(capabilities, self.graphics_state.attribute_types[index]);
                if l_type != r_type {
                    return false;
                }
            }
        } else if vertex_as_compute {
            let mut mask = self.used_vertex_attributes;
            while mask != 0 {
                let index = mask.trailing_zeros() as usize;
                if graphics_state.attribute_types[index]
                    != self.graphics_state.attribute_types[index]
                {
                    return false;
                }
                mask &= !(1u32 << index);
            }
        } else if graphics_state.attribute_types != self.graphics_state.attribute_types {
            return false;
        }

        if uses_draw_parameters
            && graphics_state.has_constant_buffer_draw_parameters
                != self.graphics_state.has_constant_buffer_draw_parameters
        {
            return false;
        }

        if graphics_state.has_unaligned_storage_buffer
            != self.graphics_state.has_unaligned_storage_buffer
        {
            return false;
        }

        if capabilities.needs_fragment_output_specialization
            && graphics_state.fragment_output_types != self.graphics_state.fragment_output_types
        {
            return false;
        }

        if graphics_state.dual_source_blend_enable != self.graphics_state.dual_source_blend_enable {
            return false;
        }

        if graphics_state.y_negate_enabled != self.graphics_state.y_negate_enabled {
            return false;
        }

        self.matches_constant_buffer_use(false, cb_use_mask_provider)
    }

    /// Checks if the recorded state matches the current GPU compute engine state.
    pub fn matches_compute(
        &self,
        _pool_state: &GpuChannelPoolState,
        compute_state: &GpuChannelComputeState,
        _check_textures: bool,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> bool {
        if compute_state.has_unaligned_storage_buffer
            != self.compute_state.has_unaligned_storage_buffer
            || compute_state.shared_memory_size != self.compute_state.shared_memory_size
            || compute_state.local_size_x != self.compute_state.local_size_x
            || compute_state.local_size_y != self.compute_state.local_size_y
            || compute_state.local_size_z != self.compute_state.local_size_z
        {
            return false;
        }

        self.matches_constant_buffer_use(true, cb_use_mask_provider)
    }

    /// Checks constant buffer usage masks against the current state.
    fn matches_constant_buffer_use(
        &self,
        is_compute: bool,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> bool {
        let mut mask = u32::from(self.constant_buffer_use_per_stage);

        while mask != 0 {
            let index = mask.trailing_zeros() as usize;
            let use_mask = cb_use_mask_provider(is_compute, index);

            if self.constant_buffer_use[index] != use_mask {
                return false;
            }

            mask &= !(1 << index);
        }

        true
    }

    /// Checks if a texture specialization state matches a descriptor.
    fn matches_texture_state<D: ITextureDescriptor>(
        state: &TextureSpecializationState,
        descriptor: &D,
    ) -> bool {
        if state
            .queried_flags
            .contains(QueriedTextureStateFlags::TEXTURE_FORMAT)
            && (state.format != descriptor.unpack_format()
                || state.format_srgb != descriptor.unpack_srgb())
        {
            return false;
        }
        if state
            .queried_flags
            .contains(QueriedTextureStateFlags::SAMPLER_TYPE)
            && state.texture_target != descriptor.unpack_texture_target()
        {
            return false;
        }
        if state
            .queried_flags
            .contains(QueriedTextureStateFlags::COORD_NORMALIZED)
            && state.coord_normalized != descriptor.unpack_texture_coord_normalized()
        {
            return false;
        }
        true
    }

    /// Checks if the recorded texture state for a given texture binding matches a descriptor.
    #[must_use]
    pub fn matches_texture<D: ITextureDescriptor>(
        &self,
        stage: usize,
        index: usize,
        descriptor: &D,
    ) -> bool {
        if let Some(bindings) = self.texture_by_binding.get(stage) {
            if let Some(Some(state)) = bindings.get(index) {
                return Self::matches_texture_state(state, descriptor);
            }
        }
        true
    }

    /// Checks if the recorded texture state for a given image binding matches a descriptor.
    #[must_use]
    pub fn matches_image<D: ITextureDescriptor>(
        &self,
        stage: usize,
        index: usize,
        descriptor: &D,
    ) -> bool {
        if let Some(bindings) = self.image_by_binding.get(stage) {
            if let Some(Some(state)) = bindings.get(index) {
                return Self::matches_texture_state(state, descriptor);
            }
        }
        true
    }

    /// Populates pipeline state with defaults based on specialization state.
    const fn prepare_pipeline_state(&self, pipeline_state: &mut ProgramPipelineState) {
        if !self.compute {
            pipeline_state.depth_mode = if self.graphics_state.depth_mode {
                DepthMode::MinusOneToOne
            } else {
                DepthMode::ZeroToOne
            };
        }
    }

    // -------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------

    /// Gets or creates the texture spec state for a given texture.
    fn get_or_create_texture_spec_state(
        &mut self,
        stage_index: i32,
        handle: i32,
        cbuf_slot: i32,
    ) -> &mut TextureSpecializationState {
        let key = TextureKey::new(stage_index, handle, cbuf_slot);
        self.texture_specialization
            .entry(key)
            .or_insert_with(|| Box::new(TextureSpecializationState::default()))
    }

    /// Gets the texture spec state for a given texture, if present.
    fn get_texture_spec_state(
        &self,
        stage_index: i32,
        handle: i32,
        cbuf_slot: i32,
    ) -> Option<&Box<TextureSpecializationState>> {
        let key = TextureKey::new(stage_index, handle, cbuf_slot);
        self.texture_specialization.get(&key)
    }

    // -------------------------------------------------------------------
    // Serialization
    // -------------------------------------------------------------------

    /// Reads a shader specialization state from a binary serializer.
    ///
    /// # Errors
    /// Returns an error if the stream is corrupted or magic mismatches.
    pub fn read<R: Read>(
        reader: &mut BinarySerializer<R>,
    ) -> Result<Self, crate::shader::disk_cache::DiskCacheLoadError> {
        let mut spec_state = Self::new_empty();

        let queried_bits: u32 = reader.read_pod()?;
        spec_state.queried_state = QueriedStateFlags::from_bits_truncate(queried_bits);

        spec_state.compute = reader.read_pod::<u8>()? != 0;

        if spec_state.compute {
            spec_state.compute_state = reader.read_with_magic_and_size(COMS_MAGIC)?;
        } else {
            spec_state.graphics_state = reader.read_with_magic_and_size(GFXS_MAGIC)?;
        }

        spec_state.constant_buffer_use_per_stage = reader.read_pod()?;
        if (spec_state.constant_buffer_use_per_stage & !0x1F) != 0 {
            return Err(
                crate::shader::disk_cache::DiskCacheLoadResult::FileCorruptedGeneric.into(),
            );
        }

        let mut mask = u32::from(spec_state.constant_buffer_use_per_stage);
        while mask != 0 {
            let index = mask.trailing_zeros() as usize;
            spec_state.constant_buffer_use[index] = reader.read_pod()?;
            mask &= !(1 << index);
        }

        let has_pipeline_state: u8 = reader.read_pod()?;
        if has_pipeline_state != 0 {
            let mut pipeline_state: ProgramPipelineState =
                reader.read_with_magic_and_size(PGPS_MAGIC)?;
            spec_state.prepare_pipeline_state(&mut pipeline_state);
            spec_state.pipeline_state = Some(pipeline_state);
        }

        if spec_state
            .queried_state
            .contains(QueriedStateFlags::TRANSFORM_FEEDBACK)
        {
            let tf_count: u16 = reader.read_pod()?;
            let mut descriptors = Vec::with_capacity(tf_count as usize);
            for _ in 0..tf_count {
                descriptors.push(reader.read_with_magic_and_size(TFBD_MAGIC)?);
            }
            spec_state.transform_feedback_descriptors = Some(descriptors);
        }

        let tex_count: u16 = reader.read_pod()?;
        for _ in 0..tex_count {
            let texture_key: TextureKey = reader.read_with_magic_and_size(TEXK_MAGIC)?;
            let texture_state: TextureSpecializationState =
                reader.read_with_magic_and_size(TEXS_MAGIC)?;
            spec_state
                .texture_specialization
                .insert(texture_key, Box::new(texture_state));
        }

        if spec_state
            .queried_state
            .contains(QueriedStateFlags::TEXTURE_ARRAY_FROM_BUFFER)
        {
            let count: u16 = reader.read_pod()?;
            for _ in 0..count {
                let texture_key: TextureKey = reader.read_with_magic_and_size(TEXK_MAGIC)?;
                let length: i32 = reader.read_pod()?;
                spec_state
                    .texture_array_from_buffer_specialization
                    .insert(texture_key, length);
            }
        }

        if spec_state
            .queried_state
            .contains(QueriedStateFlags::TEXTURE_ARRAY_FROM_POOL)
        {
            let count: u16 = reader.read_pod()?;
            for _ in 0..count {
                let key_byte: u8 = reader.read_with_magic_and_size(TEXK_MAGIC)?;
                let length: i32 = reader.read_pod()?;
                spec_state
                    .texture_array_from_pool_specialization
                    .insert(key_byte != 0, length);
            }
        }

        Ok(spec_state)
    }

    /// Serializes the shader specialization state to a binary writer.
    ///
    /// # Errors
    /// Returns an error if writing to the stream fails.
    pub fn write<W: Write>(&self, writer: &mut BinarySerializer<W>) -> io::Result<()> {
        writer.write_pod(&self.queried_state.bits())?;
        writer.write_pod(&u8::from(self.compute))?;

        if self.compute {
            writer.write_with_magic_and_size(&self.compute_state, COMS_MAGIC)?;
        } else {
            writer.write_with_magic_and_size(&self.graphics_state, GFXS_MAGIC)?;
        }

        writer.write_pod(&self.constant_buffer_use_per_stage)?;

        let mut mask = u32::from(self.constant_buffer_use_per_stage);
        while mask != 0 {
            let index = mask.trailing_zeros() as usize;
            writer.write_pod(&self.constant_buffer_use[index])?;
            mask &= !(1 << index);
        }

        let has_pipeline = u8::from(self.pipeline_state.is_some());
        writer.write_pod(&has_pipeline)?;

        if let Some(ref pipeline_state) = self.pipeline_state {
            writer.write_with_magic_and_size(pipeline_state, PGPS_MAGIC)?;
        }

        if self
            .queried_state
            .contains(QueriedStateFlags::TRANSFORM_FEEDBACK)
        {
            if let Some(ref descriptors) = self.transform_feedback_descriptors {
                let tf_count = descriptors.len() as u16;
                writer.write_pod(&tf_count)?;
                for desc in descriptors {
                    writer.write_with_magic_and_size(desc, TFBD_MAGIC)?;
                }
            }
        }

        let tex_count = self.texture_specialization.len() as u16;
        writer.write_pod(&tex_count)?;

        for (key, state) in &self.texture_specialization {
            writer.write_with_magic_and_size(key, TEXK_MAGIC)?;
            writer.write_with_magic_and_size(state.as_ref(), TEXS_MAGIC)?;
        }

        if self
            .queried_state
            .contains(QueriedStateFlags::TEXTURE_ARRAY_FROM_BUFFER)
        {
            let count = self.texture_array_from_buffer_specialization.len() as u16;
            writer.write_pod(&count)?;
            for (key, &length) in &self.texture_array_from_buffer_specialization {
                writer.write_with_magic_and_size(key, TEXK_MAGIC)?;
                writer.write_pod(&length)?;
            }
        }

        if self
            .queried_state
            .contains(QueriedStateFlags::TEXTURE_ARRAY_FROM_POOL)
        {
            let count = self.texture_array_from_pool_specialization.len() as u16;
            writer.write_pod(&count)?;
            for (&key, &length) in &self.texture_array_from_pool_specialization {
                writer.write_with_magic_and_size(&u8::from(key), TEXK_MAGIC)?;
                writer.write_pod(&length)?;
            }
        }

        Ok(())
    }
}

/// Converts special vertex attribute groups to their generic equivalents for comparison.
fn filter_attribute_type(capabilities: &Capabilities, attr_type: AttributeType) -> AttributeType {
    let filtered = attr_type & !(AttributeType::PACKED | AttributeType::PACKED_RGB10A2_SIGNED);

    if capabilities.supports_scaled_vertex_formats
        && (filtered == AttributeType::SSCALED || filtered == AttributeType::USCALED)
    {
        return AttributeType::FLOAT;
    }

    filtered
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn make_default_graphics_state() -> GpuChannelGraphicsState {
        GpuChannelGraphicsState::default()
    }

    fn make_default_compute_state() -> GpuChannelComputeState {
        GpuChannelComputeState::default()
    }

    #[test]
    fn compute_constructor() {
        let cs = make_default_compute_state();
        let spec = ShaderSpecializationState::new_compute(&cs);
        assert!(spec.is_compute());
        assert!(spec.pipeline_state.is_none());
        assert!(spec.transform_feedback_descriptors.is_none());
    }

    #[test]
    fn graphics_constructor() {
        let gs = make_default_graphics_state();
        let spec = ShaderSpecializationState::new_graphics(&gs, None, None);
        assert!(!spec.is_compute());
    }

    #[test]
    fn graphics_with_transform_feedback() {
        let gs = make_default_graphics_state();
        let tfd = vec![TransformFeedbackDescriptor::new(0, 16, 2, [0; 32])];
        let spec = ShaderSpecializationState::new_graphics(&gs, None, Some(tfd));
        assert!(spec.transform_feedback_descriptors.is_some());
        assert!(
            spec.queried_state
                .contains(QueriedStateFlags::TRANSFORM_FEEDBACK)
        );
    }

    #[test]
    fn record_primitive_topology() {
        let cs = make_default_compute_state();
        let mut spec = ShaderSpecializationState::new_compute(&cs);
        assert!(!spec.is_primitive_topology_queried());
        spec.record_primitive_topology();
        assert!(spec.is_primitive_topology_queried());
    }

    #[test]
    fn record_constant_buffer_use() {
        let cs = make_default_compute_state();
        let mut spec = ShaderSpecializationState::new_compute(&cs);
        spec.record_constant_buffer_use(0, 0xFF);
        spec.record_constant_buffer_use(2, 0x0F);
        assert_eq!(spec.constant_buffer_use[0], 0xFF);
        assert_eq!(spec.constant_buffer_use[1], 0);
        assert_eq!(spec.constant_buffer_use[2], 0x0F);
        assert_eq!(spec.constant_buffer_use_per_stage, 0b00000101);
    }

    #[test]
    fn register_and_get_texture() {
        let cs = make_default_compute_state();
        let mut spec = ShaderSpecializationState::new_compute(&cs);

        spec.register_texture_raw(0, 10, -1, 42, true, TextureTarget::Texture2D, true);

        assert!(spec.texture_registered(0, 10, -1));
        assert!(!spec.texture_registered(0, 11, -1));

        let (fmt, srgb) = spec.get_format(0, 10, -1);
        assert_eq!(fmt, 42);
        assert!(srgb);
        assert_eq!(spec.get_texture_target(0, 10, -1), TextureTarget::Texture2D);
        assert!(spec.get_coord_normalized(0, 10, -1));
    }

    #[test]
    fn texture_array_from_buffer() {
        let cs = make_default_compute_state();
        let mut spec = ShaderSpecializationState::new_compute(&cs);

        spec.register_texture_array_length_from_buffer(0, 5, -1, 64);
        assert!(spec.texture_array_from_buffer_registered(0, 5, -1));
        assert!(!spec.texture_array_from_buffer_registered(0, 6, -1));
        assert_eq!(spec.get_texture_array_from_buffer_length(0, 5, -1), 64);
    }

    #[test]
    fn texture_array_from_pool() {
        let cs = make_default_compute_state();
        let mut spec = ShaderSpecializationState::new_compute(&cs);

        spec.register_texture_array_length_from_pool(false, 128);
        spec.register_texture_array_length_from_pool(true, 256);
        assert!(spec.texture_array_from_pool_registered(false));
        assert!(spec.texture_array_from_pool_registered(true));
        assert_eq!(spec.get_texture_array_from_pool_length(false), 128);
        assert_eq!(spec.get_texture_array_from_pool_length(true), 256);
    }

    #[test]
    fn record_texture_format_flags() {
        let cs = make_default_compute_state();
        let mut spec = ShaderSpecializationState::new_compute(&cs);

        spec.register_texture_raw(0, 1, -1, 10, false, TextureTarget::Texture2D, true);
        spec.record_texture_format(0, 1, -1);
        spec.record_texture_sampler_type(0, 1, -1);
        spec.record_texture_coord_normalized(0, 1, -1);

        let state = spec.get_texture_spec_state(0, 1, -1).unwrap();
        assert!(
            state
                .queried_flags
                .contains(QueriedTextureStateFlags::TEXTURE_FORMAT)
        );
        assert!(
            state
                .queried_flags
                .contains(QueriedTextureStateFlags::SAMPLER_TYPE)
        );
        assert!(
            state
                .queried_flags
                .contains(QueriedTextureStateFlags::COORD_NORMALIZED)
        );
    }

    #[test]
    fn matches_graphics_basic() {
        let gs = make_default_graphics_state();
        let spec = ShaderSpecializationState::new_graphics(&gs, None, None);

        let caps = Capabilities::default();
        let pool_state = GpuChannelPoolState::new(0, 0, 0);

        // Should match itself
        let result = spec.matches_graphics(
            &caps,
            &pool_state,
            &gs,
            false,
            false,
            false,
            false,
            &|_is_compute, _index| 0,
        );
        assert!(result);
    }

    #[test]
    fn matches_graphics_viewport_transform_mismatch() {
        let mut gs = make_default_graphics_state();
        gs.viewport_transform_disable = true;
        let spec = ShaderSpecializationState::new_graphics(&gs, None, None);

        let mut other_gs = make_default_graphics_state();
        other_gs.viewport_transform_disable = false;

        let caps = Capabilities::default();
        let pool_state = GpuChannelPoolState::new(0, 0, 0);

        let result = spec.matches_graphics(
            &caps,
            &pool_state,
            &other_gs,
            false,
            false,
            false,
            false,
            &|_, _| 0,
        );
        assert!(!result);
    }

    #[test]
    fn matches_graphics_alpha_test_mismatch() {
        let mut gs = make_default_graphics_state();
        gs.alpha_test_enable = true;
        gs.alpha_test_reference = 0.5;
        let spec = ShaderSpecializationState::new_graphics(&gs, None, None);

        let mut other_gs = make_default_graphics_state();
        other_gs.alpha_test_enable = true;
        other_gs.alpha_test_reference = 0.75;

        let caps = Capabilities::default();
        let pool_state = GpuChannelPoolState::new(0, 0, 0);

        let result = spec.matches_graphics(
            &caps,
            &pool_state,
            &other_gs,
            false,
            false,
            false,
            false,
            &|_, _| 0,
        );
        assert!(!result);
    }

    #[test]
    fn matches_compute_basic() {
        let cs = make_default_compute_state();
        let spec = ShaderSpecializationState::new_compute(&cs);
        let pool_state = GpuChannelPoolState::new(0, 0, 0);

        let result = spec.matches_compute(&pool_state, &cs, false, &|_, _| 0);
        assert!(result);
    }

    #[test]
    fn matches_compute_cb_use_mismatch() {
        let cs = make_default_compute_state();
        let mut spec = ShaderSpecializationState::new_compute(&cs);
        spec.record_constant_buffer_use(0, 0xFF);

        let pool_state = GpuChannelPoolState::new(0, 0, 0);

        // Provider returns different mask
        let result = spec.matches_compute(&pool_state, &cs, false, &|_, _| 0x0F);
        assert!(!result);

        // Provider returns matching mask
        let result = spec.matches_compute(&pool_state, &cs, false, &|_, _| 0xFF);
        assert!(result);
    }

    #[test]
    fn serialization_round_trip_compute() {
        let cs = GpuChannelComputeState::new(64, 1, 1, 0, 1024, false);
        let mut spec = ShaderSpecializationState::new_compute(&cs);
        spec.record_constant_buffer_use(0, 0xAB);
        spec.register_texture_raw(0, 5, -1, 99, true, TextureTarget::Texture3D, false);

        let mut buf = Vec::new();
        {
            let mut writer = BinarySerializer::new_writer(&mut buf);
            spec.write(&mut writer).unwrap();
        }

        let mut reader = BinarySerializer::new_reader(Cursor::new(&buf));
        let loaded = ShaderSpecializationState::read(&mut reader).unwrap();

        assert!(loaded.is_compute());
        assert_eq!(loaded.constant_buffer_use[0], 0xAB);
        assert!(loaded.texture_registered(0, 5, -1));
        let (fmt, srgb) = loaded.get_format(0, 5, -1);
        assert_eq!(fmt, 99);
        assert!(srgb);
    }

    #[test]
    fn serialization_round_trip_graphics() {
        let mut gs = make_default_graphics_state();
        gs.depth_mode = true;
        gs.alpha_test_enable = true;

        let tfd = vec![TransformFeedbackDescriptor::new(0, 32, 4, [1; 32])];
        let mut spec = ShaderSpecializationState::new_graphics(&gs, None, Some(tfd));
        spec.record_constant_buffer_use(1, 0xCC);
        spec.register_texture_array_length_from_buffer(0, 3, 2, 16);
        spec.register_texture_array_length_from_pool(false, 64);

        let mut buf = Vec::new();
        {
            let mut writer = BinarySerializer::new_writer(&mut buf);
            spec.write(&mut writer).unwrap();
        }

        let mut reader = BinarySerializer::new_reader(Cursor::new(&buf));
        let loaded = ShaderSpecializationState::read(&mut reader).unwrap();

        assert!(!loaded.is_compute());
        assert_eq!(loaded.constant_buffer_use[1], 0xCC);
        assert!(loaded.transform_feedback_descriptors.is_some());
        let tfd = loaded.transform_feedback_descriptors.as_ref().unwrap();
        assert_eq!(tfd.len(), 1);
        assert_eq!(tfd[0].stride, 32);
        assert!(loaded.texture_array_from_buffer_registered(0, 3, 2));
        assert_eq!(loaded.get_texture_array_from_buffer_length(0, 3, 2), 16);
        assert!(loaded.texture_array_from_pool_registered(false));
        assert_eq!(loaded.get_texture_array_from_pool_length(false), 64);
    }

    #[test]
    fn filter_attribute_type_basic() {
        let caps = Capabilities::default();
        // Packed flags should be stripped
        let result = filter_attribute_type(&caps, AttributeType::FLOAT | AttributeType::PACKED);
        assert_eq!(result, AttributeType::FLOAT);
    }

    #[test]
    fn filter_attribute_type_scaled_conversion() {
        let mut caps = Capabilities::default();
        caps.supports_scaled_vertex_formats = true;

        assert_eq!(
            filter_attribute_type(&caps, AttributeType::SSCALED),
            AttributeType::FLOAT
        );
        assert_eq!(
            filter_attribute_type(&caps, AttributeType::USCALED),
            AttributeType::FLOAT
        );
    }

    #[derive(Clone, Copy)]
    struct MockTextureDescriptor {
        format: u32,
        srgb: bool,
        target: TextureTarget,
        coord_normalized: bool,
    }

    impl ITextureDescriptor for MockTextureDescriptor {
        fn unpack_format(&self) -> u32 {
            self.format
        }
        fn unpack_srgb(&self) -> bool {
            self.srgb
        }
        fn unpack_texture_target(&self) -> TextureTarget {
            self.target
        }
        fn unpack_texture_coord_normalized(&self) -> bool {
            self.coord_normalized
        }
    }

    #[test]
    fn matches_texture_state_checks_format_sampler_type_and_coords() {
        let base = MockTextureDescriptor {
            format: 0x0002_4908,
            srgb: false,
            target: TextureTarget::Texture2D,
            coord_normalized: true,
        };
        let mut state = TextureSpecializationState {
            queried_flags: QueriedTextureStateFlags::empty(),
            format: base.format,
            format_srgb: base.srgb,
            texture_target: base.target,
            coord_normalized: base.coord_normalized,
        };

        // Unqueried flags never fail matching even when all fields differ.
        let different = MockTextureDescriptor {
            format: 0x0007_ff83,
            srgb: true,
            target: TextureTarget::Texture3D,
            coord_normalized: false,
        };
        assert!(ShaderSpecializationState::matches_texture_state(
            &state, &different
        ));

        // TEXTURE_FORMAT: checks both raw format and sRGB flag.
        state.queried_flags = QueriedTextureStateFlags::TEXTURE_FORMAT;
        assert!(ShaderSpecializationState::matches_texture_state(
            &state, &base
        ));
        assert!(!ShaderSpecializationState::matches_texture_state(
            &state,
            &MockTextureDescriptor {
                format: 0x0007_ff83,
                ..base
            }
        ));
        assert!(!ShaderSpecializationState::matches_texture_state(
            &state,
            &MockTextureDescriptor { srgb: true, ..base }
        ));
        // Target and coord normalization still ignored when only TEXTURE_FORMAT was queried.
        assert!(ShaderSpecializationState::matches_texture_state(
            &state,
            &MockTextureDescriptor {
                target: TextureTarget::Texture3D,
                coord_normalized: false,
                ..base
            }
        ));

        // SAMPLER_TYPE: checks texture target.
        state.queried_flags = QueriedTextureStateFlags::SAMPLER_TYPE;
        assert!(ShaderSpecializationState::matches_texture_state(
            &state, &base
        ));
        assert!(!ShaderSpecializationState::matches_texture_state(
            &state,
            &MockTextureDescriptor {
                target: TextureTarget::Texture2DArray,
                ..base
            }
        ));

        // COORD_NORMALIZED: checks normalized flag.
        state.queried_flags = QueriedTextureStateFlags::COORD_NORMALIZED;
        assert!(ShaderSpecializationState::matches_texture_state(
            &state, &base
        ));
        assert!(!ShaderSpecializationState::matches_texture_state(
            &state,
            &MockTextureDescriptor {
                coord_normalized: false,
                ..base
            }
        ));

        // All flags together must all match.
        state.queried_flags = QueriedTextureStateFlags::TEXTURE_FORMAT
            | QueriedTextureStateFlags::SAMPLER_TYPE
            | QueriedTextureStateFlags::COORD_NORMALIZED;
        assert!(ShaderSpecializationState::matches_texture_state(
            &state, &base
        ));
        assert!(!ShaderSpecializationState::matches_texture_state(
            &state, &different
        ));
    }

    #[test]
    fn matches_graphics_checks_tess_mode_and_patch_control_points_when_recorded() {
        use crate::shader::TessMode;

        let mut gs = make_default_graphics_state();
        gs.tessellation_mode = TessMode { packed: 0x01 };
        gs.patch_control_points = 3;

        let mut spec = ShaderSpecializationState::new_graphics(&gs, None, None);
        let caps = Capabilities::default();
        let pool_state = GpuChannelPoolState::new(0, 0, 0);

        // Before recording flags, tess mode and patch count differences are ignored.
        let mut other = gs;
        other.tessellation_mode = TessMode { packed: 0x12 };
        other.patch_control_points = 4;
        assert!(spec.matches_graphics(
            &caps,
            &pool_state,
            &other,
            false,
            false,
            false,
            false,
            &|_, _| 0,
        ));

        // Recording tessellation mode rejects mismatched tessellation_mode.
        spec.record_tessellation_mode();
        assert!(!spec.matches_graphics(
            &caps,
            &pool_state,
            &other,
            false,
            false,
            false,
            false,
            &|_, _| 0,
        ));

        // Matching tessellation_mode passes until patch_control_points is recorded.
        let mut only_patch_diff = gs;
        only_patch_diff.patch_control_points = 4;
        assert!(spec.matches_graphics(
            &caps,
            &pool_state,
            &only_patch_diff,
            false,
            false,
            false,
            false,
            &|_, _| 0,
        ));

        spec.record_patch_control_points();
        assert!(!spec.matches_graphics(
            &caps,
            &pool_state,
            &only_patch_diff,
            false,
            false,
            false,
            false,
            &|_, _| 0,
        ));
        assert!(spec.matches_graphics(
            &caps,
            &pool_state,
            &gs,
            false,
            false,
            false,
            false,
            &|_, _| 0,
        ));
    }

    #[test]
    fn matches_graphics_vertex_as_compute_ignores_unused_attribute_slots() {
        let mut gs = make_default_graphics_state();
        gs.attribute_types[0] = AttributeType::FLOAT;
        gs.attribute_types[5] = AttributeType::FLOAT;

        let mut spec = ShaderSpecializationState::new_graphics(&gs, None, None);
        spec.record_used_vertex_attributes(1u32 << 0);

        let caps = Capabilities::default();
        let pool_state = GpuChannelPoolState::new(0, 0, 0);

        // Changing unused attribute slot 5 must still match when vertex_as_compute is true.
        let mut unused_changed = gs;
        unused_changed.attribute_types[5] = AttributeType::UINT;
        assert!(spec.matches_graphics(
            &caps,
            &pool_state,
            &unused_changed,
            true,
            false,
            false,
            true,
            &|_, _| 0,
        ));

        // Changing used attribute slot 0 must reject.
        let mut used_changed = gs;
        used_changed.attribute_types[0] = AttributeType::SINT;
        assert!(!spec.matches_graphics(
            &caps,
            &pool_state,
            &used_changed,
            true,
            false,
            false,
            true,
            &|_, _| 0,
        ));
    }
}
