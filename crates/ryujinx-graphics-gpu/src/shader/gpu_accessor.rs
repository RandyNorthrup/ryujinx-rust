// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU state and memory accessor for shader translation.
//!
//! Implements the shader crate's [`GpuAccessor`](ryujinx_graphics_shader::gpu_accessor::GpuAccessor)
//! trait, providing live GPU state to the shader compiler during translation.

use std::cell::RefCell;
use std::sync::Arc;

use parking_lot::Mutex;
use ryujinx_graphics_gal::types::{Capabilities, TargetApi};
use ryujinx_graphics_shader::descriptors::SetBindingPair;
use ryujinx_graphics_shader::enums::{SamplerType, ShaderStage, TextureFormat, TextureHandleType};
use ryujinx_graphics_shader::gpu_accessor::GpuAccessor as GpuAccessorTrait;
use ryujinx_graphics_shader::program::GpuGraphicsState;
use ryujinx_graphics_shader::texture_handle;
use ryujinx_memory::range::AddressRange;

use crate::constants;
use crate::image::{ITextureDescriptor, TextureDescriptor, TextureTarget, TextureTargetConverter};
use crate::memory::memory_manager::PTE_UNMAPPED;
use crate::memory::{BufferManager, MemoryManager};
use crate::shader::{GpuAccessorBase, GpuAccessorState, ShaderSpecializationState};

/// GPU state and memory accessor for shader translation.
///
/// Provides live GPU state (including constant buffer 1 reads and texture
/// descriptor queries from the guest texture pool) to the shader compiler.
/// Contains a [`GpuAccessorBase`] for binding allocation and host capability
/// queries.
pub struct GpuAccessor {
    base: GpuAccessorBase,
    state: GpuAccessorState,
    specialization_state: Option<Arc<Mutex<ShaderSpecializationState>>>,
    buffer_manager: Arc<BufferManager>,
    memory_manager: Arc<MemoryManager>,
    stage_index: i32,
    compute: bool,
    is_vulkan: bool,
    has_geometry_shader: bool,
    supports_quads: bool,
    supports_subgroup_arithmetic: bool,
    /// Cached `(base_va, words)` for `get_code` so per-instruction fetches
    /// within the same 4 KiB page reuse the decoded slice without re-reading
    /// guest memory. Interior-mutable because the trait method takes `&self`.
    code_cache: RefCell<(u64, Vec<u64>)>,
    /// Optional Ampere Task/Mesh ISBE stage-memory byte offsets `[s0, s1, s2, s3]`.
    ampere_stage_memory: Option<[i32; 4]>,
}

impl GpuAccessor {
    /// Creates a new GPU accessor for graphics shader translation.
    #[must_use]
    pub fn new_graphics(
        capabilities: Capabilities,
        buffer_manager: Arc<BufferManager>,
        memory_manager: Arc<MemoryManager>,
        state: GpuAccessorState,
        stage_index: i32,
        has_geometry_shader: bool,
    ) -> Self {
        let is_vulkan = capabilities.api == TargetApi::Vulkan;
        let supports_quads = capabilities.supports_quads;
        let supports_subgroup_arithmetic = capabilities.supports_subgroup_arithmetic;
        let specialization_state = state.specialization_state.clone();
        let resource_counts = state.resource_counts.clone();
        let base = GpuAccessorBase::new(capabilities, resource_counts, stage_index);

        if stage_index == (ShaderStage::Geometry as i32) - 1 {
            if let Some(ref spec) = specialization_state {
                spec.lock().record_primitive_topology();
            }
        } else if stage_index == (ShaderStage::TessellationEvaluation as i32) - 1 {
            if let Some(ref spec) = specialization_state {
                spec.lock().record_tessellation_mode();
            }
        }

        Self {
            base,
            state,
            specialization_state,
            buffer_manager,
            memory_manager,
            stage_index,
            compute: false,
            is_vulkan,
            has_geometry_shader,
            supports_quads,
            supports_subgroup_arithmetic,
            code_cache: RefCell::new((0, Vec::new())),
            ampere_stage_memory: None,
        }
    }

    /// Configures Ampere Task/Mesh stage-memory byte offsets for `ISBERD`/`ISBEWR`.
    #[must_use]
    pub const fn with_ampere_stage_memory(mut self, offsets: [i32; 4]) -> Self {
        self.ampere_stage_memory = Some(offsets);
        self
    }

    /// Creates a new GPU accessor for compute shader translation.
    #[must_use]
    pub fn new_compute(
        capabilities: Capabilities,
        buffer_manager: Arc<BufferManager>,
        memory_manager: Arc<MemoryManager>,
        state: GpuAccessorState,
    ) -> Self {
        let supports_subgroup_arithmetic = capabilities.supports_subgroup_arithmetic;
        let specialization_state = state.specialization_state.clone();
        let resource_counts = state.resource_counts.clone();
        let base = GpuAccessorBase::new(capabilities, resource_counts, 0);

        Self {
            base,
            state,
            specialization_state,
            buffer_manager,
            memory_manager,
            stage_index: 0,
            compute: true,
            is_vulkan: false,
            has_geometry_shader: false,
            supports_quads: false,
            supports_subgroup_arithmetic,
            code_cache: RefCell::new((0, Vec::new())),
            ampere_stage_memory: None,
        }
    }
    /// Reads a 32-bit word from a uniform buffer at physical address `base + word_offset * 4`.
    fn read_ubuf_word(&self, cbuf_slot: i32, word_offset: i32) -> i32 {
        if !self.compute && cbuf_slot == constants::AMPERE_ROOT_TABLE_SLOT {
            let Some(ref rt) = self.state.ampere_root_table else {
                return 0;
            };
            let Ok(word_idx) = usize::try_from(word_offset) else {
                return 0;
            };
            let byte_off = word_idx.saturating_mul(4);
            if byte_off + 4 > rt.len() {
                return 0;
            }
            return i32::from_le_bytes([
                rt[byte_off],
                rt[byte_off + 1],
                rt[byte_off + 2],
                rt[byte_off + 3],
            ]);
        }
        let max_slots = if self.compute {
            constants::TOTAL_CP_UNIFORM_BUFFERS
        } else {
            constants::TOTAL_GP_UNIFORM_BUFFERS
        };
        if cbuf_slot < 0 || (cbuf_slot as usize) >= max_slots {
            return 0;
        }
        let slot = cbuf_slot as usize;
        let bounds = self.buffer_manager.get_uniform_buffer_bounds(
            self.compute,
            self.stage_index as usize,
            slot,
        );
        let mut rem = u64::from(word_offset as u32) * 4;
        let mut bytes = [0u8; 4];
        let mut written = 0usize;
        for i in 0..bounds.range.count() {
            let sub = bounds.range.get_sub_range(i);
            if rem >= sub.size() {
                rem -= sub.size();
                continue;
            }
            if sub.address() == PTE_UNMAPPED {
                return 0;
            }
            let avail = (sub.size() - rem) as usize;
            let take = avail.min(4 - written);
            self.memory_manager.physical().read(
                sub.address().wrapping_add(rem),
                &mut bytes[written..written + take],
            );
            written += take;
            rem = 0;
            if written == 4 {
                return i32::from_le_bytes(bytes);
            }
        }
        0
    }

    /// Reads a packed Maxwell texture/sampler handle from the bound constant
    /// buffer(s), matching C# `TextureBindingsManager.ReadPackedId`.
    fn read_packed_id(&self, word_offset: i32, cbuf_slot: i32) -> i32 {
        let (tex_slot, samp_slot) =
            texture_handle::unpack_slots(cbuf_slot, self.state.pool_state.texture_buffer_index);
        let (tex_word_offset, samp_word_offset, handle_type) =
            texture_handle::unpack_offsets(word_offset);

        let mut handle = self.read_ubuf_word(tex_slot, tex_word_offset);
        if handle_type != TextureHandleType::CombinedSampler {
            let mut sampler_handle =
                if handle_type == TextureHandleType::SeparateConstantSamplerHandle {
                    samp_word_offset
                } else {
                    self.read_ubuf_word(samp_slot, samp_word_offset)
                };
            if matches!(
                handle_type,
                TextureHandleType::SeparateSamplerId
                    | TextureHandleType::SeparateConstantSamplerHandle
            ) {
                sampler_handle <<= 20;
            }
            handle |= sampler_handle;
        }
        handle
    }

    /// Reads the [`TextureDescriptor`] from the guest texture pool for a
    /// shader texture `(handle, cbuf_slot)`, mirroring C#
    /// `TextureBindingsManager.GetTextureDescriptor`.
    fn get_texture_descriptor(&self, handle: i32, cbuf_slot: i32) -> TextureDescriptor {
        let packed_id = self.read_packed_id(handle, cbuf_slot);
        let texture_id = texture_handle::unpack_texture_id(packed_id);
        let pool_va = self.state.pool_state.texture_pool_gpu_va;
        let max_id = self.state.pool_state.texture_pool_maximum_id;

        if pool_va != 0 && texture_id >= 0 && texture_id <= max_id {
            let desc_va = pool_va.wrapping_add(u64::from(texture_id as u32) * 32);
            if self.memory_manager.is_mapped(desc_va) {
                let bytes = self.memory_manager.get_span(desc_va, 32, false);
                if bytes.len() >= 32 {
                    let w = |i: usize| {
                        u32::from_le_bytes([
                            bytes[i * 4],
                            bytes[i * 4 + 1],
                            bytes[i * 4 + 2],
                            bytes[i * 4 + 3],
                        ])
                    };
                    return TextureDescriptor {
                        word0: w(0),
                        word1: w(1),
                        word2: w(2),
                        word3: w(3),
                        word4: w(4),
                        word5: w(5),
                        word6: w(6),
                        word7: w(7),
                    };
                }
            }
        }

        // Default descriptor matching C# `TextureBindingsManager.GetTextureDescriptor`:
        // Texture2D with normalized coordinates avoids spurious shader recompiles.
        TextureDescriptor {
            word4: (TextureTarget::Texture2D as u32) << 23,
            word5: 1u32 << 31,
            ..TextureDescriptor::default()
        }
    }
}

impl GpuAccessorTrait for GpuAccessor {
    fn constant_buffer_1_read(&self, offset: i32) -> u32 {
        let bounds = self.buffer_manager.get_uniform_buffer_bounds(
            self.compute,
            self.stage_index as usize,
            1,
        );
        let mut rem = u64::from(offset as u32);
        let mut bytes = [0u8; 4];
        let mut written = 0usize;
        for i in 0..bounds.range.count() {
            let sub = bounds.range.get_sub_range(i);
            if rem >= sub.size() {
                rem -= sub.size();
                continue;
            }
            if sub.address() == PTE_UNMAPPED {
                return 0;
            }
            let avail = (sub.size() - rem) as usize;
            let take = avail.min(4 - written);
            self.memory_manager.physical().read(
                sub.address().wrapping_add(rem),
                &mut bytes[written..written + take],
            );
            written += take;
            rem = 0;
            if written == 4 {
                return u32::from_le_bytes(bytes);
            }
        }
        0
    }

    fn query_constant_buffer_1_size(&self) -> i32 {
        let bounds = self.buffer_manager.get_uniform_buffer_bounds(
            self.compute,
            self.stage_index as usize,
            1,
        );
        let mut total = 0u64;
        for i in 0..bounds.range.count() {
            let sub = bounds.range.get_sub_range(i);
            if sub.address() == PTE_UNMAPPED {
                break;
            }
            total = total.saturating_add(sub.size());
        }
        i32::try_from(total).unwrap_or(i32::MAX)
    }

    fn query_ampere_stage_memory(&self) -> Option<&[i32]> {
        self.ampere_stage_memory.as_ref().map(<[i32; 4]>::as_slice)
    }

    fn log(&self, message: &str) {
        tracing::warn!(target: "gpu", "Shader translator: {}", message);
    }

    fn get_code(&self, address: u64, minimum_size: i32) -> &[u64] {
        let min_bytes = usize::try_from(minimum_size.max(0)).unwrap_or(0);
        let mut cache = self.code_cache.borrow_mut();
        let (cached_base, ref mut cached_words) = *cache;
        let cached_end = cached_base.saturating_add((cached_words.len() * 8) as u64);
        if !cached_words.is_empty()
            && address >= cached_base
            && (address - cached_base).trailing_zeros() >= 3
            && address.saturating_add(min_bytes as u64) <= cached_end
        {
            let word_off = ((address - cached_base) / 8) as usize;
            // SAFETY: Returned slice borrows from `self.code_cache` until the
            // next `get_code` call (unchanged lifetime contract).
            return unsafe { &*std::ptr::from_ref::<[u64]>(&cached_words[word_off..]) };
        }

        // Fetch at least the remainder of the current 4 KiB page (page-aligned
        // when `address` is 8-byte aligned so backward/forward instruction
        // accesses within the page hit the cache).
        let fetch_base = if address.trailing_zeros() >= 3 {
            address & !0xfff
        } else {
            address
        };
        let end_needed = address.saturating_add(min_bytes as u64);
        let page_end = (fetch_base & !0xfff).saturating_add(0x1000);
        let fetch_end = end_needed.max(page_end);
        let size = (fetch_end - fetch_base) as usize;
        let bytes = self.memory_manager.get_span(fetch_base, size, true);
        let words: Vec<u64> = bytes
            .chunks(8)
            .map(|chunk| {
                let mut buf = [0u8; 8];
                let len = chunk.len().min(8);
                buf[..len].copy_from_slice(&chunk[..len]);
                u64::from_le_bytes(buf)
            })
            .collect();

        cache.0 = fetch_base;
        cache.1 = words;
        let word_off = ((address - fetch_base) / 8) as usize;
        let slice = cache.1.get(word_off..).unwrap_or(&[]);

        // SAFETY: The returned reference borrows from self.code_cache which
        // lives as long as self. The RefCell will not be borrowed mutably again
        // until this reference is no longer in use (the shader translator
        // processes each code chunk before requesting the next).
        unsafe { &*std::ptr::from_ref::<[u64]>(slice) }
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
        self.state.compute_state.local_size_x
    }

    fn query_compute_local_size_y(&self) -> i32 {
        self.state.compute_state.local_size_y
    }

    fn query_compute_local_size_z(&self) -> i32 {
        self.state.compute_state.local_size_z
    }

    fn query_compute_local_memory_size(&self) -> i32 {
        self.state.compute_state.local_memory_size
    }

    fn query_compute_shared_memory_size(&self) -> i32 {
        self.state.compute_state.shared_memory_size
    }

    fn query_constant_buffer_use(&self) -> u32 {
        let use_mask = if self.compute {
            self.buffer_manager.get_compute_uniform_buffer_use_mask()
        } else {
            self.buffer_manager
                .get_graphics_uniform_buffer_use_mask(self.stage_index as usize)
        };

        if let Some(ref spec) = self.specialization_state {
            spec.lock()
                .record_constant_buffer_use(self.stage_index as usize, use_mask);
        }

        use_mask
    }

    fn query_graphics_state(&self) -> GpuGraphicsState {
        self.state.graphics_state.create_shader_graphics_state(
            !self.is_vulkan,
            self.supports_quads,
            self.has_geometry_shader,
            self.is_vulkan || self.state.graphics_state.y_negate_enabled,
        )
    }

    fn query_has_constant_buffer_draw_parameters(&self) -> bool {
        self.state
            .graphics_state
            .has_constant_buffer_draw_parameters
    }

    fn query_has_unaligned_storage_buffer(&self) -> bool {
        self.state.graphics_state.has_unaligned_storage_buffer
            || self.state.compute_state.has_unaligned_storage_buffer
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
        self.supports_subgroup_arithmetic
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
        let length = self.state.sampler_pool_maximum_id + 1;
        if let Some(ref spec) = self.specialization_state {
            spec.lock()
                .register_texture_array_length_from_pool(true, length);
        }
        length
    }

    fn query_texture_array_length_from_buffer(&self, slot: i32) -> i32 {
        let size = if !self.compute && slot == constants::AMPERE_ROOT_TABLE_SLOT {
            constants::AMPERE_ROOT_TABLE_BYTES as i32
        } else if self.compute {
            self.buffer_manager
                .get_compute_uniform_buffer_size(slot as usize)
        } else {
            self.buffer_manager
                .get_graphics_uniform_buffer_size(self.stage_index as usize, slot as usize)
        };

        let array_length = size / constants::TEXTURE_HANDLE_SIZE_IN_BYTES as i32;

        if let Some(ref spec) = self.specialization_state {
            spec.lock().register_texture_array_length_from_buffer(
                self.stage_index,
                0,
                slot,
                array_length,
            );
        }

        array_length
    }

    fn query_texture_array_length_from_pool(&self) -> i32 {
        let length = self.state.pool_state.texture_pool_maximum_id + 1;
        if let Some(ref spec) = self.specialization_state {
            spec.lock()
                .register_texture_array_length_from_pool(false, length);
        }
        length
    }

    fn query_sampler_type(&self, handle: i32, cbuf_slot: i32) -> SamplerType {
        if let Some(ref spec) = self.specialization_state {
            spec.lock()
                .record_texture_sampler_type(self.stage_index, handle, cbuf_slot);
        }
        let descriptor = self.get_texture_descriptor(handle, cbuf_slot);
        TextureTargetConverter::convert_sampler_type(descriptor.unpack_texture_target())
    }

    fn query_texture_format(&self, handle: i32, cbuf_slot: i32) -> TextureFormat {
        if let Some(ref spec) = self.specialization_state {
            spec.lock()
                .record_texture_format(self.stage_index, handle, cbuf_slot);
        }
        let descriptor = self.get_texture_descriptor(handle, cbuf_slot);
        let fmt = GpuAccessorBase::convert_to_texture_format(
            descriptor.unpack_format(),
            descriptor.unpack_srgb(),
        );
        if fmt == TextureFormat::Unknown && std::env::var_os("RYUJINX_TEX_FMT_TRACE").is_some() {
            let packed = self.read_packed_id(handle, cbuf_slot);
            let tid = texture_handle::unpack_texture_id(packed);
            eprintln!(
                "[tex-fmt-unk] compute={} stage={} handle={} cbuf_slot={} tbi={} packed={:#x} tid={} pool_va={:#x} max_id={} w0={:#x} fmt={:#x} srgb={} target={:?}",
                self.compute,
                self.stage_index,
                handle,
                cbuf_slot,
                self.state.pool_state.texture_buffer_index,
                packed,
                tid,
                self.state.pool_state.texture_pool_gpu_va,
                self.state.pool_state.texture_pool_maximum_id,
                descriptor.word0,
                descriptor.unpack_format(),
                descriptor.unpack_srgb(),
                descriptor.unpack_texture_target(),
            );
        }
        fmt
    }

    fn query_texture_coord_normalized(&self, handle: i32, cbuf_slot: i32) -> bool {
        if let Some(ref spec) = self.specialization_state {
            spec.lock()
                .record_texture_coord_normalized(self.stage_index, handle, cbuf_slot);
        }
        let descriptor = self.get_texture_descriptor(handle, cbuf_slot);
        let norm = descriptor.unpack_texture_coord_normalized();
        if !norm && std::env::var_os("RYUJINX_TEX_FMT_TRACE").is_some() {
            let packed = self.read_packed_id(handle, cbuf_slot);
            let tid = texture_handle::unpack_texture_id(packed);
            eprintln!(
                "[tex-unnorm] compute={} stage={} handle={:#x} cbuf_slot={} packed={:#x} tid={} w0={:#x} w4={:#x} w5={:#x} {}x{} target={:?}",
                self.compute,
                self.stage_index,
                handle,
                cbuf_slot,
                packed,
                tid,
                descriptor.word0,
                descriptor.word4,
                descriptor.word5,
                descriptor.unpack_width(),
                descriptor.unpack_height(),
                descriptor.unpack_texture_target(),
            );
        }
        norm
    }

    fn register_texture(&self, handle: i32, cbuf_slot: i32) {
        if let Some(ref spec) = self.specialization_state {
            let descriptor = self.get_texture_descriptor(handle, cbuf_slot);
            spec.lock()
                .register_texture(self.stage_index, handle, cbuf_slot, &descriptor);
        }
    }

    fn query_transform_feedback_enabled(&self) -> bool {
        self.state.transform_feedback_descriptors.is_some()
    }

    fn query_transform_feedback_varying_locations(&self, buffer_index: i32) -> &[u8] {
        match &self.state.transform_feedback_descriptors {
            Some(descs) => descs[buffer_index as usize].as_bytes(),
            None => &[],
        }
    }

    fn query_transform_feedback_stride(&self, buffer_index: i32) -> i32 {
        match &self.state.transform_feedback_descriptors {
            Some(descs) => descs[buffer_index as usize].stride,
            None => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::{
        GpuChannelComputeState, GpuChannelGraphicsState, GpuChannelPoolState,
        TransformFeedbackDescriptor,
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

    fn test_state() -> GpuAccessorState {
        GpuAccessorState::new(
            255,
            GpuChannelPoolState {
                texture_pool_gpu_va: 0x1000,
                texture_pool_maximum_id: 511,
                texture_buffer_index: 0,
            },
            GpuChannelComputeState {
                local_size_x: 64,
                local_size_y: 1,
                local_size_z: 1,
                local_memory_size: 0x400,
                shared_memory_size: 0x2000,
                has_unaligned_storage_buffer: false,
            },
            GpuChannelGraphicsState::default(),
            None,
            None,
        )
    }

    fn test_memory_manager() -> Arc<MemoryManager> {
        use crate::memory::PhysicalMemoryOps;

        struct DummyPhys;
        impl PhysicalMemoryOps for DummyPhys {
            fn read(&self, _pa: u64, _data: &mut [u8]) {}
            fn read_tracked(&self, _pa: u64, _data: &mut [u8]) {}
            fn get_span(&self, _pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
                vec![0u8; size]
            }
            fn write(&self, _pa: u64, _data: &[u8]) {}
            fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
            fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
            fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
                false
            }
            fn is_mapped(&self, _pa: u64) -> bool {
                false
            }
        }

        Arc::new(MemoryManager::new(Box::new(DummyPhys)))
    }

    fn test_buffer_manager() -> Arc<BufferManager> {
        Arc::new(BufferManager::new())
    }

    #[test]
    fn compute_state_queries() {
        let accessor = GpuAccessor::new_compute(
            test_caps(),
            test_buffer_manager(),
            test_memory_manager(),
            test_state(),
        );

        assert_eq!(accessor.query_compute_local_size_x(), 64);
        assert_eq!(accessor.query_compute_local_size_y(), 1);
        assert_eq!(accessor.query_compute_local_size_z(), 1);
        assert_eq!(accessor.query_compute_local_memory_size(), 0x400);
        assert_eq!(accessor.query_compute_shared_memory_size(), 0x2000);
    }

    #[test]
    fn subgroup_arithmetic_is_forwarded_for_all_stages() {
        assert!(!Capabilities::default().supports_subgroup_arithmetic);
        for supports_subgroup_arithmetic in [false, true] {
            let caps = Capabilities {
                supports_subgroup_arithmetic,
                ..test_caps()
            };
            let compute = GpuAccessor::new_compute(
                caps.clone(),
                test_buffer_manager(),
                test_memory_manager(),
                test_state(),
            );
            let fragment = GpuAccessor::new_graphics(
                caps,
                test_buffer_manager(),
                test_memory_manager(),
                test_state(),
                ShaderStage::Fragment as i32 - 1,
                false,
            );
            for accessor in [compute, fragment] {
                assert_eq!(
                    accessor.query_host_supports_subgroup_arithmetic(),
                    supports_subgroup_arithmetic
                );
            }
        }
    }

    #[test]
    fn sampler_pool_length() {
        let accessor = GpuAccessor::new_compute(
            test_caps(),
            test_buffer_manager(),
            test_memory_manager(),
            test_state(),
        );

        // sampler_pool_maximum_id = 255 => length = 256
        assert_eq!(accessor.query_sampler_array_length_from_pool(), 256);
    }

    #[test]
    fn texture_pool_length() {
        let accessor = GpuAccessor::new_compute(
            test_caps(),
            test_buffer_manager(),
            test_memory_manager(),
            test_state(),
        );

        // texture_pool_maximum_id = 511 => length = 512
        assert_eq!(accessor.query_texture_array_length_from_pool(), 512);
    }

    #[test]
    fn transform_feedback_disabled() {
        let accessor = GpuAccessor::new_compute(
            test_caps(),
            test_buffer_manager(),
            test_memory_manager(),
            test_state(),
        );

        assert!(!accessor.query_transform_feedback_enabled());
        assert_eq!(accessor.query_transform_feedback_varying_locations(0), &[]);
        assert_eq!(accessor.query_transform_feedback_stride(0), 0);
    }

    #[test]
    fn transform_feedback_enabled() {
        let mut state = test_state();
        let mut desc = TransformFeedbackDescriptor::new(0, 64, 0, [0u32; 32]);
        desc.buffer_index = 0;
        state.transform_feedback_descriptors = Some(vec![desc]);

        let accessor = GpuAccessor::new_graphics(
            test_caps(),
            test_buffer_manager(),
            test_memory_manager(),
            state,
            0,
            false,
        );

        assert!(accessor.query_transform_feedback_enabled());
        assert_eq!(accessor.query_transform_feedback_stride(0), 64);
    }

    #[test]
    fn binding_allocation_via_base() {
        let accessor = GpuAccessor::new_compute(
            test_caps(),
            test_buffer_manager(),
            test_memory_manager(),
            test_state(),
        );

        let pair = accessor.create_constant_buffer_binding(0);
        assert_eq!(pair.set_index, 0);
    }

    #[test]
    fn host_capability_forwarding() {
        let accessor = GpuAccessor::new_compute(
            test_caps(),
            test_buffer_manager(),
            test_memory_manager(),
            test_state(),
        );

        assert!(accessor.query_host_supports_transform_feedback());
    }

    #[test]
    fn specialization_records_pool_length() {
        let spec = Arc::new(Mutex::new(ShaderSpecializationState::new_compute(
            &GpuChannelComputeState::default(),
        )));
        let mut state = test_state();
        state.specialization_state = Some(spec.clone());

        let accessor = GpuAccessor::new_compute(
            test_caps(),
            test_buffer_manager(),
            test_memory_manager(),
            state,
        );

        accessor.query_sampler_array_length_from_pool();
        // Verify spec state recorded the pool length.
        assert!(spec.lock().texture_array_from_pool_registered(true));
    }

    #[test]
    fn get_code_returns_empty_for_unmapped() {
        let accessor = GpuAccessor::new_compute(
            test_caps(),
            test_buffer_manager(),
            test_memory_manager(),
            test_state(),
        );

        // Unmapped address returns zeros (DummyPhys fills zeros).
        let code = accessor.get_code(0x0, 8);
        assert_ne!(code, []);
        assert_eq!(code[0], 0);
    }

    #[test]
    fn constant_buffer_use_mask_compute() {
        let accessor = GpuAccessor::new_compute(
            test_caps(),
            test_buffer_manager(),
            test_memory_manager(),
            test_state(),
        );

        // No buffers bound => use mask is 0.
        assert_eq!(accessor.query_constant_buffer_use(), 0);
    }

    #[test]
    fn has_unaligned_storage_buffer() {
        let mut state = test_state();
        state.compute_state.has_unaligned_storage_buffer = true;

        let accessor = GpuAccessor::new_compute(
            test_caps(),
            test_buffer_manager(),
            test_memory_manager(),
            state,
        );

        assert!(accessor.query_has_unaligned_storage_buffer());
    }
}
