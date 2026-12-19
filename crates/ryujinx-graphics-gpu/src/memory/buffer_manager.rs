// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Buffer manager -- orchestrates buffer binding for compute and graphics.
//!
//! Tracks index, vertex, transform feedback, uniform, and storage buffer
//! bindings. Commits them to the host pipeline on demand.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.BufferManager`.

use std::sync::Arc;

use ryujinx_graphics_gal::enums::IndexType;
use ryujinx_graphics_gal::types::{
    BufferAssignment, BufferRange, Capabilities, VertexBufferDescriptor,
};
use ryujinx_graphics_gal::{Pipeline, Renderer, ShaderStage};
use ryujinx_graphics_shader::descriptors::BufferDescriptor;
use ryujinx_graphics_shader::enums::{BufferUsageFlags, TextureUsageFlags};
use ryujinx_memory::range::{AddressRange, MemoryRange, MultiRange};

use crate::constants;
use crate::image::TextureBindingInfo;
use crate::memory::buffer::Buffer;
use crate::memory::buffer_cache::BufferCache;
use crate::memory::{
    BufferBounds, BufferStage, BufferTextureArrayBinding, BufferTextureBinding, IndexBuffer,
    MemoryManager, PTE_UNMAPPED, VertexBuffer,
};
use crate::shader::CachedShaderBindings;

use ryujinx_common::utilities::bit_utils;

// ---------------------------------------------------------------------------
// Per-slot resolved buffer cache
// ---------------------------------------------------------------------------

/// Cached host [`BufferRange`] + owning [`Buffer`] for one single-subrange
/// read-only binding slot (UBO, read-only SSBO, VB, or IB), avoiding repeated
/// `RangeList` binary searches and `MultiRegionHandle` lock traffic across draws
/// within the same sequence number when `Buffer::force_dirty_gen` is unchanged.
#[derive(Default, Clone)]
struct CachedSlot {
    buf: Option<Arc<Buffer>>,
    range: BufferRange,
    last_addr: u64,
    last_size: u64,
    cache_gen: Option<u64>,
    sync_seq: i32,
    force_dirty_gen: u64,
}

impl CachedSlot {
    #[inline]
    fn invalidate(&mut self) {
        self.cache_gen = None;
        self.buf = None;
        self.last_addr = u64::MAX;
        self.last_size = 0;
    }

    /// Clear cached sub-range while keeping the underlying [`Arc<Buffer>`] warm
    /// so subsequent bindings at different offsets inside the same ring buffer
    /// resolve in O(1) without touching `BufferCache`.
    #[inline]
    const fn invalidate_range(&mut self) {
        self.last_addr = u64::MAX;
        self.last_size = 0;
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &mut self,
        range: &MultiRange,
        buffer_cache: &BufferCache,
        stage: BufferStage,
        is_write: bool,
        aligned: bool,
        cache_gen: u64,
        cur_seq: i32,
    ) -> BufferRange {
        if range.count() == 1 && !is_write {
            let sub = range.get_sub_range(0);
            let addr = sub.address();
            if addr == PTE_UNMAPPED {
                return BufferRange::EMPTY;
            }
            let sz = sub.size();
            if self.cache_gen == Some(cache_gen) {
                if let Some(ref buf) = self.buf {
                    if buf.fully_contains(addr, sz) {
                        let fdg = buf.force_dirty_gen();
                        if self.last_addr == addr
                            && self.last_size == sz
                            && self.sync_seq == cur_seq
                            && self.force_dirty_gen == fdg
                            && !buf.has_virtual_deps()
                        {
                            return self.range;
                        }
                        buf.copy_from_dependant_virtual_buffers();
                        if sz != 0 {
                            buf.synchronize_memory(addr, sz);
                        }
                        if self.last_addr != addr || self.last_size != sz {
                            self.range = if aligned {
                                buf.get_range_aligned(addr, sz, false)
                            } else {
                                buf.get_range(addr, sz, false)
                            };
                            self.last_addr = addr;
                            self.last_size = sz;
                        }
                        self.sync_seq = cur_seq;
                        self.force_dirty_gen = buf.force_dirty_gen();
                        return self.range;
                    }
                }
            }
            let resolved = if aligned {
                buffer_cache.get_buffer_range_aligned(addr, sz, stage, false)
            } else {
                buffer_cache.get_buffer_range(addr, sz, stage, false)
            };
            if let Some(buf) = buffer_cache.find_buffer_arc(addr, sz) {
                self.force_dirty_gen = buf.force_dirty_gen();
                self.buf = Some(buf);
                self.range = resolved;
                self.last_addr = addr;
                self.last_size = sz;
                self.cache_gen = Some(cache_gen);
                self.sync_seq = cur_seq;
            } else {
                self.invalidate();
            }
            return resolved;
        }
        self.invalidate();
        if aligned {
            buffer_cache.get_buffer_range_aligned_from_multi(range, stage, is_write)
        } else {
            buffer_cache.get_buffer_range_from_multi(range, stage, is_write)
        }
    }

    #[inline]
    fn sync_only(
        &mut self,
        range: &MultiRange,
        buffer_cache: &BufferCache,
        cache_gen: u64,
        cur_seq: i32,
    ) {
        if range.count() == 1 && self.cache_gen == Some(cache_gen) {
            let sub = range.get_sub_range(0);
            let addr = sub.address();
            let sz = sub.size();
            if addr == PTE_UNMAPPED {
                return;
            }
            if let Some(ref buf) = self.buf {
                if buf.fully_contains(addr, sz) {
                    let fdg = buf.force_dirty_gen();
                    if self.last_addr == addr
                        && self.last_size == sz
                        && self.sync_seq == cur_seq
                        && self.force_dirty_gen == fdg
                        && !buf.has_virtual_deps()
                    {
                        return;
                    }
                    if sz != 0 {
                        buf.copy_from_dependant_virtual_buffers();
                        buf.synchronize_memory(addr, sz);
                    }
                    self.sync_seq = cur_seq;
                    self.force_dirty_gen = buf.force_dirty_gen();
                    return;
                }
            }
        }
        buffer_cache.synchronize_buffer_range_from_multi(range);
    }
}

// ---------------------------------------------------------------------------
// BuffersPerStage
// ---------------------------------------------------------------------------

/// Per-shader-stage buffer binding info.
struct BuffersPerStage {
    /// Shader buffer descriptors.
    bindings: Vec<BufferDescriptor>,
    /// Buffer bounds for each slot.
    buffers: Vec<BufferBounds>,
    /// Per-slot resolved host buffer cache.
    cached: Vec<CachedSlot>,
    /// Per-slot last bound `(gpu_va, size, remap_gen, cache_gen)` for fast-skip
    /// of redundant `set_graphics_uniform_buffer` translations.
    last_ubo_va: Vec<(u64, u64, u64, u64)>,
    /// Per-slot last bound host `(binding, BufferRange)` sent to the pipeline so
    /// `bind_buffers_multi` emits only genuinely changed UBO/SSBO assignments.
    last_bound_host: Vec<(i32, BufferRange)>,
    /// Bitmask of mapped (non-unmapped) slots for O(1) use-mask queries.
    use_mask: u32,
    /// Whether each binding is unaligned.
    unaligned: Vec<bool>,
    /// Number of active bindings.
    count: usize,
}

impl BuffersPerStage {
    fn new(count: usize) -> Self {
        Self {
            bindings: vec![BufferDescriptor::new(0, 0, 0); count],
            buffers: vec![
                BufferBounds::new(
                    MultiRange::single(PTE_UNMAPPED, 0),
                    BufferUsageFlags::empty(),
                );
                count
            ],
            cached: vec![CachedSlot::default(); count],
            last_ubo_va: vec![(u64::MAX, 0, u64::MAX, u64::MAX); count],
            last_bound_host: vec![(-1, BufferRange::EMPTY); count],
            use_mask: 0,
            unaligned: vec![false; count],
            count: 0,
        }
    }

    fn set_bounds(&mut self, index: usize, range: MultiRange, flags: BufferUsageFlags) -> bool {
        let cur = &self.buffers[index];
        if cur.range == range && cur.flags == flags {
            return false;
        }
        let mapped = !range.is_unmapped();
        self.buffers[index] = BufferBounds::new(range, flags);
        if index < 32 {
            if mapped {
                self.use_mask |= 1u32 << index;
            } else {
                self.use_mask &= !(1u32 << index);
            }
        }
        self.cached[index].invalidate_range();
        true
    }

    fn invalidate_cache(&mut self) {
        for slot in &mut self.cached {
            slot.invalidate();
        }
        self.last_bound_host.fill((-1, BufferRange::EMPTY));
    }

    fn clear_last_bound_host(&mut self) {
        self.last_bound_host.fill((-1, BufferRange::EMPTY));
    }

    fn set_bindings(&mut self, descriptors: &[BufferDescriptor]) {
        self.count = descriptors.len();
        if self.count != 0 {
            self.bindings[..self.count].copy_from_slice(descriptors);
        }
        self.clear_last_bound_host();
    }
}

// ---------------------------------------------------------------------------
// Free helpers
// ---------------------------------------------------------------------------

/// Track whether a storage buffer offset is unaligned with respect to the
/// required storage-buffer-offset alignment.
fn record_storage_alignment(
    unaligned_count: &mut i32,
    buffers: &mut BuffersPerStage,
    index: usize,
    gpu_va: u64,
    alignment: u64,
) {
    let unaligned = (gpu_va & (alignment - 1)) != 0;

    if unaligned || *unaligned_count > 0 {
        let current = &mut buffers.unaligned[index];
        if *current != unaligned {
            *current = unaligned;
            *unaligned_count += if unaligned { 1 } else { -1 };
        }
    }
}

// ---------------------------------------------------------------------------
// BufferManager
// ---------------------------------------------------------------------------

/// Type-erased callback invoked at commit time to attach a resolved
/// [`BufferRange`] to its target buffer texture (or texture/image array slot).
pub type BufferStorageSetter = Box<dyn FnOnce(BufferRange) + Send + Sync>;

/// Orchestrates buffer creation, binding, and synchronization for one GPU
/// channel's compute and graphics pipelines.
pub struct BufferManager {
    // -- Unaligned storage tracking --
    unaligned_storage_buffers: i32,

    /// Whether transform feedback outputs are active.
    pub has_transform_feedback_outputs: bool,

    // -- Bound state --
    index_buffer: IndexBuffer,
    index_buffer_cached: CachedSlot,
    last_ib_va: (u64, u64, u64, u64),
    last_bound_ib: Option<(BufferRange, IndexType)>,
    vertex_buffers: Vec<VertexBuffer>,
    vertex_buffers_cached: Vec<CachedSlot>,
    last_vb_va: [(u64, u64, u64, u64); constants::TOTAL_VERTEX_BUFFERS],
    last_bound_vbs: [VertexBufferDescriptor; constants::TOTAL_VERTEX_BUFFERS],
    last_bound_vbs_valid: bool,
    transform_feedback_buffers: Vec<BufferBounds>,

    buffer_textures: Vec<BufferTextureBinding<BufferStorageSetter>>,
    buffer_texture_arrays: Vec<BufferTextureArrayBinding<(), BufferStorageSetter>>,
    buffer_image_arrays: Vec<BufferTextureArrayBinding<(), BufferStorageSetter>>,

    ranges: Vec<BufferAssignment>,

    // -- Per-stage bindings --
    cp_storage_buffers: BuffersPerStage,
    cp_uniform_buffers: BuffersPerStage,
    gp_storage_buffers: Vec<BuffersPerStage>,
    gp_uniform_buffers: Vec<BuffersPerStage>,

    // -- Dirty flags --
    gp_storage_buffers_dirty: bool,
    gp_uniform_buffers_dirty: bool,
    index_buffer_dirty: bool,
    vertex_buffers_dirty: bool,
    vertex_buffers_enable_mask: u32,
    transform_feedback_buffers_dirty: bool,
    rebind: bool,
    /// Last observed [`BufferCache::generation`] so buffer merges/replacements
    /// automatically force a full rebind across all stages.
    last_cache_generation: u64,
}

impl BufferManager {
    /// Create a new buffer manager.
    #[must_use]
    pub fn new() -> Self {
        let mut gp_storage = Vec::with_capacity(constants::SHADER_STAGES);
        let mut gp_uniform = Vec::with_capacity(constants::SHADER_STAGES);

        for _ in 0..constants::SHADER_STAGES {
            gp_storage.push(BuffersPerStage::new(constants::TOTAL_GP_STORAGE_BUFFERS));
            gp_uniform.push(BuffersPerStage::new(constants::TOTAL_GP_UNIFORM_BUFFERS));
        }

        Self {
            unaligned_storage_buffers: 0,
            has_transform_feedback_outputs: false,
            index_buffer: IndexBuffer {
                range: MultiRange::single(PTE_UNMAPPED, 0),
                index_type: IndexType::UShort,
            },
            index_buffer_cached: CachedSlot::default(),
            last_ib_va: (u64::MAX, 0, u64::MAX, u64::MAX),
            last_bound_ib: None,
            vertex_buffers: (0..constants::TOTAL_VERTEX_BUFFERS)
                .map(|_| VertexBuffer {
                    range: MultiRange::single(PTE_UNMAPPED, 0),
                    stride: 0,
                    divisor: 0,
                })
                .collect(),
            vertex_buffers_cached: vec![CachedSlot::default(); constants::TOTAL_VERTEX_BUFFERS],
            last_vb_va: [(u64::MAX, 0, u64::MAX, u64::MAX); constants::TOTAL_VERTEX_BUFFERS],
            last_bound_vbs: [VertexBufferDescriptor {
                buffer: BufferRange::EMPTY,
                stride: 0,
                divisor: 0,
            }; constants::TOTAL_VERTEX_BUFFERS],
            last_bound_vbs_valid: false,
            transform_feedback_buffers: vec![
                BufferBounds::new(
                    MultiRange::single(PTE_UNMAPPED, 0),
                    BufferUsageFlags::empty(),
                );
                constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS
            ],
            buffer_textures: Vec::new(),
            buffer_texture_arrays: Vec::new(),
            buffer_image_arrays: Vec::new(),
            ranges: vec![
                BufferAssignment::new(0, BufferRange::EMPTY);
                constants::TOTAL_GP_UNIFORM_BUFFERS * constants::SHADER_STAGES
            ],
            cp_storage_buffers: BuffersPerStage::new(constants::TOTAL_CP_STORAGE_BUFFERS),
            cp_uniform_buffers: BuffersPerStage::new(constants::TOTAL_CP_UNIFORM_BUFFERS),
            gp_storage_buffers: gp_storage,
            gp_uniform_buffers: gp_uniform,
            gp_storage_buffers_dirty: false,
            gp_uniform_buffers_dirty: false,
            index_buffer_dirty: false,
            vertex_buffers_dirty: false,
            vertex_buffers_enable_mask: 0,
            transform_feedback_buffers_dirty: false,
            rebind: false,
            last_cache_generation: 0,
        }
    }

    /// Whether any storage buffers have unaligned offsets.
    #[must_use]
    pub const fn has_unaligned_storage_buffers(&self) -> bool {
        self.unaligned_storage_buffers > 0
    }

    /// Clones the uniform-buffer binding bounds (graphics per-stage and
    /// compute) into a detached `BufferManager`.
    ///
    /// Shader translation (`ShaderCache::get_graphics_shader`) constructs
    /// `GpuAccessor`s that hold an `Arc<BufferManager>` and query only the
    /// uniform-buffer addresses/sizes/use-masks. The C# `GpuAccessor` reads
    /// those through the live channel `BufferManager`; translation runs
    /// synchronously inside `GetGraphicsShader`, so a snapshot taken at call
    /// time observes exactly the same state. This method produces that
    /// snapshot for callers that hold the live manager by `&mut` reference.
    #[must_use]
    pub fn clone_uniform_binding_state(&self) -> Self {
        let mut snapshot = Self::new();

        for stage in 0..constants::SHADER_STAGES {
            for index in 0..constants::TOTAL_GP_UNIFORM_BUFFERS {
                snapshot.gp_uniform_buffers[stage].buffers[index] =
                    self.gp_uniform_buffers[stage].buffers[index].clone();
            }
            snapshot.gp_uniform_buffers[stage].use_mask = self.gp_uniform_buffers[stage].use_mask;
        }

        for index in 0..constants::TOTAL_CP_UNIFORM_BUFFERS {
            snapshot.cp_uniform_buffers.buffers[index] =
                self.cp_uniform_buffers.buffers[index].clone();
        }
        snapshot.cp_uniform_buffers.use_mask = self.cp_uniform_buffers.use_mask;

        snapshot
    }

    // -----------------------------------------------------------------------
    // Index buffer
    // -----------------------------------------------------------------------

    /// Set the index buffer from a GPU virtual address.
    pub fn set_index_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        gpu_va: u64,
        size: u64,
        index_type: IndexType,
    ) {
        let remap_gen = memory_manager.remap_generation();
        let cache_gen = buffer_cache.generation();
        let key = (gpu_va, size, remap_gen, cache_gen);
        if self.last_ib_va == key {
            if self.index_buffer.index_type != index_type {
                self.index_buffer.index_type = index_type;
                self.index_buffer_dirty = true;
            }
            return;
        }
        let range = buffer_cache.translate_and_create_buffer(
            memory_manager,
            gpu_va,
            size,
            BufferStage::IndexBuffer,
        );
        self.last_ib_va = (gpu_va, size, remap_gen, buffer_cache.generation());

        if self.index_buffer.range != range {
            self.index_buffer.range = range;
            self.index_buffer_cached.invalidate_range();
            self.index_buffer_dirty = true;
        }
        if self.index_buffer.index_type != index_type {
            self.index_buffer.index_type = index_type;
            self.index_buffer_dirty = true;
        }
    }

    /// Override the index buffer with a pre-built host range.
    pub fn set_index_buffer_range<P: Pipeline>(
        &mut self,
        pipeline: &P,
        buffer: BufferRange,
        index_type: IndexType,
    ) {
        pipeline.set_index_buffer(buffer, index_type);
        self.last_bound_ib = None;
        self.index_buffer_dirty = true;
    }

    // -----------------------------------------------------------------------
    // Vertex buffers
    // -----------------------------------------------------------------------

    /// Set a vertex buffer from a GPU virtual address.
    #[allow(clippy::too_many_arguments)]
    pub fn set_vertex_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        index: usize,
        gpu_va: u64,
        size: u64,
        stride: i32,
        divisor: i32,
    ) {
        let remap_gen = memory_manager.remap_generation();
        let cache_gen = buffer_cache.generation();
        let key = (gpu_va, size, remap_gen, cache_gen);
        if self.last_vb_va[index] == key {
            let vb = &mut self.vertex_buffers[index];
            if vb.stride != stride || vb.divisor != divisor {
                vb.stride = stride;
                vb.divisor = divisor;
                self.vertex_buffers_dirty = true;
            }
            return;
        }
        let range = buffer_cache.translate_and_create_buffer(
            memory_manager,
            gpu_va,
            size,
            BufferStage::VertexBuffer,
        );
        self.last_vb_va[index] = (gpu_va, size, remap_gen, buffer_cache.generation());

        let unmapped = range.is_unmapped();
        let vb = &mut self.vertex_buffers[index];
        let mut changed = false;
        if vb.range != range {
            vb.range = range;
            self.vertex_buffers_cached[index].invalidate_range();
            changed = true;
        }
        if vb.stride != stride || vb.divisor != divisor {
            vb.stride = stride;
            vb.divisor = divisor;
            changed = true;
        }
        if changed {
            self.vertex_buffers_dirty = true;
        }

        if unmapped {
            self.vertex_buffers_enable_mask &= !(1u32 << index);
        } else {
            self.vertex_buffers_enable_mask |= 1u32 << index;
        }
    }

    // -----------------------------------------------------------------------
    // Transform feedback buffers
    // -----------------------------------------------------------------------

    /// Set a transform feedback buffer.
    pub fn set_transform_feedback_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        index: usize,
        gpu_va: u64,
        size: u64,
    ) {
        let range = buffer_cache.translate_and_create_multi_buffers(
            memory_manager,
            gpu_va,
            size,
            BufferStage::TransformFeedback,
        );

        self.transform_feedback_buffers[index] =
            BufferBounds::new(range, BufferUsageFlags::empty());
        self.transform_feedback_buffers_dirty = true;
    }

    // -----------------------------------------------------------------------
    // Compute buffers
    // -----------------------------------------------------------------------

    /// Set a compute storage buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn set_compute_storage_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        capabilities: &Capabilities,
        index: usize,
        mut gpu_va: u64,
        mut size: u64,
        flags: BufferUsageFlags,
    ) {
        let alignment = capabilities.storage_buffer_offset_alignment as u64;
        size += gpu_va & (alignment - 1);

        record_storage_alignment(
            &mut self.unaligned_storage_buffers,
            &mut self.cp_storage_buffers,
            index,
            gpu_va,
            alignment,
        );

        gpu_va = bit_utils::align_down_u64(gpu_va, alignment);

        let range = buffer_cache.translate_and_create_multi_buffers(
            memory_manager,
            gpu_va,
            size,
            BufferStage::Compute,
        );

        self.cp_storage_buffers.set_bounds(index, range, flags);
    }

    /// Set a compute uniform buffer.
    pub fn set_compute_uniform_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        index: usize,
        gpu_va: u64,
        size: u64,
    ) {
        let range = buffer_cache.translate_and_create_buffer(
            memory_manager,
            gpu_va,
            size,
            BufferStage::Compute,
        );

        self.cp_uniform_buffers
            .set_bounds(index, range, BufferUsageFlags::empty());
    }

    // -----------------------------------------------------------------------
    // Graphics buffers
    // -----------------------------------------------------------------------

    /// Set a graphics storage buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn set_graphics_storage_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        capabilities: &Capabilities,
        stage: usize,
        index: usize,
        mut gpu_va: u64,
        mut size: u64,
        flags: BufferUsageFlags,
    ) {
        let raw_gpu_va = gpu_va;
        let raw_size = size;
        let remap_gen = memory_manager.remap_generation();
        let cache_gen = buffer_cache.generation();
        let key = (raw_gpu_va, raw_size, remap_gen, cache_gen);
        if self.gp_storage_buffers[stage].last_ubo_va[index] == key {
            let bounds = &mut self.gp_storage_buffers[stage].buffers[index];
            if bounds.flags != flags {
                bounds.flags = flags;
                self.gp_storage_buffers_dirty = true;
            }
            return;
        }

        let alignment = capabilities.storage_buffer_offset_alignment as u64;
        size += gpu_va & (alignment - 1);

        record_storage_alignment(
            &mut self.unaligned_storage_buffers,
            &mut self.gp_storage_buffers[stage],
            index,
            gpu_va,
            alignment,
        );

        gpu_va = bit_utils::align_down_u64(gpu_va, alignment);

        let range = buffer_cache.translate_and_create_multi_buffers(
            memory_manager,
            gpu_va,
            size,
            BufferStage::from_graphics_stage_index(stage),
        );
        self.gp_storage_buffers[stage].last_ubo_va[index] =
            (raw_gpu_va, raw_size, remap_gen, buffer_cache.generation());

        if self.gp_storage_buffers[stage].set_bounds(index, range, flags) {
            self.gp_storage_buffers_dirty = true;
        }
    }

    /// Set a graphics uniform buffer.
    pub fn set_graphics_uniform_buffer(
        &mut self,
        buffer_cache: &mut BufferCache,
        memory_manager: &MemoryManager,
        stage: usize,
        index: usize,
        gpu_va: u64,
        size: u64,
    ) {
        let remap_gen = memory_manager.remap_generation();
        let cache_gen = buffer_cache.generation();
        let key = (gpu_va, size, remap_gen, cache_gen);
        if self.gp_uniform_buffers[stage].last_ubo_va[index] == key {
            return;
        }
        let range = buffer_cache.translate_and_create_buffer(
            memory_manager,
            gpu_va,
            size,
            BufferStage::from_graphics_stage_index(stage),
        );
        self.gp_uniform_buffers[stage].last_ubo_va[index] =
            (gpu_va, size, remap_gen, buffer_cache.generation());

        if self.gp_uniform_buffers[stage].set_bounds(index, range, BufferUsageFlags::empty()) {
            self.gp_uniform_buffers_dirty = true;
        }
    }

    // -----------------------------------------------------------------------
    // Instance draw + rebind helpers
    // -----------------------------------------------------------------------

    /// Set instanced draw vertex count (for transform feedback emulation).
    pub fn set_instanced_draw_vertex_count<R: Renderer>(
        &self,
        context: &crate::gpu_context::GpuContext<R>,
        vertex_count: i32,
    ) {
        let caps = context.capabilities();
        if !caps.supports_transform_feedback && self.has_transform_feedback_outputs {
            let mut support = context.support_buffer_updater().lock();
            support.set_tfe_vertex_count(vertex_count);
            support.commit(context.renderer());
        }
    }

    /// Force transform feedback and storage buffers dirty.
    pub const fn force_transform_feedback_and_storage_buffers_dirty(&mut self) {
        self.transform_feedback_buffers_dirty = true;
        self.gp_storage_buffers_dirty = true;
    }

    // -----------------------------------------------------------------------
    // Binding configuration
    // -----------------------------------------------------------------------

    /// Set compute buffer binding descriptors.
    pub fn set_compute_buffer_bindings(&mut self, bindings: &CachedShaderBindings) {
        self.cp_storage_buffers
            .set_bindings(&bindings.storage_buffer_bindings[0]);
        self.cp_uniform_buffers
            .set_bindings(&bindings.constant_buffer_bindings[0]);
    }

    /// Set graphics buffer binding descriptors.
    pub fn set_graphics_buffer_bindings(&mut self, bindings: &CachedShaderBindings) {
        for i in 0..constants::SHADER_STAGES {
            self.gp_storage_buffers[i].set_bindings(&bindings.storage_buffer_bindings[i]);
            self.gp_uniform_buffers[i].set_bindings(&bindings.constant_buffer_bindings[i]);
        }

        self.gp_storage_buffers_dirty = true;
        self.gp_uniform_buffers_dirty = true;
    }

    // -----------------------------------------------------------------------
    // Uniform buffer queries
    // -----------------------------------------------------------------------

    /// Get compute uniform buffer use mask.
    #[inline]
    #[must_use]
    pub const fn get_compute_uniform_buffer_use_mask(&self) -> u32 {
        self.cp_uniform_buffers.use_mask
    }

    /// Get graphics uniform buffer use mask for a stage.
    #[inline]
    #[must_use]
    pub fn get_graphics_uniform_buffer_use_mask(&self, stage: usize) -> u32 {
        self.gp_uniform_buffers[stage].use_mask
    }

    /// Get compute uniform buffer address at index.
    #[must_use]
    pub fn get_compute_uniform_buffer_address(&self, index: usize) -> u64 {
        self.cp_uniform_buffers.buffers[index]
            .range
            .get_sub_range(0)
            .address()
    }

    /// Get compute uniform buffer size at index.
    #[must_use]
    pub fn get_compute_uniform_buffer_size(&self, index: usize) -> i32 {
        self.cp_uniform_buffers.buffers[index]
            .range
            .get_sub_range(0)
            .size() as i32
    }

    /// Get graphics uniform buffer address.
    #[must_use]
    pub fn get_graphics_uniform_buffer_address(&self, stage: usize, index: usize) -> u64 {
        self.gp_uniform_buffers[stage].buffers[index]
            .range
            .get_sub_range(0)
            .address()
    }

    /// Get graphics uniform buffer size.
    #[must_use]
    pub fn get_graphics_uniform_buffer_size(&self, stage: usize, index: usize) -> i32 {
        self.gp_uniform_buffers[stage].buffers[index]
            .range
            .get_sub_range(0)
            .size() as i32
    }

    /// Get uniform buffer bounds.
    #[must_use]
    pub fn get_uniform_buffer_bounds(
        &self,
        is_compute: bool,
        stage: usize,
        index: usize,
    ) -> &BufferBounds {
        if is_compute {
            &self.cp_uniform_buffers.buffers[index]
        } else {
            &self.gp_uniform_buffers[stage].buffers[index]
        }
    }

    // -----------------------------------------------------------------------
    // Commit compute bindings
    // -----------------------------------------------------------------------

    /// Commit compute bindings to the host pipeline (and flush `SupportBuffer` UBO).
    pub fn commit_compute_bindings<R: Renderer>(
        &mut self,
        renderer: &R,
        buffer_cache: &BufferCache,
        support_buffer_updater: &mut super::support_buffer_updater::SupportBufferUpdater,
    ) {
        self.last_cache_generation = buffer_cache.generation();
        let pipeline = renderer.pipeline();
        Self::bind_buffers_single(
            &mut self.ranges,
            pipeline,
            buffer_cache,
            &self.cp_storage_buffers,
            true,
        );
        Self::bind_buffers_single(
            &mut self.ranges,
            pipeline,
            buffer_cache,
            &self.cp_uniform_buffers,
            false,
        );

        self.commit_buffer_texture_bindings(buffer_cache);
        support_buffer_updater.commit(renderer);

        // Compute dispatch invalidates graphics pipeline state, so force rebind.
        self.rebind();
    }

    // -----------------------------------------------------------------------
    // Commit graphics bindings
    // -----------------------------------------------------------------------

    /// Commit graphics bindings to the host pipeline (and flush `SupportBuffer` UBO).
    pub fn commit_graphics_bindings<R: Renderer>(
        &mut self,
        renderer: &R,
        buffer_cache: &BufferCache,
        capabilities: &Capabilities,
        indexed: bool,
        support_buffer_updater: &mut super::support_buffer_updater::SupportBufferUpdater,
    ) {
        let cache_gen = buffer_cache.generation();
        if self.last_cache_generation != cache_gen {
            self.rebind = true;
            self.last_cache_generation = cache_gen;
            self.index_buffer_cached.invalidate();
            for slot in &mut self.vertex_buffers_cached {
                slot.invalidate();
            }
            for stage in &mut self.gp_storage_buffers {
                stage.invalidate_cache();
            }
            for stage in &mut self.gp_uniform_buffers {
                stage.invalidate_cache();
            }
        }
        let rebind = self.rebind;
        if rebind {
            self.last_bound_ib = None;
            self.last_bound_vbs_valid = false;
            for stage in &mut self.gp_storage_buffers {
                stage.clear_last_bound_host();
            }
            for stage in &mut self.gp_uniform_buffers {
                stage.clear_last_bound_host();
            }
        }
        let cur_seq = buffer_cache.sequence_number();
        let pipeline = renderer.pipeline();
        // -- Index buffer --
        if indexed {
            if self.index_buffer_dirty || rebind {
                self.index_buffer_dirty = false;

                if !self.index_buffer.range.is_unmapped() {
                    let buffer = self.index_buffer_cached.resolve(
                        &self.index_buffer.range,
                        buffer_cache,
                        BufferStage::IndexBuffer,
                        false,
                        false,
                        cache_gen,
                        cur_seq,
                    );
                    let key = Some((buffer, self.index_buffer.index_type));
                    if self.last_bound_ib != key {
                        self.last_bound_ib = key;
                        pipeline.set_index_buffer(buffer, self.index_buffer.index_type);
                    }
                }
            } else if !self.index_buffer.range.is_unmapped() {
                self.index_buffer_cached.sync_only(
                    &self.index_buffer.range,
                    buffer_cache,
                    cache_gen,
                    cur_seq,
                );
            }
        } else if rebind {
            self.index_buffer_dirty = true;
        }

        // -- Vertex buffers --
        let vb_mask = self.vertex_buffers_enable_mask;

        if self.vertex_buffers_dirty || rebind {
            self.vertex_buffers_dirty = false;

            let mut vb_descs = [VertexBufferDescriptor {
                buffer: BufferRange::EMPTY,
                stride: 0,
                divisor: 0,
            }; constants::TOTAL_VERTEX_BUFFERS];

            for index in 0..constants::TOTAL_VERTEX_BUFFERS {
                if (vb_mask >> index) == 0 {
                    break;
                }

                let vb = &self.vertex_buffers[index];
                if vb.range.is_unmapped() {
                    continue;
                }

                let buffer = self.vertex_buffers_cached[index].resolve(
                    &vb.range,
                    buffer_cache,
                    BufferStage::VertexBuffer,
                    false,
                    false,
                    cache_gen,
                    cur_seq,
                );

                vb_descs[index] = VertexBufferDescriptor {
                    buffer,
                    stride: vb.stride,
                    divisor: vb.divisor,
                };
            }

            if !self.last_bound_vbs_valid || self.last_bound_vbs != vb_descs {
                self.last_bound_vbs = vb_descs;
                self.last_bound_vbs_valid = true;
                pipeline.set_vertex_buffers(&vb_descs);
            }
        } else {
            for index in 0..constants::TOTAL_VERTEX_BUFFERS {
                if (vb_mask >> index) == 0 {
                    break;
                }
                let vb = &self.vertex_buffers[index];
                if vb.range.is_unmapped() {
                    continue;
                }
                self.vertex_buffers_cached[index].sync_only(
                    &vb.range,
                    buffer_cache,
                    cache_gen,
                    cur_seq,
                );
            }
        }

        // -- Transform feedback buffers --
        if self.transform_feedback_buffers_dirty || self.rebind {
            self.transform_feedback_buffers_dirty = false;

            if capabilities.supports_transform_feedback {
                let mut tfbs = [BufferRange::EMPTY; constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS];

                for index in 0..constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS {
                    let tfb = &self.transform_feedback_buffers[index];
                    if tfb.is_unmapped() {
                        continue;
                    }
                    tfbs[index] = buffer_cache.get_buffer_range_from_multi(
                        &tfb.range,
                        BufferStage::TransformFeedback,
                        true,
                    );
                }

                pipeline.set_transform_feedback_buffers(&tfbs);
            } else if self.has_transform_feedback_outputs {
                let alignment = capabilities.storage_buffer_offset_alignment as u64;

                let mut buffers =
                    std::array::from_fn::<_, { constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS }, _>(
                        |_| BufferAssignment::new(0, BufferRange::EMPTY),
                    );

                for index in 0..constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS {
                    let tfb = &self.transform_feedback_buffers[index];
                    if tfb.is_unmapped() {
                        buffers[index] = BufferAssignment::new(index as i32, BufferRange::EMPTY);
                        continue;
                    }

                    let range = &tfb.range;
                    let address0 = range.get_sub_range(0).address();
                    let address = bit_utils::align_down_u64(address0, alignment);

                    let adjusted_range = if range.count() == 1 {
                        MultiRange::single(
                            address,
                            range.get_sub_range(0).size() + (address0 - address),
                        )
                    } else {
                        let mut sub_ranges = Vec::with_capacity(range.count());
                        sub_ranges.push(MemoryRange::new(
                            address,
                            range.get_sub_range(0).size() + (address0 - address),
                        ));
                        for i in 1..range.count() {
                            sub_ranges.push(range.get_sub_range(i));
                        }
                        MultiRange::new(sub_ranges)
                    };

                    let tfe_offset = ((address0 as i32) & (alignment as i32 - 1)) / 4;
                    support_buffer_updater.set_tfe_offset(index, tfe_offset);

                    buffers[index] = BufferAssignment::new(
                        index as i32,
                        buffer_cache.get_buffer_range_from_multi(
                            &adjusted_range,
                            BufferStage::TransformFeedback,
                            true,
                        ),
                    );
                }

                pipeline.set_storage_buffers(&buffers);
            }
        } else {
            for index in 0..constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS {
                let tfb = &self.transform_feedback_buffers[index];
                if tfb.is_unmapped() {
                    continue;
                }
                buffer_cache.synchronize_buffer_range_from_multi(&tfb.range);
            }
        }

        // -- Storage buffers --
        if self.gp_storage_buffers_dirty || self.rebind {
            self.gp_storage_buffers_dirty = false;
            Self::bind_buffers_multi(
                &mut self.ranges,
                pipeline,
                buffer_cache,
                &mut self.gp_storage_buffers,
                true,
                cache_gen,
                cur_seq,
            );
        } else {
            Self::update_buffers(
                buffer_cache,
                &mut self.gp_storage_buffers,
                cache_gen,
                cur_seq,
            );
        }

        // -- Uniform buffers --
        if self.gp_uniform_buffers_dirty || self.rebind {
            self.gp_uniform_buffers_dirty = false;
            Self::bind_buffers_multi(
                &mut self.ranges,
                pipeline,
                buffer_cache,
                &mut self.gp_uniform_buffers,
                false,
                cache_gen,
                cur_seq,
            );
        } else {
            Self::update_buffers(
                buffer_cache,
                &mut self.gp_uniform_buffers,
                cache_gen,
                cur_seq,
            );
        }

        self.commit_buffer_texture_bindings(buffer_cache);
        support_buffer_updater.commit(renderer);

        self.rebind = false;
    }

    // -----------------------------------------------------------------------
    // Internal: bind buffers (multi-stage)
    // -----------------------------------------------------------------------

    fn bind_buffers_multi<P: Pipeline>(
        ranges_buf: &mut [BufferAssignment],
        pipeline: &P,
        buffer_cache: &BufferCache,
        bindings: &mut [BuffersPerStage],
        is_storage: bool,
        cache_gen: u64,
        cur_seq: i32,
    ) {
        let mut ranges_count = 0usize;

        for (stage_idx, buffers) in bindings.iter_mut().enumerate() {
            let stage = BufferStage::from_graphics_stage_index(stage_idx);

            for i in 0..buffers.count {
                let binding_info = &buffers.bindings[i];
                let slot_idx = binding_info.slot as usize;
                let bounds = &buffers.buffers[slot_idx];

                if !bounds.is_unmapped() {
                    let is_write = bounds.flags.contains(BufferUsageFlags::WRITE);
                    let range = buffers.cached[slot_idx].resolve(
                        &bounds.range,
                        buffer_cache,
                        stage,
                        is_write,
                        is_storage,
                        cache_gen,
                        cur_seq,
                    );

                    let key = (binding_info.binding, range);
                    if buffers.last_bound_host[i] != key {
                        buffers.last_bound_host[i] = key;
                        ranges_buf[ranges_count] =
                            BufferAssignment::new(binding_info.binding, range);
                        ranges_count += 1;
                    }
                }
            }
        }

        if ranges_count != 0 {
            if is_storage {
                pipeline.set_storage_buffers(&ranges_buf[..ranges_count]);
            } else {
                pipeline.set_uniform_buffers(&ranges_buf[..ranges_count]);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Internal: bind buffers (single stage)
    // -----------------------------------------------------------------------

    fn bind_buffers_single<P: Pipeline>(
        ranges_buf: &mut [BufferAssignment],
        pipeline: &P,
        buffer_cache: &BufferCache,
        buffers: &BuffersPerStage,
        is_storage: bool,
    ) {
        let mut ranges_count = 0usize;

        for i in 0..buffers.count {
            let binding_info = &buffers.bindings[i];
            let bounds = &buffers.buffers[binding_info.slot as usize];

            if !bounds.is_unmapped() {
                let is_write = bounds.flags.contains(BufferUsageFlags::WRITE);
                let range = if is_storage {
                    buffer_cache.get_buffer_range_aligned_from_multi(
                        &bounds.range,
                        BufferStage::Compute,
                        is_write,
                    )
                } else {
                    buffer_cache.get_buffer_range_from_multi(
                        &bounds.range,
                        BufferStage::Compute,
                        false,
                    )
                };

                ranges_buf[ranges_count] = BufferAssignment::new(binding_info.binding, range);
                ranges_count += 1;
            }
        }

        if ranges_count != 0 {
            if is_storage {
                pipeline.set_storage_buffers(&ranges_buf[..ranges_count]);
            } else {
                pipeline.set_uniform_buffers(&ranges_buf[..ranges_count]);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Internal: update (sync only, no rebind)
    // -----------------------------------------------------------------------

    fn update_buffers(
        buffer_cache: &BufferCache,
        bindings: &mut [BuffersPerStage],
        cache_gen: u64,
        cur_seq: i32,
    ) {
        for buffers in bindings {
            for i in 0..buffers.count {
                let slot_idx = buffers.bindings[i].slot as usize;
                let bounds = &buffers.buffers[slot_idx];
                if bounds.is_unmapped() {
                    continue;
                }
                buffers.cached[slot_idx].sync_only(&bounds.range, buffer_cache, cache_gen, cur_seq);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Buffer texture bindings
    // -----------------------------------------------------------------------

    /// Queue a buffer texture binding whose `apply_storage` callback attaches
    /// the resolved [`BufferRange`] to the host buffer texture on commit.
    pub fn set_buffer_texture_storage(
        &mut self,
        buffer_cache: &mut BufferCache,
        stage: ShaderStage,
        range: MultiRange,
        binding_info: TextureBindingInfo,
        is_image: bool,
        apply_storage: BufferStorageSetter,
    ) {
        buffer_cache.create_buffer_from_range(&range, BufferStage::from_u8(stage as u8));

        self.buffer_textures.push(BufferTextureBinding::new(
            stage,
            apply_storage,
            range,
            binding_info,
            is_image,
        ));
    }

    /// Queue a buffer texture array element storage binding.
    pub fn set_buffer_texture_array_storage(
        &mut self,
        buffer_cache: &mut BufferCache,
        stage: ShaderStage,
        range: MultiRange,
        binding_info: TextureBindingInfo,
        index: i32,
        apply_storage: BufferStorageSetter,
    ) {
        buffer_cache.create_buffer_from_range(&range, BufferStage::from_u8(stage as u8));

        self.buffer_texture_arrays
            .push(BufferTextureArrayBinding::new(
                (),
                apply_storage,
                range,
                binding_info,
                index,
            ));
    }

    /// Queue a buffer image array element storage binding.
    pub fn set_buffer_image_array_storage(
        &mut self,
        buffer_cache: &mut BufferCache,
        stage: ShaderStage,
        range: MultiRange,
        binding_info: TextureBindingInfo,
        index: i32,
        apply_storage: BufferStorageSetter,
    ) {
        buffer_cache.create_buffer_from_range(&range, BufferStage::from_u8(stage as u8));

        self.buffer_image_arrays
            .push(BufferTextureArrayBinding::new(
                (),
                apply_storage,
                range,
                binding_info,
                index,
            ));
    }

    fn commit_buffer_texture_bindings(&mut self, buffer_cache: &BufferCache) {
        for binding in self.buffer_textures.drain(..) {
            let is_store = binding
                .binding_info
                .flags
                .contains(TextureUsageFlags::IMAGE_STORE);

            let range = buffer_cache.get_buffer_range_from_multi(
                &binding.range,
                BufferStage::from_u8(binding.stage as u8),
                is_store,
            );

            (binding.texture)(range);
        }

        for binding in self.buffer_texture_arrays.drain(..) {
            let range =
                buffer_cache.get_buffer_range_from_multi(&binding.range, BufferStage::None, false);
            (binding.texture)(range);
        }

        for binding in self.buffer_image_arrays.drain(..) {
            let is_store = binding
                .binding_info
                .flags
                .contains(TextureUsageFlags::IMAGE_STORE);
            let range = buffer_cache.get_buffer_range_from_multi(
                &binding.range,
                BufferStage::None,
                is_store,
            );
            (binding.texture)(range);
        }
    }

    // -----------------------------------------------------------------------
    // Rebind
    // -----------------------------------------------------------------------

    /// Force all bindings to be rebound on the next commit.
    pub const fn rebind(&mut self) {
        self.rebind = true;
    }

    /// Returns the physical memory range currently bound for vertex buffer `index`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn vertex_buffer_range(&self, index: usize) -> &MultiRange {
        &self.vertex_buffers[index].range
    }
}

impl Default for BufferManager {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_buffer_manager_defaults() {
        let bm = BufferManager::new();
        assert!(!bm.has_unaligned_storage_buffers());
        assert!(!bm.has_transform_feedback_outputs);
        assert_eq!(bm.vertex_buffers.len(), constants::TOTAL_VERTEX_BUFFERS);
        assert_eq!(
            bm.transform_feedback_buffers.len(),
            constants::TOTAL_TRANSFORM_FEEDBACK_BUFFERS
        );
    }

    #[test]
    fn uniform_buffer_masks_empty() {
        let bm = BufferManager::new();
        assert_eq!(bm.get_compute_uniform_buffer_use_mask(), 0);
        for stage in 0..constants::SHADER_STAGES {
            assert_eq!(bm.get_graphics_uniform_buffer_use_mask(stage), 0);
        }
    }

    #[test]
    fn set_compute_buffer_bindings_updates_count() {
        let mut bm = BufferManager::new();
        let descriptors = vec![
            BufferDescriptor::new(0, 0, 0),
            BufferDescriptor::new(0, 1, 1),
        ];
        let bindings = CachedShaderBindings {
            texture_bindings: vec![vec![]],
            image_bindings: vec![vec![]],
            storage_buffer_bindings: vec![descriptors],
            constant_buffer_bindings: vec![vec![]],
            texture_counts: vec![0],
            max_texture_binding: -1,
            max_image_binding: -1,
        };

        bm.set_compute_buffer_bindings(&bindings);
        assert_eq!(bm.cp_storage_buffers.count, 2);
        assert_eq!(bm.cp_uniform_buffers.count, 0);
    }

    #[test]
    fn set_graphics_buffer_bindings_marks_dirty() {
        let mut bm = BufferManager::new();

        assert!(!bm.gp_storage_buffers_dirty);
        assert!(!bm.gp_uniform_buffers_dirty);

        let mut storage = Vec::with_capacity(constants::SHADER_STAGES);
        let mut uniform = Vec::with_capacity(constants::SHADER_STAGES);
        for _ in 0..constants::SHADER_STAGES {
            storage.push(vec![BufferDescriptor::new(0, 0, 0)]);
            uniform.push(vec![]);
        }

        let bindings = CachedShaderBindings {
            texture_bindings: vec![],
            image_bindings: vec![],
            constant_buffer_bindings: uniform,
            storage_buffer_bindings: storage,
            texture_counts: vec![],
            max_texture_binding: -1,
            max_image_binding: -1,
        };

        bm.set_graphics_buffer_bindings(&bindings);
        assert!(bm.gp_storage_buffers_dirty);
        assert!(bm.gp_uniform_buffers_dirty);
    }

    #[test]
    fn rebind_sets_flag() {
        let mut bm = BufferManager::new();
        assert!(!bm.rebind);
        bm.rebind();
        assert!(bm.rebind);
    }

    #[test]
    fn force_dirty_sets_flags() {
        let mut bm = BufferManager::new();
        bm.force_transform_feedback_and_storage_buffers_dirty();
        assert!(bm.transform_feedback_buffers_dirty);
        assert!(bm.gp_storage_buffers_dirty);
    }

    #[test]
    fn get_uniform_buffer_bounds_compute_vs_graphics() {
        let bm = BufferManager::new();
        let cb = bm.get_uniform_buffer_bounds(true, 0, 0);
        assert!(cb.is_unmapped());
        let gb = bm.get_uniform_buffer_bounds(false, 0, 0);
        assert!(gb.is_unmapped());
    }

    #[test]
    fn record_alignment_tracks_unaligned() {
        let mut count = 0i32;
        let mut stage = BuffersPerStage::new(4);

        // Aligned VA -- count stays zero.
        record_storage_alignment(&mut count, &mut stage, 0, 0x1000, 256);
        assert_eq!(count, 0);
        assert!(!stage.unaligned[0]);

        // Unaligned VA -- count increments.
        record_storage_alignment(&mut count, &mut stage, 1, 0x1001, 256);
        assert_eq!(count, 1);
        assert!(stage.unaligned[1]);

        // Fix alignment -- count decrements.
        record_storage_alignment(&mut count, &mut stage, 1, 0x1000, 256);
        assert_eq!(count, 0);
        assert!(!stage.unaligned[1]);
    }

    #[test]
    fn buffer_stage_from_graphics_index() {
        assert_eq!(
            BufferStage::from_graphics_stage_index(0),
            BufferStage::Vertex
        );
        assert_eq!(
            BufferStage::from_graphics_stage_index(1),
            BufferStage::TessellationControl
        );
        assert_eq!(
            BufferStage::from_graphics_stage_index(4),
            BufferStage::Fragment
        );
        assert_eq!(
            BufferStage::from_graphics_stage_index(99),
            BufferStage::None
        );
    }
}
