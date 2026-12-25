// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The Vulkan GAL `Pipeline`: batched command-buffer recording.
//!
//! Manages cached `VkRenderPass` / `VkFramebuffer` / `VkPipelineLayout` /
//! `VkPipeline` state, per-slot recycled descriptor pools, multi-set GAL
//! `ResourceLayout` support, multi-RT + guest depth-stencil binding, and 7
//! Vulkan 1.0 dynamic states.
//!
//! Port of C# `Ryujinx.Graphics.Vulkan.PipelineBase` + `PipelineFull` +
//! `DescriptorSetUpdater`.

#![allow(clippy::wildcard_imports)] // The GAL Pipeline trait references many types.

use std::collections::{BTreeMap, HashMap};
use std::hash::BuildHasherDefault;
use std::sync::{Arc, Mutex};

use ash::vk::{self, Handle as _};
use ryujinx_graphics_gal::*;

use crate::buffer::BufferRegistry;
use crate::cb_pool::{
    ActiveRenderPass, BoundDynamicGraphicsState, ComputeAccesses, DeferredResource,
    FastDescKeyHasher,
};
use crate::device::{BlendState, DepthStencilState, RasterizerState, VulkanDevice, VulkanError};
use crate::pipeline_cache::{
    BindingSpec, ColorBlendAttachmentKey, ComputePipelineKey, GraphicsPipelineCreateInputs,
    LayoutUsage, PipelineLayoutEntry, PipelineLayoutKey, VertexAttribKey, VertexBindingKey,
    make_graphics_pipeline_key,
};
use crate::program::MAX_TRACKED_UBO_BINDINGS;
use crate::queries::VulkanCounters;
use crate::render_pass::{FramebufferKey, MAX_COLOR_ATTACHMENTS, RenderPassKey};
use crate::resources::{
    ImageArraySlot, TextureArraySlot, VulkanCounterEvent, VulkanImageArray, VulkanTextureArray,
};
use crate::texture::ImageLayoutCell;
use crate::{VulkanProgram, VulkanSampler, VulkanTexture};

/// Maximum uniform buffer range clamped for Vulkan `maxUniformBufferRange`
/// compatibility (64 KiB is the Vulkan 1.0/1.2 minimum guaranteed limit on NVIDIA).
const MAX_UBO_RANGE: u64 = 65_536;

/// Pipelines remembered by content fingerprint before the front cache restarts.
const MAX_FRONT_PSOS: usize = 8192;

/// Distinguishes the second descriptor set kept for the same bindless contents
/// (see the Intel same-handle rebind workaround in `bind_descriptor_sets`).
const ALT_SET_SALT: u64 = 0xA5A5_3C3C_5A5A_C3C3;

/// Most descriptors a single push can hold without spilling to the heap.
const MAX_STACK_WRITES: usize = 32;

/// `v`'s bits, zero-extended for hashing.
#[inline]
fn raw_bits(v: i32) -> u64 {
    u64::from(u32::from_ne_bytes(v.to_ne_bytes()))
}

/// Whether the vertex shader described by `input_mask` reads location `loc`.
#[inline]
const fn reads_input(input_mask: u64, loc: usize) -> bool {
    loc >= 64 || input_mask & (1u64 << loc) != 0
}

/// One bound color or depth-stencil attachment snapshot.
#[derive(Clone)]
struct BoundAttachment {
    image: vk::Image,
    view: vk::ImageView,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    aspect: vk::ImageAspectFlags,
    width: u32,
    height: u32,
    base_level: u32,
    base_layer: u32,
    layers: u32,
    is_3d_image: bool,
    layout: ImageLayoutCell,
}

impl BoundAttachment {
    /// Snapshot `texture`, or `None` if it cannot be rendered to.
    fn from_texture(texture: &VulkanTexture) -> Option<Self> {
        if texture.attachment_view() == vk::ImageView::null() {
            return None;
        }
        Some(Self {
            image: texture.image(),
            view: texture.attachment_view(),
            format: texture.vk_format(),
            samples: texture.samples(),
            aspect: texture.aspect(),
            width: texture.width(),
            height: texture.height(),
            base_level: texture.base_level(),
            base_layer: texture.base_layer(),
            layers: texture.attachment_layers(),
            is_3d_image: texture.is_3d_image(),
            layout: texture.layout_cell().clone(),
        })
    }

    /// Whether [`Self::from_texture`] would return this same attachment again.
    fn is_texture(&self, texture: &VulkanTexture) -> bool {
        self.view == texture.attachment_view()
            && self.image == texture.image()
            && self.layout.is_same(texture.layout_cell())
            && self.format == texture.vk_format()
            && self.samples == texture.samples()
            && self.aspect == texture.aspect()
            && self.width == texture.width()
            && self.height == texture.height()
            && self.base_level == texture.base_level()
            && self.base_layer == texture.base_layer()
            && self.layers == texture.attachment_layers()
            && self.is_3d_image == texture.is_3d_image()
    }
}

type SeparateTextureArray = (
    u64,
    u64,
    bool,
    Arc<BTreeMap<usize, TextureArraySlot>>,
    Arc<HashMap<vk::Image, u32>>,
);
type SeparateImageArray = (
    u64,
    u64,
    bool,
    Arc<BTreeMap<usize, ImageArraySlot>>,
    Arc<HashMap<vk::Image, u32>>,
);
type WriteRun = (
    u32,
    u32,
    u32,
    vk::DescriptorType,
    u32,
    u8,
    usize,
    usize,
    bool,
);

/// Zero-hash sparse binding table for Vulkan descriptor binding indices
/// (`0..N` stored in a flat array with an active-key list for O(active) `clear`
/// and iteration; keys `>= N` spill into a fallback `HashMap`).
#[derive(Clone)]
struct BindingMap<T, const N: usize = 128> {
    slots: Box<[Option<T>; N]>,
    active: Vec<u32>,
    overflow: HashMap<u32, T>,
}

impl<T, const N: usize> Default for BindingMap<T, N> {
    fn default() -> Self {
        let slots: Box<[Option<T>; N]> = (0..N)
            .map(|_| None)
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("fixed-size binding map slots");
        Self {
            slots,
            active: Vec::new(),
            overflow: HashMap::new(),
        }
    }
}

impl<T, const N: usize> BindingMap<T, N> {
    #[inline]
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn get(&self, key: &u32) -> Option<&T> {
        let idx = *key as usize;
        if idx < N {
            self.slots[idx].as_ref()
        } else {
            self.overflow.get(key)
        }
    }

    #[inline]
    #[cfg(test)]
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn contains_key(&self, key: &u32) -> bool {
        self.get(key).is_some()
    }

    #[inline]
    fn insert(&mut self, key: u32, value: T) {
        let idx = key as usize;
        if idx < N {
            if self.slots[idx].is_none() {
                self.active.push(key);
            }
            self.slots[idx] = Some(value);
        } else {
            self.overflow.insert(key, value);
        }
    }

    #[inline]
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn remove(&mut self, key: &u32) {
        let idx = *key as usize;
        if idx < N {
            if self.slots[idx].take().is_some() {
                if let Some(pos) = self.active.iter().position(|&k| k == *key) {
                    self.active.swap_remove(pos);
                }
            }
        } else {
            self.overflow.remove(key);
        }
    }

    #[inline]
    fn clear(&mut self) {
        for key in self.active.drain(..) {
            self.slots[key as usize] = None;
        }
        if !self.overflow.is_empty() {
            self.overflow.clear();
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.active.is_empty() && self.overflow.is_empty()
    }

    fn keys(&self) -> impl Iterator<Item = u32> + '_ {
        self.active
            .iter()
            .copied()
            .chain(self.overflow.keys().copied())
    }

    fn values(&self) -> impl Iterator<Item = &T> + '_ {
        self.active
            .iter()
            .filter_map(|&k| self.slots[k as usize].as_ref())
            .chain(self.overflow.values())
    }

    fn iter(&self) -> impl Iterator<Item = (u32, &T)> + '_ {
        self.active
            .iter()
            .filter_map(|&k| self.slots[k as usize].as_ref().map(|v| (k, v)))
            .chain(self.overflow.iter().map(|(&k, v)| (k, v)))
    }

    /// Bind `next` at `key` (or unbind it for `None`), returning whether that
    /// changed anything.
    fn replace_if_changed(&mut self, key: u32, next: Option<T>) -> bool
    where
        T: PartialEq,
    {
        if self.get(&key) == next.as_ref() {
            return false;
        }
        match next {
            Some(value) => self.insert(key, value),
            None => self.remove(&key),
        }
        true
    }

    /// Visit every bound value mutably, touching only the active slots.
    fn for_each_mut(&mut self, mut f: impl FnMut(&mut T)) {
        for &k in &self.active {
            if let Some(v) = self.slots[k as usize].as_mut() {
                f(v);
            }
        }
        self.overflow.values_mut().for_each(f);
    }
}

/// A texel-buffer binding and the byte range its `VkBufferView` exposes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct TexelBinding {
    view: vk::BufferView,
    handle: BufferHandle,
    offset: usize,
    /// `0` means the rest of the buffer.
    len: usize,
}

impl TexelBinding {
    /// Length for `BufferRegistry` range marking, where `usize::MAX` is the
    /// whole buffer.
    const fn mark_len(&self) -> usize {
        if self.len == 0 { usize::MAX } else { self.len }
    }
}

/// Texture, image, and bindless array bindings owned independently by each
/// Vulkan pipeline bind point (`GRAPHICS` vs `COMPUTE`) so interleaved compute
/// dispatches never clobber graphics texture caches or Set 2/3 hashes.
#[derive(Clone)]
struct StageTextureBindings {
    /// Sampled-texture bindings keyed by descriptor binding index as `(view, sampler, image)`.
    textures: BindingMap<(vk::ImageView, vk::Sampler, vk::Image), 256>,
    /// Buffer-texture (`UNIFORM_TEXEL_BUFFER`) bindings keyed by binding index.
    texel_buffers: BindingMap<TexelBinding>,
    /// Storage-image (`STORAGE_IMAGE`) bindings keyed by binding index as `(view, image)`.
    images: BindingMap<(vk::ImageView, vk::Image)>,
    /// Buffer-image (`STORAGE_TEXEL_BUFFER`) bindings keyed by binding index.
    image_buffers: BindingMap<TexelBinding>,
    /// Separate-set (`set >= 4`) texture/sampler/texel-buffer arrays keyed by
    /// descriptor set index as `(fingerprint_lo, fingerprint_hi, has_buffers,
    /// sparse_slots, live_images)`.
    separate_texture_arrays: HashMap<u32, SeparateTextureArray>,
    /// Separate-set (`set >= 4`) storage-image/buffer-image arrays keyed by
    /// descriptor set index as `(fingerprint_lo, fingerprint_hi, has_buffers,
    /// sparse_slots, live_images)`.
    separate_image_arrays: HashMap<u32, SeparateImageArray>,
    /// Last `VulkanDevice::live_handles_gen()` at which all inline bindings were verified live.
    validated_live_gen: u64,
    /// Monotonic counter bumped when `texel_buffers`, `image_buffers`, or separate arrays change.
    texel_gen: u64,
    /// Monotonic counter bumped whenever `textures` or `texel_buffers` changes.
    textures_gen: u64,
    /// Monotonic counter bumped whenever `images` or `image_buffers` changes.
    images_gen: u64,
}

impl Default for StageTextureBindings {
    fn default() -> Self {
        Self {
            textures: BindingMap::default(),
            texel_buffers: BindingMap::default(),
            images: BindingMap::default(),
            image_buffers: BindingMap::default(),
            separate_texture_arrays: HashMap::new(),
            separate_image_arrays: HashMap::new(),
            validated_live_gen: 0,
            texel_gen: 1,
            textures_gen: 1,
            images_gen: 1,
        }
    }
}

/// Accumulated draw and compute state on [`VulkanPipeline`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone)]
struct PipelineState {
    /// Monotonic id of the bound program (0 when none bound).
    program_id: u64,
    /// True if any stage in the bound program uses `PhysicalStorageBufferAddresses`.
    program_uses_bda: bool,
    /// True if any stage in the bound program may write through such an address.
    program_writes_bda: bool,
    /// True if any stage in the bound program uses SPIR-V subgroup ops/built-ins.
    program_uses_subgroups: bool,
    /// True if any stage in the bound program selects a viewport. Otherwise only
    /// viewport and scissor 0 are ever used.
    program_uses_viewport_index: bool,
    /// Bindings the bound program can access.
    program_usage: LayoutUsage,
    /// Vertex input locations the bound program reads (see [`reads_input`]).
    vertex_input_mask: u64,
    /// Shader modules of the bound program, by stage.
    modules: Vec<(ShaderStage, vk::ShaderModule)>,
    /// Pre-built multi-set layout from `ShaderInfo`, or `None` for legacy set-0 shaders.
    layout_entry: Option<Arc<PipelineLayoutEntry>>,
    /// Tight per-binding set-0 UBO byte limits extracted from the bound program's SPIR-V.
    ubo_used_sizes: Option<Arc<[u32; MAX_TRACKED_UBO_BINDINGS]>>,
    /// Bound color render targets (`0..=8`), preserving sparse `None` slots.
    colors: Vec<Option<BoundAttachment>>,
    /// Bound depth-stencil target, if any.
    depth_stencil_target: Option<BoundAttachment>,
    /// Graphics-stage texture, image, and bindless array bindings.
    gfx: StageTextureBindings,
    /// Compute-stage texture, image, and bindless array bindings.
    comp: StageTextureBindings,
    /// Uniform-buffer bindings keyed by descriptor binding index.
    uniform_buffers: BindingMap<BufferRange>,
    /// Storage-buffer bindings keyed by descriptor binding index.
    storage_buffers: BindingMap<BufferRange>,
    /// Transform-feedback capture buffers.
    tf_buffers: Vec<BufferRange>,
    /// Whether transform feedback is active (between begin/end).
    tf_active: bool,
    /// Whether `tf_counter_buf` holds saved write offsets from an earlier draw in
    /// the current transform-feedback sequence (resume append instead of resetting to 0).
    tf_has_counter_data: bool,
    /// Vertex attribute descriptors set by the engine.
    vertex_attribs: Vec<VertexAttribDescriptor>,
    /// Vertex buffer bindings set by the engine.
    vertex_buffers: Vec<VertexBufferDescriptor>,
    /// Bound index buffer range + type, if any.
    index_buffer: Option<(BufferRange, IndexType)>,
    /// Fixed-function rasterization state.
    rasterizer: RasterizerState,
    /// Per-color-target blend states (`0..8`).
    blends: [BlendState; MAX_COLOR_ATTACHMENTS],
    /// Dynamic blend constant colour.
    blend_constant: [f32; 4],
    /// Global colour-blend logic-op enable + op.
    logic_op_enable: bool,
    logic_op: vk::LogicOp,
    /// Multisample alpha-to-coverage / alpha-to-one state (`set_multisample_state`).
    alpha_to_coverage_enable: bool,
    alpha_to_one_enable: bool,
    /// Fixed-function depth/stencil test state.
    depth_stencil: DepthStencilState,
    /// Active viewports (empty -> full framebuffer).
    viewports: Vec<vk::Viewport>,
    /// Active scissors (empty -> full framebuffer).
    scissors: Vec<vk::Rect2D>,
    /// Scissor rect used by `clear_render_target_*` (matches C# `ClearScissor`).
    clear_scissor: Option<Rectangle<i32>>,
    /// Primitive topology (`None` -> `TRIANGLE_LIST`).
    topology: Option<vk::PrimitiveTopology>,
    /// Original GAL primitive topology (needed to emulate Vulkan-unsupported
    /// topologies such as `PrimitiveTopology::Quads` via index-buffer expansion).
    raw_topology: Option<PrimitiveTopology>,
    /// Primitive restart enable.
    primitive_restart: bool,
    /// Tessellation patch control points.
    patch_control_points: u32,
    /// Cached verified `(RenderPassKey, vk::Extent2D, ActiveRenderPass)` + device
    /// `live_handles_gen`, avoiding per-draw `live_handles` and `rp_cache` locks.
    cached_fb: Option<(u64, RenderPassKey, vk::Extent2D, ActiveRenderPass)>,
    /// Cached `(textures_gen, images_gen, texel_gen, general_subpass_mask)` so
    /// unchanged texture/image bindings skip feedback-loop attachment checks.
    cached_general_mask: Option<(u64, u64, u64, u16)>,
    /// Cached last graphics `VkPipeline` + `(pso_evict_gen, topology, primitive_restart, vp_count)`
    /// cleared whenever any pipeline-affecting setter modifies state.
    cached_pso: Option<(u64, vk::PrimitiveTopology, bool, u32, vk::Pipeline)>,
    /// Pipelines by fingerprint of all state compiled into them, so switching
    /// between already-compiled pipelines needs no key construction, `pso_cache`
    /// lock, or vertex-binding rebuild. Valid for `pso_front_gen`.
    pso_front: HashMap<(u64, u64), vk::Pipeline, BuildHasherDefault<FastDescKeyHasher>>,
    /// `VulkanDevice::pso_evict_gen()` the `pso_front` entries were stored under.
    pso_front_gen: u64,
    /// Cached vertex-input fingerprint and the `vertex_input_mask` it covers.
    vertex_fingerprint: Option<(u64, (u64, u64))>,
    /// Cached fingerprint of `blends`.
    blend_fingerprint: Option<(u64, u64)>,
    /// Monotonic counter bumped whenever any dynamic graphics state setter mutates
    /// state, enabling `execute_draw` to skip rebuilding & memcmp-ing the 720-byte
    /// `BoundDynamicGraphicsState` on unchanged consecutive draws.
    dyn_state_gen: u64,
    /// Monotonic counter bumped when `uniform_buffers` changes.
    ubo_gen: u64,
    /// Monotonic counter bumped when `storage_buffers` changes.
    ssbo_gen: u64,
    /// Monotonic counter bumped when `vertex_buffers`, `vertex_attribs`, or `index_buffer` changes.
    vb_ib_gen: u64,
}

impl Default for PipelineState {
    fn default() -> Self {
        Self {
            program_id: 0,
            program_uses_bda: false,
            program_writes_bda: false,
            program_uses_subgroups: false,
            program_uses_viewport_index: true,
            program_usage: LayoutUsage::ANY,
            vertex_input_mask: u64::MAX,
            modules: Vec::new(),
            layout_entry: None,
            ubo_used_sizes: None,
            colors: Vec::new(),
            depth_stencil_target: None,
            gfx: StageTextureBindings::default(),
            comp: StageTextureBindings::default(),
            uniform_buffers: BindingMap::default(),
            storage_buffers: BindingMap::default(),
            tf_buffers: Vec::new(),
            tf_active: false,
            tf_has_counter_data: false,
            vertex_attribs: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            rasterizer: RasterizerState::default(),
            blends: [BlendState::default(); MAX_COLOR_ATTACHMENTS],
            blend_constant: [0.0; 4],
            logic_op_enable: false,
            logic_op: vk::LogicOp::COPY,
            alpha_to_coverage_enable: false,
            alpha_to_one_enable: false,
            depth_stencil: DepthStencilState::default(),
            viewports: Vec::new(),
            scissors: Vec::new(),
            clear_scissor: None,
            topology: None,
            raw_topology: None,
            primitive_restart: false,
            patch_control_points: 1,
            cached_fb: None,
            cached_general_mask: None,
            cached_pso: None,
            pso_front: HashMap::default(),
            pso_front_gen: 0,
            vertex_fingerprint: None,
            blend_fingerprint: None,
            dyn_state_gen: 1,
            ubo_gen: 1,
            ssbo_gen: 1,
            vb_ib_gen: 1,
        }
    }
}

impl PipelineState {
    #[inline]
    const fn bindings(&self, is_compute: bool) -> &StageTextureBindings {
        if is_compute { &self.comp } else { &self.gfx }
    }

    #[inline]
    const fn bindings_mut(&mut self, is_compute: bool) -> &mut StageTextureBindings {
        if is_compute {
            &mut self.comp
        } else {
            &mut self.gfx
        }
    }

    /// Sanitize inline texture/image/sampler/buffer-view handles once per
    /// `VulkanDevice::live_handles_gen()` bump so descriptor binding skips
    /// per-draw `live_handles` locking and `HashSet` lookups on 99.99% of draws.
    #[inline]
    fn ensure_live_handles_validated(
        &mut self,
        device: &VulkanDevice,
        cur_gen: u64,
        is_compute: bool,
    ) {
        let tb = self.bindings_mut(is_compute);
        if tb.validated_live_gen == cur_gen {
            return;
        }
        let dummy_view = device.dummy_image_view();
        let dummy_sampler = device.dummy_sampler();
        let dummy_bv = device.dummy_buffer_view();
        let live = device.lock_live_handles();
        tb.textures.for_each_mut(|(v, s, img)| {
            if *v != vk::ImageView::null() && *v != dummy_view && !live.is_image_view_live(*v) {
                *v = vk::ImageView::null();
                *img = vk::Image::null();
            }
            if *s != vk::Sampler::null() && *s != dummy_sampler {
                *s = live.sampler_or_dummy(*s);
            }
        });
        tb.images.for_each_mut(|(v, img)| {
            if *v != vk::ImageView::null() && *v != dummy_view && !live.is_image_view_live(*v) {
                *v = vk::ImageView::null();
                *img = vk::Image::null();
            }
        });
        let check_texel = |t: &mut TexelBinding| {
            if t.view != vk::BufferView::null() && t.view != dummy_bv {
                t.view = live.buffer_view_or_dummy(t.view);
            }
        };
        tb.texel_buffers.for_each_mut(check_texel);
        tb.image_buffers.for_each_mut(check_texel);
        drop(live);
        tb.validated_live_gen = cur_gen;
    }

    /// Fingerprint of the vertex attributes the shader reads and the layout of
    /// the vertex buffers they come from.
    fn vertex_input_fingerprint(&mut self) -> (u64, u64) {
        let input_mask = self.vertex_input_mask;
        if let Some((mask, fingerprint)) = self.vertex_fingerprint {
            if mask == input_mask {
                return fingerprint;
            }
        }
        let mut hasher = SetContentHasher::new(1);
        let mut buffers_read = 0u64;
        for (loc, attrib) in self.vertex_attribs.iter().enumerate() {
            if !reads_input(input_mask, loc) {
                continue;
            }
            hasher.mix(((loc as u64) << 32) | raw_bits(attrib.buffer_index));
            hasher.mix(
                ((attrib.format as u64) << 33)
                    | (u64::from(attrib.is_zero) << 32)
                    | raw_bits(attrib.offset),
            );
            if !attrib.is_zero {
                if let Ok(index @ 0..=63) = u32::try_from(attrib.buffer_index) {
                    buffers_read |= 1u64 << index;
                }
            }
        }
        for (i, vb) in self.vertex_buffers.iter().enumerate().take(64) {
            if buffers_read & (1u64 << i) != 0 {
                hasher.mix(((i as u64) << 1) | u64::from(vb.buffer.handle == BufferHandle::NULL));
                hasher.mix((raw_bits(vb.stride) << 32) | raw_bits(vb.divisor));
            }
        }
        let fingerprint = hasher.finish();
        self.vertex_fingerprint = Some((input_mask, fingerprint));
        fingerprint
    }

    /// Fingerprint of the per-target blend state (dynamic constants excluded).
    fn blend_state_fingerprint(&mut self) -> (u64, u64) {
        if let Some(fingerprint) = self.blend_fingerprint {
            return fingerprint;
        }
        let mut hasher = SetContentHasher::new(2);
        for blend in &self.blends {
            let write_mask = u64::from(blend.write_mask.as_raw());
            if blend.enable && write_mask != 0 {
                hasher.mix((write_mask << 1) | 1);
                for (a, b) in [
                    (blend.src_color.as_raw(), blend.dst_color.as_raw()),
                    (blend.src_alpha.as_raw(), blend.dst_alpha.as_raw()),
                    (blend.color_op.as_raw(), blend.alpha_op.as_raw()),
                ] {
                    hasher.mix((raw_bits(a) << 32) | raw_bits(b));
                }
            } else {
                hasher.mix(write_mask << 1);
            }
        }
        let fingerprint = hasher.finish();
        self.blend_fingerprint = Some(fingerprint);
        fingerprint
    }

    /// Fingerprint of everything compiled into the graphics pipeline, assuming
    /// `VK_EXT_extended_dynamic_state` 1 and 2 supply the rest dynamically.
    fn pso_fingerprint(
        &mut self,
        rp_key: &RenderPassKey,
        layout: vk::PipelineLayout,
        topology_class: vk::PrimitiveTopology,
        viewport_count: u32,
    ) -> (u64, u64) {
        let vertex = self.vertex_input_fingerprint();
        let blend = self.blend_state_fingerprint();
        let mut hasher = SetContentHasher::new(3);
        hasher.mix(self.program_id);
        hasher.mix(layout.as_raw());
        for format in rp_key.color_formats {
            hasher.mix(raw_bits(format.as_raw()));
        }
        hasher.mix((u64::from(rp_key.color_count) << 32) | u64::from(rp_key.samples.as_raw()));
        hasher.mix(raw_bits(rp_key.depth_stencil_format.as_raw()));
        hasher.mix((u64::from(viewport_count) << 32) | raw_bits(topology_class.as_raw()));
        hasher.mix(
            (u64::from(self.patch_control_points) << 32)
                | u64::from(self.rasterizer.line_width.to_bits()),
        );
        let flags = [
            self.rasterizer.discard,
            self.rasterizer.depth_clamp,
            self.rasterizer.negative_one_to_one,
            self.logic_op_enable,
            self.alpha_to_coverage_enable,
            self.alpha_to_one_enable,
        ]
        .into_iter()
        .fold(0u64, |bits, flag| (bits << 1) | u64::from(flag));
        hasher.mix(
            (flags << 40)
                | (raw_bits(self.rasterizer.polygon_mode.as_raw()) << 8)
                | raw_bits(self.logic_op.as_raw()),
        );
        for part in [vertex.0, vertex.1, blend.0, blend.1] {
            hasher.mix(part);
        }
        hasher.finish()
    }

    /// Look up an already-compiled pipeline by fingerprint, discarding the front
    /// cache first if pipelines were evicted since it was filled.
    fn front_pso(&mut self, evict_gen: u64, fingerprint: (u64, u64)) -> Option<vk::Pipeline> {
        if self.pso_front_gen != evict_gen || self.pso_front.len() >= MAX_FRONT_PSOS {
            self.pso_front.clear();
            self.pso_front_gen = evict_gen;
        }
        self.pso_front.get(&fingerprint).copied()
    }

    /// Compute the bitmask of bound render targets whose `vk::Image` is
    /// simultaneously bound as a sampled texture or storage image (requiring
    /// `GENERAL` layout during subpass 0 instead of `*_ATTACHMENT_OPTIMAL`).
    #[inline]
    fn general_subpass_mask(&mut self) -> u16 {
        let key = (
            self.gfx.textures_gen,
            self.gfx.images_gen,
            self.gfx.texel_gen,
        );
        if let Some((tg, ig, xg, mask)) = self.cached_general_mask {
            if (tg, ig, xg) == key {
                return mask;
            }
        }
        // Exact feedback-loop check across both inline bindings and bindless
        // separate descriptor arrays (O(1) HashMap lookup per attachment):
        // preserves hardware CCS_E/HiZ/DCC compression on all non-aliased RTs!
        let is_img_aliased = |img: vk::Image| -> bool {
            self.gfx.textures.values().any(|&(_, _, t)| t == img)
                || self.gfx.images.values().any(|&(_, i)| i == img)
                || self
                    .gfx
                    .separate_texture_arrays
                    .values()
                    .any(|(_, _, _, _, live_imgs)| live_imgs.contains_key(&img))
                || self
                    .gfx
                    .separate_image_arrays
                    .values()
                    .any(|(_, _, _, _, live_imgs)| live_imgs.contains_key(&img))
        };
        let mut mask = 0u16;
        let color_count = self.colors.len().min(MAX_COLOR_ATTACHMENTS);
        for (i, slot) in self.colors.iter().take(color_count).enumerate() {
            let Some(att) = slot else {
                continue;
            };
            if att.image != vk::Image::null() && is_img_aliased(att.image) {
                mask |= 1u16 << i;
            }
        }
        if let Some(ds) = &self.depth_stencil_target {
            if ds.image != vk::Image::null() && is_img_aliased(ds.image) {
                mask |= 1u16 << 8;
            }
        }
        self.cached_general_mask = Some((key.0, key.1, key.2, mask));
        mask
    }

    /// Compute `(RenderPassKey, partial FramebufferKey, extent, layers)` from
    /// currently bound color + depth-stencil attachments, or `None` if nothing
    /// live is bound (or any bound color attachment has been retired/destroyed).
    fn framebuffer_spec(
        &self,
        device: &VulkanDevice,
        general_subpass_mask: u16,
    ) -> Option<(RenderPassKey, FramebufferKey, vk::Extent2D, u32)> {
        if self.colors.is_empty() && self.depth_stencil_target.is_none() {
            return None;
        }
        let live = device.lock_live_handles();
        let mut color_formats = [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS];
        let mut views = [vk::ImageView::null(); MAX_COLOR_ATTACHMENTS + 1];
        let mut view_count = 0usize;
        let mut width = u32::MAX;
        let mut height = u32::MAX;
        let mut layers = u32::MAX;
        let mut samples = vk::SampleCountFlags::TYPE_1;
        let mut samples_set = false;

        let color_count = self.colors.len().min(MAX_COLOR_ATTACHMENTS);
        for (i, slot) in self.colors.iter().take(color_count).enumerate() {
            let Some(att) = slot else {
                continue;
            };
            if !live.is_image_view_live(att.view) {
                return None;
            }
            color_formats[i] = att.format;
            views[view_count] = att.view;
            view_count += 1;
            width = width.min(att.width);
            height = height.min(att.height);
            layers = layers.min(att.layers);
            if !samples_set {
                samples = att.samples;
                samples_set = true;
            }
        }

        let depth_stencil_format = self
            .depth_stencil_target
            .as_ref()
            .filter(|ds| live.is_image_view_live(ds.view))
            .map_or(vk::Format::UNDEFINED, |ds| {
                views[view_count] = ds.view;
                view_count += 1;
                width = width.min(ds.width);
                height = height.min(ds.height);
                layers = layers.min(ds.layers);
                if !samples_set {
                    samples = ds.samples;
                }
                ds.format
            });
        drop(live);

        if view_count == 0 {
            return None;
        }

        let width = if width == u32::MAX { 1 } else { width.max(1) };
        let height = if height == u32::MAX { 1 } else { height.max(1) };
        let layers = if layers == u32::MAX { 1 } else { layers.max(1) };

        let rp_key = RenderPassKey {
            color_formats,
            color_count: u8::try_from(color_count).unwrap_or(0),
            depth_stencil_format,
            samples,
            clear_mask: 0,
            general_subpass_mask,
        };
        let fb_key = FramebufferKey {
            render_pass: vk::RenderPass::null(),
            views,
            view_count: u8::try_from(view_count).unwrap_or(0),
            width,
            height,
            layers,
        };
        Some((rp_key, fb_key, vk::Extent2D { width, height }, layers))
    }

    /// Compute a clamped `vk::ClearRect` for `vkCmdClearAttachments`, or `None`
    /// if the clamped region or layer range is empty.
    fn clear_rect(
        &self,
        extent: vk::Extent2D,
        fb_layers: u32,
        layer: i32,
        layer_count: i32,
    ) -> Option<vk::ClearRect> {
        let base_layer = u32::try_from(layer).unwrap_or(0);
        if base_layer >= fb_layers {
            return None;
        }
        let max_layers = fb_layers - base_layer;
        let count = u32::try_from(layer_count)
            .unwrap_or(1)
            .max(1)
            .min(max_layers);

        let (x, y, w, h) = if let Some(sc) = self.clear_scissor {
            let x0 = sc.x.max(0);
            let y0 = sc.y.max(0);
            let x1 =
                sc.x.saturating_add(sc.width)
                    .min(i32::try_from(extent.width).unwrap_or(i32::MAX));
            let y1 =
                sc.y.saturating_add(sc.height)
                    .min(i32::try_from(extent.height).unwrap_or(i32::MAX));
            if x1 <= x0 || y1 <= y0 {
                return None;
            }
            (
                x0,
                y0,
                u32::try_from(x1 - x0).unwrap_or(0),
                u32::try_from(y1 - y0).unwrap_or(0),
            )
        } else {
            (0, 0, extent.width, extent.height)
        };
        if w == 0 || h == 0 {
            return None;
        }
        Some(vk::ClearRect {
            rect: vk::Rect2D {
                offset: vk::Offset2D { x, y },
                extent: vk::Extent2D {
                    width: w,
                    height: h,
                },
            },
            base_array_layer: base_layer,
            layer_count: count,
        })
    }
}

/// Which draw command variant to emit once pipeline + descriptors + vertex
/// buffers are bound inside the active render pass.
#[derive(Debug)]
enum DrawKind {
    Direct {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    Indexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    Indirect {
        buffer: BufferRange,
    },
    IndexedIndirect {
        buffer: BufferRange,
    },
    IndirectCount {
        buffer: BufferRange,
        count_buffer: BufferRange,
        max_draw_count: u32,
        stride: u32,
    },
    IndexedIndirectCount {
        buffer: BufferRange,
        count_buffer: BufferRange,
        max_draw_count: u32,
        stride: u32,
    },
}

/// Resolved buffer handle + byte size for a binding (pre-fetched outside the
/// recorder lock so `BufferRegistry` and `CommandRecorder` locks never nest).
#[derive(Default)]
#[allow(clippy::struct_excessive_bools)]
struct ResolvedBindings {
    ubos: BindingMap<(vk::Buffer, u64, u64)>,
    ssbos: BindingMap<(vk::Buffer, u64, u64)>,
    /// Bound vertex buffers (`(binding_slot, vk::Buffer, offset)`).
    vertex_buffers: Vec<(u32, vk::Buffer, u64)>,
    /// Index buffer (`(vk::Buffer, offset, vk::IndexType)`), if indexed draw.
    index_buffer: Option<(vk::Buffer, u64, vk::IndexType)>,
    /// Indirect command buffer (`(vk::Buffer, offset)`), if indirect draw.
    indirect_buffer: Option<(vk::Buffer, u64)>,
    /// Parameter count buffer (`(vk::Buffer, offset)`), if indirect-count draw.
    count_buffer: Option<(vk::Buffer, u64)>,
    /// Transform-feedback buffers (`(vk::Buffer, offset, size)`).
    tf_buffers: Vec<(vk::Buffer, u64, u64)>,
    /// Reusable vertex-binding / vertex-attribute keys populated on PSO misses.
    vb_bindings: Vec<VertexBindingKey>,
    attrib_keys: Vec<VertexAttribKey>,
    /// Split per-group referenced/written buffer ranges so unchanged groups
    /// (e.g. VBs/IB/SSBOs when only a UBO offset changes) survive intact across draws.
    ubo_used: Vec<(BufferHandle, usize, usize)>,
    ssbo_used: Vec<(BufferHandle, usize, usize)>,
    ssbo_written: Vec<(BufferHandle, usize, usize)>,
    texel_used: Vec<(BufferHandle, usize, usize)>,
    texel_written: Vec<(BufferHandle, usize, usize)>,
    vb_ib_used: Vec<(BufferHandle, usize, usize)>,
    extra_used: Vec<(BufferHandle, usize, usize)>,
    extra_written: Vec<(BufferHandle, usize, usize)>,
    /// Per-submission cache invalidation stamp (`sub_id`, `buf_resolve_gen`).
    cached_sub_id: u64,
    cached_buf_resolve_gen: u64,
    /// Per-binding resolved UBO cache (`(range, bucket_gen, (buf, off, len))`).
    cached_ubos: BindingMap<CachedUboEntry>,
    /// Per-binding resolved SSBO cache (`(range, bucket_gen, (buf, off, len), mark_len)`).
    cached_ssbos: BindingMap<CachedSsboEntry>,
    /// Per-slot resolved VB cache (`(range, bucket_gen, buf, off, eff_len)`).
    cached_vbs: Vec<Option<CachedVbEntry>>,
    /// Cached resolved index buffer (`(range, idx_ty, bucket_gen, buf, off, eff_len)`).
    cached_ib: Option<CachedIbEntry>,
    /// Shared submission/mirror-epoch stamp for split-group fast-skip.
    fast_sub_id: u64,
    fast_buf_resolve_gen: u64,
    fast_mirror_epoch: u64,
    /// Per-group fast-skip validity & generation stamps.
    ubo_valid: bool,
    fast_ubo_gen: u64,
    fast_ubo_mirror_gen: u64,
    fast_ubo_program_id: u64,
    ssbo_valid: bool,
    fast_ssbo_gen: u64,
    fast_ssbo_mirror_gen: u64,
    /// `LayoutUsage::storage_buffers` the SSBO group was resolved for.
    fast_ssbo_usage: u128,
    /// Mirror-bucket `(mask, generation_sum)` of the SSBO group's buffers.
    ssbo_buckets: (u64, u64),
    texel_valid: bool,
    fast_texel_gen: u64,
    fast_texel_mirror_gen: u64,
    fast_texel_is_compute: bool,
    /// `LayoutUsage::{texel_buffers, sets}` the texel group was resolved for.
    fast_texel_usage: (u128, u64),
    /// Mirror-bucket `(mask, generation_sum)` of the texel group's buffers.
    texel_buckets: (u64, u64),
    vb_ib_valid: bool,
    fast_vb_ib_gen: u64,
    fast_vb_ib_mirror_gen: u64,
    fast_vb_ib_is_indexed: bool,
    /// `vertex_input_mask` the vertex/index group was resolved for.
    fast_vb_ib_inputs: u64,
    /// Mirror-bucket `(mask, generation_sum)` of the vertex/index buffers.
    vb_ib_buckets: (u64, u64),
    /// Whether a vertex buffer the shader reads no longer exists, so its
    /// attributes must be redirected to the zero buffer in the pipeline itself.
    vb_unresolved: bool,
    /// Monotonic counters bumped when `ubos` / `ssbos` are actually re-populated,
    /// enabling Set 0 and Set 1 descriptor-key hash caching independently.
    ubo_resolved_gen: u64,
    ssbo_resolved_gen: u64,
}

impl ResolvedBindings {
    const fn invalidate_groups(&mut self) {
        self.ubo_valid = false;
        self.ssbo_valid = false;
        self.texel_valid = false;
        self.vb_ib_valid = false;
    }

    fn mark_all_used(&self, buffers: &BufferRegistry, sub_id: u64, retired: u64) {
        for ranges in [
            &self.ubo_used,
            &self.ssbo_used,
            &self.texel_used,
            &self.vb_ib_used,
            &self.extra_used,
        ] {
            if !ranges.is_empty() {
                buffers.mark_ranges_used(ranges, sub_id, retired);
            }
        }
        for ranges in [&self.ssbo_written, &self.texel_written, &self.extra_written] {
            if !ranges.is_empty() {
                buffers.mark_gpu_written_ranges(ranges, sub_id, retired);
            }
        }
    }
}

type CachedUboEntry = (BufferRange, u64, u64, (vk::Buffer, u64, u64));
type CachedSsboEntry = (BufferRange, u64, (vk::Buffer, u64, u64), usize);
type CachedVbEntry = (BufferRange, u64, vk::Buffer, u64, usize);
type CachedIbEntry = (BufferRange, IndexType, u64, vk::Buffer, u64, usize);
type QuadCacheKey = (u64, usize, usize, u8, u64);
type IndexedQuadBuffer = (
    vk::Buffer,
    u64,
    u32,
    Option<(crate::memory::Allocation, u64)>,
);

type DescSetKey = (vk::DescriptorSetLayout, u64, u64);
type CachedSet01Key = (vk::DescriptorSetLayout, u64, DescSetKey);
type CachedSet2Key = (vk::DescriptorSetLayout, u64, u64, DescSetKey);
type CachedSet3Key = (vk::DescriptorSetLayout, u64, u64, u64, DescSetKey);

/// Reusable descriptor-write backing buffers owned by [`DrawScratch`] to avoid
/// per-draw heap allocations on inline/extra descriptor set misses.
#[derive(Default)]
struct DescriptorWriteScratch {
    required_counts: Vec<(vk::DescriptorType, u32)>,
    buf_infos: Vec<vk::DescriptorBufferInfo>,
    img_infos: Vec<vk::DescriptorImageInfo>,
    texel_views: Vec<vk::BufferView>,
    write_runs: Vec<WriteRun>,
    last_set0: Option<CachedSet01Key>,
    last_set1: Option<CachedSet01Key>,
    last_set2: Option<CachedSet2Key>,
    last_set3: Option<CachedSet3Key>,
    last_set2_comp: Option<CachedSet2Key>,
    last_set3_comp: Option<CachedSet3Key>,
}

/// Reusable per-draw / per-dispatch working buffers owned by [`VulkanPipeline`].
#[derive(Default)]
struct DrawScratch {
    resolved: ResolvedBindings,
    desc: DescriptorWriteScratch,
    quad_raw_scratch: Vec<u8>,
    /// Accesses of the compute dispatch being recorded.
    compute_accesses: ComputeAccesses,
}

/// Fast 128-bit content hasher (two independent 64-bit accumulators) used to
/// cache inline descriptor sets `0..3` within an active command buffer.
struct SetContentHasher {
    h1: u64,
    h2: u64,
}

impl SetContentHasher {
    #[inline]
    const fn new(set_idx: usize) -> Self {
        let seed = (set_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self {
            h1: 0xCBF2_9CE4_8422_2325 ^ seed,
            h2: 0x243F_6A88_85A3_08D3 ^ seed.rotate_left(31),
        }
    }

    #[inline]
    const fn mix(&mut self, v: u64) {
        self.h1 = (self.h1 ^ v).wrapping_mul(0x1000_0000_01B3);
        self.h1 ^= self.h1 >> 32;
        self.h2 = (self.h2 ^ v.rotate_left(17)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.h2 ^= self.h2 >> 29;
    }

    #[inline]
    const fn finish(self) -> (u64, u64) {
        (self.h1, self.h2)
    }
}

/// Component interpretation for masked color clear fragment shader selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ClearComponentKind {
    Float,
    Sint,
    Uint,
}

/// Classify a `VkFormat` into float/normalized, signed-integer, or unsigned-integer
/// so masked color clears match the render target's component type.
const fn vk_format_component_kind(format: vk::Format) -> ClearComponentKind {
    match format {
        vk::Format::R8_SINT
        | vk::Format::R8G8_SINT
        | vk::Format::R8G8B8_SINT
        | vk::Format::B8G8R8_SINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::B8G8R8A8_SINT
        | vk::Format::A8B8G8R8_SINT_PACK32
        | vk::Format::A2R10G10B10_SINT_PACK32
        | vk::Format::A2B10G10R10_SINT_PACK32
        | vk::Format::R16_SINT
        | vk::Format::R16G16_SINT
        | vk::Format::R16G16B16_SINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32_SINT
        | vk::Format::R32G32_SINT
        | vk::Format::R32G32B32_SINT
        | vk::Format::R32G32B32A32_SINT => ClearComponentKind::Sint,
        vk::Format::R8_UINT
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8B8_UINT
        | vk::Format::B8G8R8_UINT
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::B8G8R8A8_UINT
        | vk::Format::A8B8G8R8_UINT_PACK32
        | vk::Format::A2R10G10B10_UINT_PACK32
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::R16_UINT
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16B16_UINT
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R32_UINT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32B32_UINT
        | vk::Format::R32G32B32A32_UINT => ClearComponentKind::Uint,
        _ => ClearComponentKind::Float,
    }
}

/// Lazily initialized helper shader modules, layout, and cached pipelines for
/// masked color clears (`component_mask != 0xF`) and partial-bitmask stencil
/// clears (`stencil_mask != 0 && stencil_mask != 0xFF`).
///
/// Mirrors C# `HelperShader.Clear` (Vulkan `vkCmdClearAttachments` ignores
/// pipeline color/stencil write masks).
#[derive(Default)]
struct MaskedClearCache {
    initialized: bool,
    layout: vk::PipelineLayout,
    color_vert: vk::ShaderModule,
    depth_vert: vk::ShaderModule,
    frag_float: vk::ShaderModule,
    frag_sint: vk::ShaderModule,
    frag_uint: vk::ShaderModule,
    /// `(render_pass, component_mask, kind, samples)` -> `VkPipeline`.
    color_pipelines: HashMap<
        (
            vk::RenderPass,
            u32,
            ClearComponentKind,
            vk::SampleCountFlags,
        ),
        vk::Pipeline,
    >,
    /// `(render_pass, depth_write, stencil_test, samples)` -> `VkPipeline`.
    ds_pipelines: HashMap<(vk::RenderPass, bool, bool, vk::SampleCountFlags), vk::Pipeline>,
}

impl MaskedClearCache {
    fn ensure_init(&mut self, device: &VulkanDevice) -> Result<(), VulkanError> {
        if self.initialized {
            return Ok(());
        }
        let pc_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(16)];
        let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_range);
        // SAFETY: valid push-constant pipeline layout; destroyed in `destroy`.
        self.layout = unsafe { device.device().create_pipeline_layout(&layout_info, None)? };
        self.color_vert = device.create_shader_module(crate::shaders::CLEAR_COLOR_VERT_SPV)?;
        self.depth_vert = device.create_shader_module(crate::shaders::CLEAR_DEPTH_VERT_SPV)?;
        self.frag_float =
            device.create_shader_module(crate::shaders::CLEAR_COLOR_FLOAT_FRAG_SPV)?;
        self.frag_sint = device.create_shader_module(crate::shaders::CLEAR_COLOR_SINT_FRAG_SPV)?;
        self.frag_uint = device.create_shader_module(crate::shaders::CLEAR_COLOR_UINT_FRAG_SPV)?;
        self.initialized = true;
        Ok(())
    }

    fn get_or_create_color(
        &mut self,
        device: &VulkanDevice,
        render_pass: vk::RenderPass,
        component_mask: u32,
        format: vk::Format,
        samples: vk::SampleCountFlags,
    ) -> Result<(vk::PipelineLayout, vk::Pipeline), VulkanError> {
        self.ensure_init(device)?;
        let kind = vk_format_component_kind(format);
        let key = (render_pass, component_mask & 0xf, kind, samples);
        if let Some(&pipe) = self.color_pipelines.get(&key) {
            return Ok((self.layout, pipe));
        }
        let frag = match kind {
            ClearComponentKind::Float => self.frag_float,
            ClearComponentKind::Sint => self.frag_sint,
            ClearComponentKind::Uint => self.frag_uint,
        };
        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.color_vert)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(entry),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let multisample =
            vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
        let blend_att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::from_raw(component_mask & 0xf))];
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic_state)
            .layout(self.layout)
            .render_pass(render_pass)
            .subpass(0)];
        // SAFETY: all handles are live; pipeline is cached and destroyed on drop.
        let pipe = unsafe {
            device
                .device()
                .create_graphics_pipelines(device.pipeline_cache_handle(), &info, None)
        }
        .map_err(|(_, e)| VulkanError::Vk(e))?[0];
        self.color_pipelines.insert(key, pipe);
        Ok((self.layout, pipe))
    }

    fn get_or_create_depth_stencil(
        &mut self,
        device: &VulkanDevice,
        render_pass: vk::RenderPass,
        depth_write: bool,
        stencil_test: bool,
        samples: vk::SampleCountFlags,
    ) -> Result<(vk::PipelineLayout, vk::Pipeline), VulkanError> {
        self.ensure_init(device)?;
        let key = (render_pass, depth_write, stencil_test, samples);
        if let Some(&pipe) = self.ds_pipelines.get(&key) {
            return Ok((self.layout, pipe));
        }
        let entry = c"main";
        let stages = [vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(self.depth_vert)
            .name(entry)];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let multisample =
            vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
        let stencil_op = vk::StencilOpState::default()
            .fail_op(vk::StencilOp::REPLACE)
            .pass_op(vk::StencilOp::REPLACE)
            .depth_fail_op(vk::StencilOp::REPLACE)
            .compare_op(vk::CompareOp::ALWAYS)
            .compare_mask(0xff)
            .write_mask(0xff)
            .reference(0);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth_write)
            .depth_write_enable(depth_write)
            .depth_compare_op(vk::CompareOp::ALWAYS)
            .stencil_test_enable(stencil_test)
            .front(stencil_op)
            .back(stencil_op);
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default();
        let dyn_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::STENCIL_WRITE_MASK,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic_state)
            .layout(self.layout)
            .render_pass(render_pass)
            .subpass(0)];
        // SAFETY: all handles are live; pipeline is cached and destroyed on drop.
        let pipe = unsafe {
            device
                .device()
                .create_graphics_pipelines(device.pipeline_cache_handle(), &info, None)
        }
        .map_err(|(_, e)| VulkanError::Vk(e))?[0];
        self.ds_pipelines.insert(key, pipe);
        Ok((self.layout, pipe))
    }

    fn destroy(&mut self, device: &VulkanDevice) {
        if !self.initialized {
            return;
        }
        let _ = device.flush_and_wait();
        let dev = device.device();
        // SAFETY: device is idle after `flush_and_wait`; all handles belong to `self`.
        unsafe {
            for (_, pipe) in self.color_pipelines.drain() {
                dev.destroy_pipeline(pipe, None);
            }
            for (_, pipe) in self.ds_pipelines.drain() {
                dev.destroy_pipeline(pipe, None);
            }
            dev.destroy_pipeline_layout(self.layout, None);
            dev.destroy_shader_module(self.color_vert, None);
            dev.destroy_shader_module(self.depth_vert, None);
            dev.destroy_shader_module(self.frag_float, None);
            dev.destroy_shader_module(self.frag_sint, None);
            dev.destroy_shader_module(self.frag_uint, None);
        }
        self.initialized = false;
    }
}

/// Persistent 4 MiB ring + static-conversion cache for indexed `Quads` ->
/// `TriangleList` index buffer expansion (eliminates per-draw `vkCreateBuffer`,
/// `vkDestroyBuffer`, and repeated CPU index conversion).
struct QuadIndexRing {
    buffer: vk::Buffer,
    allocation: Option<crate::memory::Allocation>,
    capacity: usize,
    cursor: usize,
    /// `(handle_raw, byte_offset, byte_len, idx_ty_discrim, write_gen) -> (ring_offset, out_indices)`
    cache: HashMap<QuadCacheKey, (u64, u32)>,
}

/// Number of reduced multi-slot occlusion predicate ring slots appended after
/// the permanent `0u32` slot in `cond_pred_buf` (`16,384` slots = 64 KiB,
/// holding 140+ frames of multi-draw occlusion queries before wraparound).
const COND_PRED_REDUCE_RING_SLOTS: u32 = 16_384;

/// Persistent Vulkan compute helper reducing up to 4 occlusion-query slot ranges
/// inside `cond_pred_buf` into a single `u32` predicate slot on GPU.
struct CondPredReducer {
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    shader_module: vk::ShaderModule,
    pipeline: vk::Pipeline,
    ring_cursor: std::sync::atomic::AtomicU32,
}

impl CondPredReducer {
    fn new(device: &VulkanDevice, pred_buf: vk::Buffer) -> Result<Self, VulkanError> {
        let dev = device.device();
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        // SAFETY: valid layout create info; destroyed in `Self::destroy`.
        let set_layout = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                None,
            )
        }?;
        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(36)];
        let set_layouts = [set_layout];
        // SAFETY: `set_layout` is live; layout destroyed in `Self::destroy`.
        let pipeline_layout = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push_range),
                None,
            )
        }?;
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)];
        // SAFETY: valid pool create info; destroyed in `Self::destroy`.
        let desc_pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }?;
        // SAFETY: `desc_pool` and `set_layout` are live.
        let desc_set = unsafe {
            dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&set_layouts),
            )
        }?[0];
        let buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(pred_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&buf_info)];
        // SAFETY: `desc_set` and `pred_buf` are live (`pred_buf` has STORAGE_BUFFER usage).
        unsafe { dev.update_descriptor_sets(&write, &[]) };

        let shader_module =
            device.create_shader_module(crate::shaders::COND_PRED_REDUCE_COMP_SPV)?;
        let cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(shader_module)
                    .name(c"main"),
            )
            .layout(pipeline_layout)];
        // SAFETY: module and layout are live; pipeline destroyed in `Self::destroy`.
        let pipeline =
            unsafe { dev.create_compute_pipelines(device.pipeline_cache_handle(), &cp_info, None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];

        Ok(Self {
            set_layout,
            pipeline_layout,
            desc_pool,
            desc_set,
            shader_module,
            pipeline,
            ring_cursor: std::sync::atomic::AtomicU32::new(0),
        })
    }

    fn next_dst_slot(&self) -> u32 {
        let idx = self
            .ring_cursor
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            % COND_PRED_REDUCE_RING_SLOTS;
        crate::queries::QUERY_POOL_SLOTS + 1 + idx
    }

    fn destroy(&self, device: &VulkanDevice) {
        let dev = device.device();
        // SAFETY: caller has flushed and waited on device before teardown.
        unsafe {
            dev.destroy_pipeline(self.pipeline, None);
            dev.destroy_shader_module(self.shader_module, None);
            dev.destroy_descriptor_pool(self.desc_pool, None);
            dev.destroy_pipeline_layout(self.pipeline_layout, None);
            dev.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// The GAL command pipeline backed by Vulkan.
pub struct VulkanPipeline {
    device: Arc<VulkanDevice>,
    buffers: Arc<BufferRegistry>,
    state: parking_lot::Mutex<PipelineState>,
    /// Hardware counters: each rasterizing draw is bracketed with batched
    /// multi-slot counter queries and folded on report or pool wraparound.
    counters: VulkanCounters,
    /// Cached repeating `u32` quad-to-triangle index buffer (`(max_quads, handle)`)
    /// for emulating non-indexed `PrimitiveTopology::Quads` draws on Vulkan.
    quad_ib: Mutex<Option<(u32, BufferHandle)>>,
    /// Persistent ring buffer + cache for indexed `PrimitiveTopology::Quads` draws.
    indexed_quad_ring: Mutex<Option<QuadIndexRing>>,
    /// Cached helper pipelines for component-masked color & partial-stencil clears.
    masked_clear: Mutex<MaskedClearCache>,
    /// Persistent 4-slot transform-feedback counter buffer (`64` bytes, 16-byte stride)
    /// so consecutive draws while transform feedback is active append instead of
    /// overwriting offset 0.
    tf_counter_buf: Option<(vk::Buffer, crate::memory::Allocation)>,
    /// Persistent 1:1 occlusion shadow predicate buffer (`(QUERY_POOL_SLOTS + 1 + 4096)`
    /// `u32` slots = `278,532` bytes) used by `VK_EXT_conditional_rendering` so
    /// single- and multi-draw occlusion queries execute on GPU with zero CPU stalls.
    cond_pred_buf: Option<(vk::Buffer, crate::memory::Allocation)>,
    /// GPU compute reducer for multi-slot occlusion conditional rendering.
    cond_pred_reducer: Option<CondPredReducer>,
    /// Reusable draw/dispatch binding and descriptor-write scratch buffers.
    scratch: parking_lot::Mutex<DrawScratch>,
}

impl Drop for VulkanPipeline {
    fn drop(&mut self) {
        if let Ok(mut cache) = self.masked_clear.lock() {
            cache.destroy(&self.device);
        }
        if let Some((buf, alloc)) = self.tf_counter_buf.take() {
            let _ = self.device.flush_and_wait();
            self.device.destroy_buffer_alloc(buf, alloc);
        }
        if let Some(reducer) = self.cond_pred_reducer.take() {
            let _ = self.device.flush_and_wait();
            reducer.destroy(&self.device);
        }
        if let Some((buf, alloc)) = self.cond_pred_buf.take() {
            self.device.recorder().clear_occ_shadow_buffer();
            let _ = self.device.flush_and_wait();
            self.device.destroy_buffer_alloc(buf, alloc);
        }
        if let Ok(mut ring) = self.indexed_quad_ring.lock() {
            if let Some(mut r) = ring.take() {
                if let Some(alloc) = r.allocation.take() {
                    let _ = self.device.flush_and_wait();
                    self.device.destroy_buffer_alloc(r.buffer, alloc);
                }
            }
        }
    }
}

impl VulkanPipeline {
    /// Create a pipeline bound to `device`, sharing the renderer's `buffers`.
    ///
    /// # Panics
    ///
    /// Panics if the counter query pool cannot be created.
    #[must_use]
    pub fn new(device: Arc<VulkanDevice>, buffers: Arc<BufferRegistry>) -> Self {
        buffers.attach_device(&device);
        let counters = VulkanCounters::new(&device).expect("create occlusion counter query pool");
        let tf_counter_buf = if device.transform_feedback_supported() {
            device
                .create_host_buffer(
                    64,
                    vk::BufferUsageFlags::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT
                        | vk::BufferUsageFlags::TRANSFER_DST,
                    gpu_allocator::MemoryLocation::CpuToGpu,
                )
                .ok()
        } else {
            None
        };
        let cond_pred_buf = if device.conditional_rendering_loader().is_some() {
            let slots = (crate::queries::QUERY_POOL_SLOTS as usize)
                + 1
                + (COND_PRED_REDUCE_RING_SLOTS as usize);
            let bytes = slots * 4;
            device
                .create_host_buffer(
                    bytes,
                    vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::STORAGE_BUFFER,
                    gpu_allocator::MemoryLocation::GpuOnly,
                )
                .ok()
        } else {
            None
        };
        let cond_pred_reducer = cond_pred_buf
            .as_ref()
            .and_then(|(pred_buf, _)| CondPredReducer::new(&device, *pred_buf).ok());
        if let Some((pred_buf, _)) = &cond_pred_buf {
            let mut rec = device.recorder();
            rec.set_occ_shadow_buffer(counters.occlusion_pool_handle(), *pred_buf);
            rec.set_occ_reducer(
                cond_pred_reducer
                    .as_ref()
                    .map(|r| (r.pipeline, r.pipeline_layout, r.desc_set)),
            );
        }
        Self {
            device,
            buffers,
            state: parking_lot::Mutex::new(PipelineState::default()),
            counters,
            quad_ib: Mutex::new(None),
            indexed_quad_ring: Mutex::new(None),
            masked_clear: Mutex::new(MaskedClearCache::default()),
            tf_counter_buf,
            cond_pred_buf,
            cond_pred_reducer,
            scratch: parking_lot::Mutex::new(DrawScratch::default()),
        }
    }

    /// Ensure the cached repeating quad-to-triangle `u32` index buffer covers
    /// at least `quad_count` quads (`[0,1,2, 0,2,3, 4,5,6, 4,6,7, ...]`).
    fn ensure_quad_index_buffer(&self, quad_count: u32, sub_id: u64) -> Option<vk::Buffer> {
        let mut guard = self.quad_ib.lock().expect("quad_ib lock");
        if let Some((cap, handle)) = *guard {
            if cap >= quad_count {
                return self
                    .buffers
                    .vk_buffer_marked(handle, sub_id)
                    .map(|(b, _)| b);
            }
            self.buffers.delete(&self.device, handle);
            *guard = None;
        }
        let cap = quad_count.max(1024).next_power_of_two();
        let index_count = (cap as usize).checked_mul(6)?;
        let byte_size = index_count.checked_mul(4)?;
        let mut bytes = Vec::with_capacity(byte_size);
        for q in 0..cap {
            let base = q * 4;
            for idx in [base, base + 1, base + 2, base, base + 2, base + 3] {
                bytes.extend_from_slice(&idx.to_le_bytes());
            }
        }
        let handle = self.buffers.create(&self.device, byte_size).ok()?;
        self.buffers.set_data(handle, 0, &bytes);
        *guard = Some((cap, handle));
        drop(guard);
        self.buffers
            .vk_buffer_marked(handle, sub_id)
            .map(|(b, _)| b)
    }

    /// Expand an indexed `PrimitiveTopology::Quads` draw into a `u32`
    /// triangle-list index buffer (`[a, b, c, a, c, d]` per 4-index quad),
    /// serving repeated draws of unchanged index buffers from a persistent 4 MiB
    /// ring cache with zero per-draw buffer allocation or GPU fence stalls.
    ///
    /// Returns `(vk_buf, byte_offset, out_indices, optional_transient_alloc)`.
    #[allow(clippy::significant_drop_tightening)]
    fn build_indexed_quad_buffer(
        &self,
        range: BufferRange,
        idx_ty: IndexType,
        first_index: u32,
        index_count: u32,
        raw_scratch: &mut Vec<u8>,
    ) -> Option<IndexedQuadBuffer> {
        const QUAD_RING_BYTES: usize = 4 * 1024 * 1024;
        let (elem_size, idx_discrim): (usize, u8) = match idx_ty {
            IndexType::UByte => (1, 0),
            IndexType::UShort => (2, 1),
            IndexType::UInt => (4, 2),
        };
        let quads = index_count / 4;
        if quads == 0 {
            return None;
        }
        let byte_offset = usize::try_from(range.offset)
            .ok()?
            .checked_add((first_index as usize).checked_mul(elem_size)?)?;
        let byte_len = (quads as usize * 4).checked_mul(elem_size)?;
        let out_indices = quads * 6;
        let out_bytes_len = (out_indices as usize) * 4;
        let write_gen = self.buffers.write_generation(range.handle)?;
        let cache_key = (
            range.handle.as_raw(),
            byte_offset,
            byte_len,
            idx_discrim,
            write_gen,
        );

        // Fast cache hit: static/unchanged index buffer already converted in the ring.
        if out_bytes_len <= QUAD_RING_BYTES / 2 {
            let guard = self.indexed_quad_ring.lock().expect("quad ring lock");
            if let Some(ring) = guard.as_ref() {
                if let Some(&(ring_off, count)) = ring.cache.get(&cache_key) {
                    return Some((ring.buffer, ring_off, count, None));
                }
            }
        }

        self.buffers
            .read_quad_index_data(range.handle, byte_offset, byte_len, raw_scratch);
        let raw = raw_scratch.as_slice();
        let read_idx = |i: usize| -> u32 {
            let off = i * elem_size;
            match idx_ty {
                IndexType::UByte => u32::from(*raw.get(off).unwrap_or(&0)),
                IndexType::UShort => u32::from(u16::from_le_bytes([
                    *raw.get(off).unwrap_or(&0),
                    *raw.get(off + 1).unwrap_or(&0),
                ])),
                IndexType::UInt => u32::from_le_bytes([
                    *raw.get(off).unwrap_or(&0),
                    *raw.get(off + 1).unwrap_or(&0),
                    *raw.get(off + 2).unwrap_or(&0),
                    *raw.get(off + 3).unwrap_or(&0),
                ]),
            }
        };

        if out_bytes_len <= QUAD_RING_BYTES / 2 {
            let mut guard = self.indexed_quad_ring.lock().expect("quad ring lock");
            let needs_new_ring = guard
                .as_ref()
                .is_none_or(|r| r.cursor.saturating_add(out_bytes_len) > r.capacity);
            if needs_new_ring {
                if let Some(mut old) = guard.take() {
                    if let Some(alloc) = old.allocation.take() {
                        self.device.defer_drop(
                            crate::cb_pool::DeferredResource::Buffer(old.buffer, Some(alloc)),
                            old.capacity as u64,
                        );
                    }
                }
                let (buf, alloc) = self
                    .device
                    .create_host_buffer(
                        QUAD_RING_BYTES,
                        vk::BufferUsageFlags::INDEX_BUFFER,
                        gpu_allocator::MemoryLocation::CpuToGpu,
                    )
                    .ok()?;
                *guard = Some(QuadIndexRing {
                    buffer: buf,
                    allocation: Some(alloc),
                    capacity: QUAD_RING_BYTES,
                    cursor: 0,
                    cache: HashMap::new(),
                });
            }
            let ring = guard.as_mut()?;
            let ring_off = ring.cursor;
            let alloc = ring.allocation.as_ref()?;
            let base_ptr = alloc.mapped_ptr()?.as_ptr().cast::<u8>();
            // SAFETY: `ring_off` is 4-byte aligned and `ring_off + out_bytes_len <= ring.capacity`.
            #[allow(clippy::cast_ptr_alignment)]
            unsafe {
                let ptr = base_ptr.add(ring_off).cast::<u32>();
                for q in 0..(quads as usize) {
                    let a = read_idx(q * 4);
                    let b = read_idx(q * 4 + 1);
                    let c = read_idx(q * 4 + 2);
                    let d = read_idx(q * 4 + 3);
                    let dst = ptr.add(q * 6);
                    dst.write(a);
                    dst.add(1).write(b);
                    dst.add(2).write(c);
                    dst.add(3).write(a);
                    dst.add(4).write(c);
                    dst.add(5).write(d);
                }
            }
            self.device
                .flush_allocation(alloc, ring_off as u64, out_bytes_len as u64);
            ring.cursor += out_bytes_len;
            ring.cache.insert(cache_key, (ring_off as u64, out_indices));
            return Some((ring.buffer, ring_off as u64, out_indices, None));
        }

        let (buf, alloc) = self
            .device
            .create_host_buffer(
                out_bytes_len,
                vk::BufferUsageFlags::INDEX_BUFFER,
                gpu_allocator::MemoryLocation::CpuToGpu,
            )
            .ok()?;
        let ptr = alloc.mapped_ptr()?.as_ptr().cast::<u32>();
        // SAFETY: `alloc` is CpuToGpu mapped for at least `out_indices` u32s.
        unsafe {
            for q in 0..(quads as usize) {
                let a = read_idx(q * 4);
                let b = read_idx(q * 4 + 1);
                let c = read_idx(q * 4 + 2);
                let d = read_idx(q * 4 + 3);
                let dst = ptr.add(q * 6);
                dst.write(a);
                dst.add(1).write(b);
                dst.add(2).write(c);
                dst.add(3).write(a);
                dst.add(4).write(c);
                dst.add(5).write(d);
            }
        }
        self.device
            .flush_allocation(&alloc, 0, out_bytes_len as u64);
        Some((buf, 0, out_indices, Some((alloc, out_bytes_len as u64))))
    }

    /// Ends the current counter span for `counter_type` asynchronously with
    /// zero mid-frame GPU stalls.
    #[must_use]
    pub(crate) fn report_counter_async(
        &self,
        counter_type: CounterType,
        divisor: f64,
    ) -> crate::resources::VulkanCounterEvent {
        let span = self.counters.report_async(counter_type, divisor);
        if counter_type == CounterType::SamplesPassed && !self.device.is_shutting_down() {
            if let Some(reducer) = self.cond_pred_reducer.as_ref() {
                if let Some((_pool, segs)) = span.own_multi_occlusion_segments() {
                    let dst_slot = reducer.next_dst_slot();
                    self.device.recorder().queue_occ_reduction(
                        &self.device,
                        Arc::clone(&span),
                        segs,
                        dst_slot,
                    );
                }
            }
        }
        crate::resources::VulkanCounterEvent::from_async(span)
            .with_host_conditional_rendering(self.cond_pred_buf.is_some())
    }

    /// Synchronously resolves the current counter span for `counter_type`
    /// (used by synchronous unit tests).
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn report_counter(&self, counter_type: CounterType, divisor: f64) -> u64 {
        self.counters.report(counter_type, divisor)
    }

    /// Non-blockingly poll signaled GPU fences and resolve ready counter spans.
    pub(crate) fn update_counters(&self) {
        self.counters.update_counters();
    }

    /// Discards and resets the counter span for `counter_type`.
    pub(crate) fn reset_counter(&self, counter_type: CounterType) {
        self.counters.reset(counter_type);
    }

    /// Resolve a cached `(render_pass, framebuffer, ActiveRenderPass)` from
    /// `rp_key`, `fb_key`, `extent`.
    fn get_render_pass_target(
        &self,
        rp_key: RenderPassKey,
        mut fb_key: FramebufferKey,
        extent: vk::Extent2D,
    ) -> Result<ActiveRenderPass, VulkanError> {
        let mut cache = self.device.rp_cache();
        let render_pass = cache.get_or_create_render_pass(self.device.device(), rp_key)?;
        // Key framebuffers by the canonical Vulkan §8.2 compatible render pass so
        // `clear_mask` and `general_subpass_mask` variants share one `VkFramebuffer`.
        let compat_key = rp_key.compatible_key();
        let compat_rp = if compat_key == rp_key {
            render_pass
        } else {
            cache.get_or_create_render_pass(self.device.device(), compat_key)?
        };
        fb_key.render_pass = compat_rp;
        let framebuffer = cache.get_or_create_framebuffer(self.device.device(), fb_key)?;
        drop(cache);
        Ok(ActiveRenderPass {
            render_pass,
            rp_key,
            framebuffer,
            extent,
        })
    }

    /// Build or look up a `PipelineLayoutEntry` for `state` (uses the program's
    /// multi-set layout when provided, otherwise derives a canonical set-0
    /// layout from currently bound resources).
    fn resolve_pipeline_layout(
        &self,
        state: &PipelineState,
        stages: vk::ShaderStageFlags,
    ) -> Result<Arc<PipelineLayoutEntry>, VulkanError> {
        if let Some(entry) = &state.layout_entry {
            return Ok(Arc::clone(entry));
        }
        let mut bindings: Vec<BindingSpec> = Vec::new();
        let mut push_unique = |binding: u32, ty: vk::DescriptorType| {
            if !bindings.iter().any(|b| b.binding == binding) {
                bindings.push(BindingSpec::new(binding, ty, 1, stages));
            }
        };
        let tb = state.bindings(stages.contains(vk::ShaderStageFlags::COMPUTE));
        for b in state.uniform_buffers.keys() {
            push_unique(b, vk::DescriptorType::UNIFORM_BUFFER);
        }
        for b in state.storage_buffers.keys() {
            push_unique(b, vk::DescriptorType::STORAGE_BUFFER);
        }
        for b in tb.textures.keys() {
            push_unique(b, vk::DescriptorType::COMBINED_IMAGE_SAMPLER);
        }
        for b in tb.images.keys() {
            push_unique(b, vk::DescriptorType::STORAGE_IMAGE);
        }
        for b in tb.texel_buffers.keys() {
            push_unique(b, vk::DescriptorType::UNIFORM_TEXEL_BUFFER);
        }
        for b in tb.image_buffers.keys() {
            push_unique(b, vk::DescriptorType::STORAGE_TEXEL_BUFFER);
        }
        bindings.sort_unstable();
        let key = PipelineLayoutKey {
            sets: if bindings.is_empty() {
                Vec::new()
            } else {
                vec![bindings]
            },
        };
        self.device.layout_cache().get_or_create(
            self.device.device(),
            key,
            self.device.descriptor_update_after_bind_supported(),
            self.device.descriptor_partially_bound_supported(),
            self.device.descriptor_variable_count_supported(),
            self.device.max_push_descriptors(),
            self.device.non_uab_descriptor_limits(),
        )
    }

    /// Pre-resolve all buffer handles from `BufferRegistry` under a single mutex
    /// acquisition and range-mark them used by `sub_id` (outside the
    /// `CommandRecorder` lock to preserve lock ordering), populating `resolved`
    /// in place to avoid per-draw heap allocations.
    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::significant_drop_tightening
    )]
    fn resolve_buffers_for_draw(
        &self,
        state: &PipelineState,
        kind: &DrawKind,
        is_compute: bool,
        sub_id: u64,
        retired: u64,
        mirror_epoch: u64,
        build_pso_keys: bool,
        resolved: &mut ResolvedBindings,
    ) -> bool {
        use crate::buffer::ResolvedBufferRange;
        let tb = state.bindings(is_compute);
        let is_indexed = matches!(
            kind,
            DrawKind::Indexed { .. }
                | DrawKind::IndexedIndirect { .. }
                | DrawKind::IndexedIndirectCount { .. }
        );
        let is_simple_draw = matches!(kind, DrawKind::Direct { .. } | DrawKind::Indexed { .. });
        let usage = state.program_usage;
        let buf_resolve_gen = self.device.buf_resolve_gen_fast();
        let mirror_write_gen = self.device.mirror_write_gen_fast();

        if resolved.fast_sub_id != sub_id
            || resolved.fast_buf_resolve_gen != buf_resolve_gen
            || resolved.fast_mirror_epoch != mirror_epoch
        {
            resolved.fast_sub_id = sub_id;
            resolved.fast_buf_resolve_gen = buf_resolve_gen;
            resolved.fast_mirror_epoch = mirror_epoch;
            resolved.invalidate_groups();
        }
        if resolved.cached_sub_id != sub_id || resolved.cached_buf_resolve_gen != buf_resolve_gen {
            resolved.cached_sub_id = sub_id;
            resolved.cached_buf_resolve_gen = buf_resolve_gen;
            resolved.cached_ubos.clear();
            resolved.cached_ssbos.clear();
            resolved.cached_vbs.clear();
            resolved.cached_ib = None;
        }

        let need_ubos = !(resolved.ubo_valid
            && resolved.fast_ubo_gen == state.ubo_gen
            && resolved.fast_ubo_program_id == state.program_id
            && (state.uniform_buffers.is_empty()
                || resolved.fast_ubo_mirror_gen == mirror_write_gen));
        // A mirrored write leaves a group intact unless it hit one of the buckets
        // holding the group's own buffers.
        let unmirrored = |stamp: u64, (mask, sum): (u64, u64)| {
            stamp == mirror_write_gen || self.device.mirror_bucket_sum_fast(mask) == sum
        };
        let need_ssbos = !(resolved.ssbo_valid
            && resolved.fast_ssbo_gen == state.ssbo_gen
            && resolved.fast_ssbo_usage == usage.storage_buffers
            && unmirrored(resolved.fast_ssbo_mirror_gen, resolved.ssbo_buckets));
        let need_texels = !(resolved.texel_valid
            && resolved.fast_texel_is_compute == is_compute
            && resolved.fast_texel_gen == tb.texel_gen
            && resolved.fast_texel_usage == (usage.texel_buffers, usage.sets)
            && unmirrored(resolved.fast_texel_mirror_gen, resolved.texel_buckets));
        let need_vb_ib = build_pso_keys
            || !(resolved.vb_ib_valid
                && resolved.fast_vb_ib_gen == state.vb_ib_gen
                && resolved.fast_vb_ib_is_indexed == is_indexed
                && resolved.fast_vb_ib_inputs == state.vertex_input_mask
                && unmirrored(resolved.fast_vb_ib_mirror_gen, resolved.vb_ib_buckets));
        if !need_ssbos {
            resolved.fast_ssbo_mirror_gen = mirror_write_gen;
        }
        if !need_texels {
            resolved.fast_texel_mirror_gen = mirror_write_gen;
        }
        if !need_vb_ib {
            resolved.fast_vb_ib_mirror_gen = mirror_write_gen;
        }
        // Bucket stamp for a group resolved below. If any mirror was recorded in
        // the meantime the stamp could miss it, so store one that never matches.
        let bucket_stamp = |mask: u64| {
            let sum = self.device.mirror_bucket_sum_fast(mask);
            if self.device.mirror_write_gen_fast() == mirror_write_gen {
                (mask, sum)
            } else {
                (0, u64::MAX)
            }
        };
        let need_extra = !is_simple_draw || state.tf_active;

        if !need_ubos && !need_ssbos && !need_texels && !need_vb_ib && !need_extra {
            if !resolved.extra_used.is_empty()
                || !resolved.extra_written.is_empty()
                || !resolved.tf_buffers.is_empty()
                || resolved.indirect_buffer.is_some()
                || resolved.count_buffer.is_some()
            {
                resolved.extra_used.clear();
                resolved.extra_written.clear();
                resolved.tf_buffers.clear();
                resolved.indirect_buffer = None;
                resolved.count_buffer = None;
            }
            return true;
        }

        let dummy_buf = self.device.dummy_buffer();
        let mut buffers_guard: Option<crate::buffer::BufferRegistryGuard<'_>> = None;

        // 1a. Uniform buffers.
        if need_ubos {
            resolved.ubo_valid = false;
            resolved.ubo_resolved_gen = resolved.ubo_resolved_gen.wrapping_add(1);
            resolved.ubos.clear();
            resolved.ubo_used.clear();
            let ubos = &mut resolved.ubos;
            let ubo_used = &mut resolved.ubo_used;
            let cached_ubos = &mut resolved.cached_ubos;
            let ubo_sizes = state.ubo_used_sizes.as_deref();
            for (binding, range) in state.uniform_buffers.iter() {
                if !LayoutUsage::has_binding(usage.uniform_buffers, binding) {
                    continue;
                }
                let ubo_cap = ubo_sizes
                    .and_then(|s| s.get(binding as usize).copied())
                    .filter(|&v| v > 0 && u64::from(v) < MAX_UBO_RANGE)
                    .map_or(MAX_UBO_RANGE, u64::from);
                let off_usize = usize::try_from(range.offset).unwrap_or(0);
                let bgen = self.device.mirror_bucket_gen_fast(range.handle);
                if let Some(&(c_rng, c_bgen, c_cap, (buf, off, len))) = cached_ubos.get(&binding) {
                    if c_rng == *range && c_bgen == bgen && c_cap == ubo_cap {
                        ubo_used.push((
                            range.handle,
                            off_usize,
                            usize::try_from(len).unwrap_or(usize::MAX),
                        ));
                        ubos.insert(binding, (buf, off, len));
                        continue;
                    }
                }
                let req_usize = usize::try_from(range.size).unwrap_or(0);
                let cap_usize = usize::try_from(ubo_cap).unwrap_or(65_536);
                let mark_len = if req_usize == 0 {
                    0
                } else {
                    req_usize.min(cap_usize)
                };
                let bg = buffers_guard
                    .get_or_insert_with(|| self.buffers.lock_guard(retired, mirror_epoch));
                match bg.vk_buffer_marked_range_mirrorable(
                    &self.device,
                    range.handle,
                    sub_id,
                    off_usize,
                    mark_len,
                ) {
                    Some(ResolvedBufferRange::NeedsMirrorFlush) => {
                        resolved.cached_sub_id = 0;
                        resolved.invalidate_groups();
                        return false;
                    }
                    Some(ResolvedBufferRange::Mirrored { buf, offset, len }) => {
                        let clamped_len = (len as u64).min(ubo_cap);
                        if clamped_len > 0 {
                            ubo_used.push((
                                range.handle,
                                off_usize,
                                usize::try_from(clamped_len).unwrap_or(usize::MAX),
                            ));
                            ubos.insert(binding, (buf, offset, clamped_len));
                            cached_ubos.insert(
                                binding,
                                (*range, bgen, ubo_cap, (buf, offset, clamped_len)),
                            );
                        }
                    }
                    Some(ResolvedBufferRange::Canonical { buf, buf_size }) => {
                        let off = off_usize as u64;
                        if off < buf_size as u64 {
                            let avail = (buf_size as u64) - off;
                            let req = u64::try_from(range.size).unwrap_or(0);
                            let len = if req == 0 { avail } else { req.min(avail) }.min(ubo_cap);
                            if len > 0 {
                                ubo_used.push((
                                    range.handle,
                                    off_usize,
                                    usize::try_from(len).unwrap_or(usize::MAX),
                                ));
                                ubos.insert(binding, (buf, off, len));
                                cached_ubos
                                    .insert(binding, (*range, bgen, ubo_cap, (buf, off, len)));
                            }
                        }
                    }
                    None => {}
                }
            }
            resolved.ubo_valid = true;
            resolved.fast_ubo_gen = state.ubo_gen;
            resolved.fast_ubo_mirror_gen = mirror_write_gen;
            resolved.fast_ubo_program_id = state.program_id;
        }

        // 1b. Storage buffers.
        if need_ssbos {
            resolved.ssbo_valid = false;
            resolved.ssbo_resolved_gen = resolved.ssbo_resolved_gen.wrapping_add(1);
            resolved.ssbos.clear();
            resolved.ssbo_used.clear();
            resolved.ssbo_written.clear();
            let ssbos = &mut resolved.ssbos;
            let ssbo_used = &mut resolved.ssbo_used;
            let ssbo_written = &mut resolved.ssbo_written;
            let cached_ssbos = &mut resolved.cached_ssbos;
            let max_ssbo_range = self.device.max_storage_buffer_range();
            let mut buckets = 0u64;
            for (binding, range) in state.storage_buffers.iter() {
                if !LayoutUsage::has_binding(usage.storage_buffers, binding) {
                    continue;
                }
                buckets |= VulkanDevice::mirror_bucket_bit(range.handle);
                let off_usize = usize::try_from(range.offset).unwrap_or(0);
                let bgen = self.device.mirror_bucket_gen_fast(range.handle);
                if let Some(&(c_rng, c_bgen, (buf, off, len), mark_len)) =
                    cached_ssbos.get(&binding)
                {
                    if c_rng == *range && c_bgen == bgen {
                        ssbo_used.push((range.handle, off_usize, mark_len));
                        if range.write {
                            ssbo_written.push((range.handle, off_usize, mark_len));
                        }
                        ssbos.insert(binding, (buf, off, len));
                        continue;
                    }
                }
                let req_usize = usize::try_from(range.size).unwrap_or(0);
                let bg = buffers_guard
                    .get_or_insert_with(|| self.buffers.lock_guard(retired, mirror_epoch));
                if bg.needs_mirror_flush_range(range.handle, off_usize, 0) {
                    resolved.cached_sub_id = 0;
                    resolved.invalidate_groups();
                    return false;
                }
                if let Some((buf, buf_size)) =
                    bg.vk_buffer_marked_range(range.handle, sub_id, off_usize, req_usize)
                {
                    let off = off_usize as u64;
                    if off < buf_size as u64 {
                        let avail = (buf_size as u64) - off;
                        // Maxwell `LDG.E`/`STG.E` access raw 64-bit GPU VAs without bounds-checking
                        // against `SbDescriptor.Size` in CB0, and translated Switch shaders never emit
                        // `OpArrayLength`. Retail games (e.g. The Witcher 3's tiled light-culling
                        // compute shaders) can populate a smaller single-element size (`0x400`) in CB0
                        // while writing/reading the full multi-megabyte backing buffer. Expose the
                        // full remaining backing `VkBuffer` range (capped at `maxStorageBufferRange`)
                        // so `robustBufferAccess`/`robustBufferAccess2` and AMD SRD bounds checks
                        // allow full in-buffer accesses while keeping out-of-buffer accesses safe.
                        let len = avail.min(max_ssbo_range);
                        if len > 0 {
                            let mark_len = if req_usize == 0 {
                                usize::try_from(len).unwrap_or(usize::MAX)
                            } else {
                                req_usize.min(usize::try_from(len).unwrap_or(usize::MAX))
                            };
                            ssbo_used.push((range.handle, off_usize, mark_len));
                            if range.write {
                                bg.mark_gpu_written_range(
                                    range.handle,
                                    sub_id,
                                    off_usize,
                                    mark_len,
                                );
                                bg.mark_shader_writable_from(range.handle, off_usize);
                                ssbo_written.push((range.handle, off_usize, mark_len));
                            }
                            ssbos.insert(binding, (buf, off, len));
                            cached_ssbos.insert(binding, (*range, bgen, (buf, off, len), mark_len));
                        }
                    }
                }
            }
            resolved.ssbo_valid = true;
            resolved.fast_ssbo_gen = state.ssbo_gen;
            resolved.fast_ssbo_mirror_gen = mirror_write_gen;
            resolved.fast_ssbo_usage = usage.storage_buffers;
            resolved.ssbo_buckets = bucket_stamp(buckets);
        }

        // 1c. Texel-buffer & storage-texel-buffer backing stores (inline and
        //     separate Set 4+ arrays). Marking the bytes each view exposes (whole
        //     buffers for arrays) guarantees `set_data` never overwrites them via
        //     CPU memcpy while active or in-flight draws still sample the view.
        if need_texels {
            resolved.texel_valid = false;
            resolved.texel_used.clear();
            resolved.texel_written.clear();
            let texel_used = &mut resolved.texel_used;
            let texel_written = &mut resolved.texel_written;
            let mut buckets = 0u64;
            let inline = [(&tb.texel_buffers, false), (&tb.image_buffers, true)];
            for (bindings, writable) in inline {
                for (binding, texel) in bindings.iter() {
                    if texel.handle == BufferHandle::NULL
                        || !LayoutUsage::has_binding(usage.texel_buffers, binding)
                    {
                        continue;
                    }
                    let (handle, offset, len) = (texel.handle, texel.offset, texel.len);
                    buckets |= VulkanDevice::mirror_bucket_bit(handle);
                    let bg = buffers_guard
                        .get_or_insert_with(|| self.buffers.lock_guard(retired, mirror_epoch));
                    if bg.needs_mirror_flush_range(handle, offset, len) {
                        resolved.cached_sub_id = 0;
                        resolved.invalidate_groups();
                        return false;
                    }
                    let _ = bg.vk_buffer_marked_range(handle, sub_id, offset, len);
                    texel_used.push((handle, offset, texel.mark_len()));
                    if writable {
                        bg.mark_gpu_written_range(handle, sub_id, offset, len);
                        texel_written.push((handle, offset, texel.mark_len()));
                    }
                }
            }
            for (&set, (_, _, has_bufs, slots, _)) in &tb.separate_texture_arrays {
                if !*has_bufs || !usage.has_set(set) {
                    continue;
                }
                for slot in slots.values() {
                    if slot.is_buffer && slot.buffer_handle != BufferHandle::NULL {
                        buckets |= VulkanDevice::mirror_bucket_bit(slot.buffer_handle);
                        let bg = buffers_guard
                            .get_or_insert_with(|| self.buffers.lock_guard(retired, mirror_epoch));
                        if bg.needs_mirror_flush_whole(slot.buffer_handle) {
                            resolved.cached_sub_id = 0;
                            resolved.invalidate_groups();
                            return false;
                        }
                        bg.mark_whole_used(slot.buffer_handle, sub_id);
                        texel_used.push((slot.buffer_handle, 0, usize::MAX));
                    }
                }
            }
            for (&set, (_, _, has_bufs, slots, _)) in &tb.separate_image_arrays {
                if !*has_bufs || !usage.has_set(set) {
                    continue;
                }
                for slot in slots.values() {
                    if slot.is_buffer && slot.buffer_handle != BufferHandle::NULL {
                        buckets |= VulkanDevice::mirror_bucket_bit(slot.buffer_handle);
                        let bg = buffers_guard
                            .get_or_insert_with(|| self.buffers.lock_guard(retired, mirror_epoch));
                        if bg.needs_mirror_flush_whole(slot.buffer_handle) {
                            resolved.cached_sub_id = 0;
                            resolved.invalidate_groups();
                            return false;
                        }
                        bg.mark_whole_used(slot.buffer_handle, sub_id);
                        bg.mark_gpu_written(slot.buffer_handle, sub_id);
                        texel_used.push((slot.buffer_handle, 0, usize::MAX));
                        texel_written.push((slot.buffer_handle, 0, usize::MAX));
                    }
                }
            }
            resolved.texel_valid = true;
            resolved.fast_texel_is_compute = is_compute;
            resolved.fast_texel_gen = tb.texel_gen;
            resolved.fast_texel_mirror_gen = mirror_write_gen;
            resolved.fast_texel_usage = (usage.texel_buffers, usage.sets);
            resolved.texel_buckets = bucket_stamp(buckets);
        }

        // 2 & 3. Vertex buffers, attributes, and index buffer.
        let mut uint8_expand: Option<(BufferHandle, u64, u64)> = None;
        if need_vb_ib {
            resolved.vb_ib_valid = false;
            resolved.vertex_buffers.clear();
            resolved.vb_bindings.clear();
            resolved.attrib_keys.clear();
            resolved.vb_ib_used.clear();
            resolved.index_buffer = None;

            let vb_handles = &mut resolved.vertex_buffers;
            let vb_bindings = &mut resolved.vb_bindings;
            let attrib_keys = &mut resolved.attrib_keys;
            let vb_ib_used = &mut resolved.vb_ib_used;
            let cached_vbs = &mut resolved.cached_vbs;
            let cached_ib = &mut resolved.cached_ib;
            let mut valid_vb_mask: u64 = 0;
            let mut buckets = 0u64;
            let mut unresolved = false;

            // Only attributes the shader reads matter: the guest always programs
            // all 16, and the rest usually point at stale vertex buffers.
            let inputs = state.vertex_input_mask;
            let mut wanted_slots: u64 = 0;
            for (loc, a) in state.vertex_attribs.iter().enumerate() {
                if a.is_zero || !reads_input(inputs, loc) {
                    continue;
                }
                if let Ok(index @ 0..=62) = u32::try_from(a.buffer_index) {
                    wanted_slots |= 1u64 << (index + 1);
                }
            }

            if wanted_slots != 0 {
                if cached_vbs.len() < state.vertex_buffers.len() {
                    cached_vbs.resize(state.vertex_buffers.len(), None);
                }
                for (i, vb) in state.vertex_buffers.iter().enumerate().take(63) {
                    if vb.buffer.handle == BufferHandle::NULL
                        || wanted_slots & (1u64 << (i + 1)) == 0
                    {
                        continue;
                    }
                    buckets |= VulkanDevice::mirror_bucket_bit(vb.buffer.handle);
                    let off_usize = usize::try_from(vb.buffer.offset).unwrap_or(0);
                    let bgen = self.device.mirror_bucket_gen_fast(vb.buffer.handle);
                    let vb_entry = cached_vbs[i]
                        .filter(|&(c_rng, c_bgen, ..)| c_rng == vb.buffer && c_bgen == bgen);
                    let resolved_vb = if let Some((_, _, buf, off, eff_len)) = vb_entry {
                        vb_ib_used.push((vb.buffer.handle, off_usize, eff_len));
                        Some((buf, off))
                    } else {
                        let req_usize = usize::try_from(vb.buffer.size).unwrap_or(0);
                        let bg = buffers_guard
                            .get_or_insert_with(|| self.buffers.lock_guard(retired, mirror_epoch));
                        match bg.vk_buffer_marked_range_mirrorable(
                            &self.device,
                            vb.buffer.handle,
                            sub_id,
                            off_usize,
                            req_usize,
                        ) {
                            Some(ResolvedBufferRange::NeedsMirrorFlush) => {
                                resolved.cached_sub_id = 0;
                                resolved.invalidate_groups();
                                return false;
                            }
                            Some(ResolvedBufferRange::Mirrored { buf, offset, len }) => {
                                vb_ib_used.push((vb.buffer.handle, off_usize, len));
                                cached_vbs[i] = Some((vb.buffer, bgen, buf, offset, len));
                                Some((buf, offset))
                            }
                            Some(ResolvedBufferRange::Canonical { buf, buf_size }) => {
                                let eff_len = if req_usize == 0 {
                                    buf_size.saturating_sub(off_usize)
                                } else {
                                    req_usize
                                };
                                vb_ib_used.push((vb.buffer.handle, off_usize, eff_len));
                                let off = off_usize as u64;
                                let pair = if off < buf_size as u64 {
                                    (buf, off)
                                } else {
                                    (dummy_buf, 0)
                                };
                                cached_vbs[i] = Some((vb.buffer, bgen, pair.0, pair.1, eff_len));
                                Some(pair)
                            }
                            None => None,
                        }
                    };
                    if let Some((bound_buf, bound_off)) = resolved_vb {
                        let slot = u32::try_from(i + 1).unwrap_or(1);
                        if build_pso_keys {
                            let stride = u32::try_from(vb.stride).unwrap_or(0);
                            let (rate, divisor) = if vb.divisor != 0 {
                                (
                                    vk::VertexInputRate::INSTANCE,
                                    u32::try_from(vb.divisor).unwrap_or(1).max(1),
                                )
                            } else {
                                (vk::VertexInputRate::VERTEX, 1)
                            };
                            vb_bindings.push(VertexBindingKey {
                                binding: slot,
                                stride,
                                input_rate_raw: rate.as_raw(),
                                divisor,
                            });
                        }
                        vb_handles.push((slot, bound_buf, bound_off));
                        if slot < 64 {
                            valid_vb_mask |= 1u64 << slot;
                        }
                    } else {
                        unresolved = true;
                    }
                }
            }

            let mut needs_zero_binding = false;
            if build_pso_keys {
                for (loc, a) in state.vertex_attribs.iter().enumerate() {
                    if !reads_input(inputs, loc) {
                        continue;
                    }
                    let vk_fmt = self.device.vertex_vk_format(a.format);
                    if vk_fmt == vk::Format::UNDEFINED {
                        continue;
                    }
                    let location = u32::try_from(loc).unwrap_or(0);
                    if a.is_zero {
                        needs_zero_binding = true;
                        attrib_keys.push(VertexAttribKey {
                            location,
                            binding: 0,
                            format_raw: vk_fmt.as_raw(),
                            offset: 0,
                        });
                    } else {
                        let target_slot = u32::try_from(a.buffer_index)
                            .ok()
                            .and_then(|idx| idx.checked_add(1));
                        if let Some(slot) =
                            target_slot.filter(|&s| s < 64 && (valid_vb_mask & (1u64 << s)) != 0)
                        {
                            attrib_keys.push(VertexAttribKey {
                                location,
                                binding: slot,
                                format_raw: vk_fmt.as_raw(),
                                offset: u32::try_from(a.offset).unwrap_or(0),
                            });
                        } else {
                            needs_zero_binding = true;
                            attrib_keys.push(VertexAttribKey {
                                location,
                                binding: 0,
                                format_raw: vk_fmt.as_raw(),
                                offset: 0,
                            });
                        }
                    }
                }
            } else {
                for (loc, a) in state.vertex_attribs.iter().enumerate() {
                    if !reads_input(inputs, loc) {
                        continue;
                    }
                    if a.is_zero {
                        needs_zero_binding = true;
                        break;
                    }
                    let target_slot = u32::try_from(a.buffer_index)
                        .ok()
                        .and_then(|idx| idx.checked_add(1));
                    if target_slot.is_none_or(|s| s >= 64 || (valid_vb_mask & (1u64 << s)) == 0) {
                        needs_zero_binding = true;
                        break;
                    }
                }
            }

            if needs_zero_binding {
                if build_pso_keys {
                    vb_bindings.insert(
                        0,
                        VertexBindingKey {
                            binding: 0,
                            stride: 0,
                            input_rate_raw: vk::VertexInputRate::VERTEX.as_raw(),
                            divisor: 1,
                        },
                    );
                }
                vb_handles.insert(0, (0, dummy_buf, 0));
            }

            let mut index_buffer = None;
            if is_indexed {
                if let Some((range, idx_ty)) = state.index_buffer {
                    let hit_ib = cached_ib.filter(|&(c_rng, c_ty, c_bgen, ..)| {
                        c_rng == range
                            && c_ty == idx_ty
                            && c_bgen == self.device.mirror_bucket_gen_fast(range.handle)
                    });
                    buckets |= VulkanDevice::mirror_bucket_bit(range.handle);
                    let off_usize = usize::try_from(range.offset).unwrap_or(0);
                    let req_usize = usize::try_from(range.size).unwrap_or(0);
                    let vk_ty = index_type_to_vk(idx_ty);
                    let needs_u8_cpu = vk_ty == vk::IndexType::UINT8_KHR
                        && !self.device.index_type_uint8_supported();
                    if needs_u8_cpu {
                        let bg = buffers_guard
                            .get_or_insert_with(|| self.buffers.lock_guard(retired, mirror_epoch));
                        if bg.needs_mirror_flush_range(range.handle, off_usize, req_usize) {
                            resolved.cached_sub_id = 0;
                            resolved.invalidate_groups();
                            return false;
                        }
                        if let Some((_, buf_size)) =
                            bg.vk_buffer_marked_range(range.handle, sub_id, off_usize, req_usize)
                        {
                            let eff_len = if req_usize == 0 {
                                buf_size.saturating_sub(off_usize)
                            } else {
                                req_usize
                            };
                            vb_ib_used.push((range.handle, off_usize, eff_len));
                            let off = off_usize as u64;
                            if off < buf_size as u64 {
                                let byte_len = u64::try_from(range.size)
                                    .unwrap_or(0)
                                    .min((buf_size as u64) - off);
                                uint8_expand = Some((range.handle, off, byte_len));
                            }
                        }
                    } else if let Some((_, _, _, buf, off, eff_len)) = hit_ib {
                        vb_ib_used.push((range.handle, off_usize, eff_len));
                        index_buffer = Some((buf, off, vk_ty));
                    } else {
                        let bgen = self.device.mirror_bucket_gen_fast(range.handle);
                        let bg = buffers_guard
                            .get_or_insert_with(|| self.buffers.lock_guard(retired, mirror_epoch));
                        match bg.vk_buffer_marked_range_mirrorable(
                            &self.device,
                            range.handle,
                            sub_id,
                            off_usize,
                            req_usize,
                        ) {
                            Some(ResolvedBufferRange::NeedsMirrorFlush) => {
                                resolved.cached_sub_id = 0;
                                resolved.invalidate_groups();
                                return false;
                            }
                            Some(ResolvedBufferRange::Mirrored { buf, offset, len }) => {
                                vb_ib_used.push((range.handle, off_usize, len));
                                index_buffer = Some((buf, offset, vk_ty));
                                *cached_ib = Some((range, idx_ty, bgen, buf, offset, len));
                            }
                            Some(ResolvedBufferRange::Canonical { buf, buf_size }) => {
                                let eff_len = if req_usize == 0 {
                                    buf_size.saturating_sub(off_usize)
                                } else {
                                    req_usize
                                };
                                vb_ib_used.push((range.handle, off_usize, eff_len));
                                let off = off_usize as u64;
                                if off < buf_size as u64 {
                                    index_buffer = Some((buf, off, vk_ty));
                                    *cached_ib = Some((range, idx_ty, bgen, buf, off, eff_len));
                                }
                            }
                            None => {}
                        }
                    }
                }
            }
            resolved.index_buffer = index_buffer;
            resolved.vb_unresolved = unresolved;
            if uint8_expand.is_none() {
                resolved.vb_ib_valid = true;
                resolved.fast_vb_ib_gen = state.vb_ib_gen;
                resolved.fast_vb_ib_mirror_gen = mirror_write_gen;
                resolved.fast_vb_ib_is_indexed = is_indexed;
                resolved.fast_vb_ib_inputs = inputs;
                resolved.vb_ib_buckets = bucket_stamp(buckets);
            }
        }

        // 4 & 5. Indirect, count, and transform-feedback buffers.
        resolved.extra_used.clear();
        resolved.extra_written.clear();
        resolved.tf_buffers.clear();
        if need_extra {
            let extra_used = &mut resolved.extra_used;
            let extra_written = &mut resolved.extra_written;
            resolved.indirect_buffer = match kind {
                DrawKind::Indirect { buffer }
                | DrawKind::IndexedIndirect { buffer }
                | DrawKind::IndirectCount { buffer, .. }
                | DrawKind::IndexedIndirectCount { buffer, .. } => {
                    let off_usize = usize::try_from(buffer.offset).unwrap_or(0);
                    let req_usize = usize::try_from(buffer.size).unwrap_or(0);
                    let bg = buffers_guard
                        .get_or_insert_with(|| self.buffers.lock_guard(retired, mirror_epoch));
                    if bg.needs_mirror_flush_range(buffer.handle, off_usize, req_usize) {
                        resolved.cached_sub_id = 0;
                        resolved.invalidate_groups();
                        return false;
                    }
                    bg.vk_buffer_marked_range(buffer.handle, sub_id, off_usize, req_usize)
                        .map(|(b, buf_size)| {
                            let eff_len = if req_usize == 0 {
                                buf_size.saturating_sub(off_usize)
                            } else {
                                req_usize
                            };
                            extra_used.push((buffer.handle, off_usize, eff_len));
                            (b, off_usize as u64)
                        })
                }
                DrawKind::Direct { .. } | DrawKind::Indexed { .. } => None,
            };
            resolved.count_buffer = match kind {
                DrawKind::IndirectCount { count_buffer, .. }
                | DrawKind::IndexedIndirectCount { count_buffer, .. } => {
                    let off_usize = usize::try_from(count_buffer.offset).unwrap_or(0);
                    let req_usize = usize::try_from(count_buffer.size).unwrap_or(0).max(4);
                    let bg = buffers_guard
                        .get_or_insert_with(|| self.buffers.lock_guard(retired, mirror_epoch));
                    if bg.needs_mirror_flush_range(count_buffer.handle, off_usize, req_usize) {
                        resolved.cached_sub_id = 0;
                        resolved.invalidate_groups();
                        return false;
                    }
                    bg.vk_buffer_marked_range(count_buffer.handle, sub_id, off_usize, req_usize)
                        .map(|(b, _)| {
                            extra_used.push((count_buffer.handle, off_usize, req_usize));
                            (b, off_usize as u64)
                        })
                }
                _ => None,
            };

            if state.tf_active {
                for r in &state.tf_buffers {
                    let off_usize = usize::try_from(r.offset).unwrap_or(0);
                    let req_usize = usize::try_from(r.size).unwrap_or(0);
                    let bg = buffers_guard
                        .get_or_insert_with(|| self.buffers.lock_guard(retired, mirror_epoch));
                    if bg.needs_mirror_flush_range(r.handle, off_usize, req_usize) {
                        resolved.cached_sub_id = 0;
                        resolved.invalidate_groups();
                        return false;
                    }
                    if let Some((b, buf_size)) =
                        bg.vk_buffer_marked_range(r.handle, sub_id, off_usize, req_usize)
                    {
                        let eff_len = if req_usize == 0 {
                            buf_size.saturating_sub(off_usize)
                        } else {
                            req_usize
                        };
                        extra_used.push((r.handle, off_usize, eff_len));
                        bg.mark_gpu_written_range(r.handle, sub_id, off_usize, eff_len);
                        extra_written.push((r.handle, off_usize, eff_len));
                        resolved.tf_buffers.push((
                            b,
                            off_usize as u64,
                            u64::try_from(r.size).unwrap_or(0),
                        ));
                    }
                }
            }
        } else {
            resolved.indirect_buffer = None;
            resolved.count_buffer = None;
        }

        drop(buffers_guard);

        // Rare fallback when host Vulkan lacks `VK_EXT_index_type_uint8`:
        // expand 8-bit indices into a deferred 16-bit staging buffer.
        if let Some((handle, off, byte_len)) = uint8_expand {
            let raw = self.buffers.get_data(
                handle,
                usize::try_from(off).unwrap_or(0),
                usize::try_from(byte_len).unwrap_or(0),
            );
            let expanded: Vec<u8> = raw
                .iter()
                .flat_map(|&b| u16::from(b).to_le_bytes())
                .collect();
            if let Ok((stg, alloc)) = self.device.create_host_buffer(
                expanded.len().max(2),
                vk::BufferUsageFlags::INDEX_BUFFER,
                gpu_allocator::MemoryLocation::CpuToGpu,
            ) {
                if let Some(ptr) = alloc.mapped_ptr() {
                    // SAFETY: staging allocation covers `expanded.len()` bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            expanded.as_ptr(),
                            ptr.as_ptr().cast::<u8>(),
                            expanded.len(),
                        );
                    }
                }
                self.device.defer_drop(
                    crate::cb_pool::DeferredResource::Buffer(stg, Some(alloc)),
                    expanded.len() as u64,
                );
                resolved.index_buffer = Some((stg, 0, vk::IndexType::UINT16));
            }
        }

        true
    }

    /// Resolve all buffer bindings for a draw or dispatch, writing queued mirrors
    /// back and resolving once more if a binding needs the canonical buffer.
    #[allow(clippy::too_many_arguments)]
    fn resolve_buffers_or_drain(
        &self,
        state: &PipelineState,
        kind: &DrawKind,
        is_compute: bool,
        sub_id: u64,
        retired: u64,
        build_pso_keys: bool,
        resolved: &mut ResolvedBindings,
    ) {
        for _ in 0..2 {
            if self.resolve_buffers_for_draw(
                state,
                kind,
                is_compute,
                sub_id,
                retired,
                self.device.mirror_epoch_fast(),
                build_pso_keys,
                resolved,
            ) {
                break;
            }
            self.device.end_render_pass_reason(5);
        }
    }

    /// Compute the persistent-cache key for a Set 4+ bindless array descriptor
    /// set (or an all-dummy Set 0..3 set when `live` is absent).
    fn descriptor_set_cache_key(
        layout_entry: &PipelineLayoutEntry,
        tb: &StageTextureBindings,
        resolved: &ResolvedBindings,
        set_idx: usize,
    ) -> Option<(vk::DescriptorSetLayout, u64, u64)> {
        let set_u32 = u32::try_from(set_idx).unwrap_or(0);
        if set_idx >= 4 {
            let is_image_set = layout_entry.key.sets.get(set_idx).is_some_and(|specs| {
                specs.iter().any(|s| {
                    matches!(
                        s.descriptor_type(),
                        vk::DescriptorType::STORAGE_IMAGE
                            | vk::DescriptorType::STORAGE_TEXEL_BUFFER
                    )
                })
            });
            let (hash_lo, hash_hi) = if is_image_set {
                tb.separate_image_arrays
                    .get(&set_u32)
                    .map_or((0, 0), |&(lo, hi, _, _, _)| (lo, hi))
            } else {
                tb.separate_texture_arrays
                    .get(&set_u32)
                    .map_or((0, 0), |&(lo, hi, _, _, _)| (lo, hi))
            };
            Some((layout_entry.set_layouts[set_idx], hash_lo, hash_hi))
        } else {
            let is_all_dummy = match set_idx {
                0 => resolved.ubos.is_empty(),
                1 => resolved.ssbos.is_empty(),
                2 => tb.textures.is_empty() && tb.texel_buffers.is_empty(),
                3 => {
                    tb.images.is_empty()
                        && tb.image_buffers.is_empty()
                        && tb.texel_buffers.is_empty()
                }
                _ => false,
            };
            is_all_dummy.then_some((layout_entry.set_layouts[set_idx], u64::MAX, set_idx as u64))
        }
    }

    /// Compute a 128-bit content-hash cache key for an inline descriptor set
    /// (`set_idx < 4`) from the exact live Vulkan handles written into `specs`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn inline_descriptor_set_key<'a>(
        layout_entry: &PipelineLayoutEntry,
        specs: &[BindingSpec],
        tb: &StageTextureBindings,
        resolved: &ResolvedBindings,
        set_idx: usize,
        device: &'a VulkanDevice,
        live: &mut Option<crate::device::LiveHandlesGuard<'a>>,
        skip_live_check: bool,
        dummy_buf: vk::Buffer,
        dummy_view: vk::ImageView,
        dummy_sampler: vk::Sampler,
        dummy_bv: vk::BufferView,
    ) -> (vk::DescriptorSetLayout, u64, u64) {
        let mut hasher = SetContentHasher::new(set_idx);
        for spec in specs {
            let ty = spec.descriptor_type();
            let count = spec.count.max(1);
            hasher.mix((u64::from(spec.binding) << 32) | u64::from(count));
            hasher.mix(u64::from(u32::from_ne_bytes(ty.as_raw().to_ne_bytes())));
            match ty {
                vk::DescriptorType::UNIFORM_BUFFER => {
                    for i in 0..count {
                        let (buf, off, rng) = resolved
                            .ubos
                            .get(&(spec.binding + i))
                            .copied()
                            .unwrap_or((dummy_buf, 0, vk::WHOLE_SIZE));
                        hasher.mix(buf.as_raw());
                        hasher.mix(off);
                        hasher.mix(rng);
                    }
                }
                vk::DescriptorType::STORAGE_BUFFER => {
                    for i in 0..count {
                        let (buf, off, rng) = resolved
                            .ssbos
                            .get(&(spec.binding + i))
                            .copied()
                            .unwrap_or((dummy_buf, 0, vk::WHOLE_SIZE));
                        hasher.mix(buf.as_raw());
                        hasher.mix(off);
                        hasher.mix(rng);
                    }
                }
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
                    let spec_dummy = device.dummy_image_view_for(spec.image_view_type());
                    if skip_live_check {
                        for i in 0..count {
                            let (rv, rs, _) = tb
                                .textures
                                .get(&(spec.binding + i))
                                .copied()
                                .unwrap_or((spec_dummy, dummy_sampler, vk::Image::null()));
                            let v = if rv == vk::ImageView::null()
                                || rv == dummy_view
                                || rv == spec_dummy
                            {
                                spec_dummy
                            } else {
                                rv
                            };
                            let s = if rs == vk::Sampler::null() || rs == dummy_sampler {
                                dummy_sampler
                            } else {
                                rs
                            };
                            hasher.mix(v.as_raw());
                            hasher.mix(s.as_raw());
                        }
                    } else {
                        let live = live.get_or_insert_with(|| device.lock_live_handles());
                        for i in 0..count {
                            let (rv, rs, _) = tb
                                .textures
                                .get(&(spec.binding + i))
                                .copied()
                                .unwrap_or((spec_dummy, dummy_sampler, vk::Image::null()));
                            let v = if rv == vk::ImageView::null()
                                || rv == dummy_view
                                || rv == spec_dummy
                            {
                                spec_dummy
                            } else {
                                live.image_view_or(rv, spec_dummy)
                            };
                            let s = if rs == vk::Sampler::null() || rs == dummy_sampler {
                                dummy_sampler
                            } else {
                                live.sampler_or_dummy(rs)
                            };
                            hasher.mix(v.as_raw());
                            hasher.mix(s.as_raw());
                        }
                    }
                }
                vk::DescriptorType::SAMPLED_IMAGE => {
                    let spec_dummy = device.dummy_image_view_for(spec.image_view_type());
                    if skip_live_check {
                        for i in 0..count {
                            let rv = tb
                                .textures
                                .get(&(spec.binding + i))
                                .map_or(spec_dummy, |&(v, _, _)| v);
                            let v = if rv == vk::ImageView::null()
                                || rv == dummy_view
                                || rv == spec_dummy
                            {
                                spec_dummy
                            } else {
                                rv
                            };
                            hasher.mix(v.as_raw());
                        }
                    } else {
                        let live = live.get_or_insert_with(|| device.lock_live_handles());
                        for i in 0..count {
                            let rv = tb
                                .textures
                                .get(&(spec.binding + i))
                                .map_or(spec_dummy, |&(v, _, _)| v);
                            let v = if rv == vk::ImageView::null()
                                || rv == dummy_view
                                || rv == spec_dummy
                            {
                                spec_dummy
                            } else {
                                live.image_view_or(rv, spec_dummy)
                            };
                            hasher.mix(v.as_raw());
                        }
                    }
                }
                vk::DescriptorType::SAMPLER => {
                    if skip_live_check {
                        for i in 0..count {
                            let rs = tb
                                .textures
                                .get(&(spec.binding + i))
                                .map_or(dummy_sampler, |&(_, s, _)| s);
                            let s = if rs == vk::Sampler::null() || rs == dummy_sampler {
                                dummy_sampler
                            } else {
                                rs
                            };
                            hasher.mix(s.as_raw());
                        }
                    } else {
                        let live = live.get_or_insert_with(|| device.lock_live_handles());
                        for i in 0..count {
                            let rs = tb
                                .textures
                                .get(&(spec.binding + i))
                                .map_or(dummy_sampler, |&(_, s, _)| s);
                            let s = if rs == vk::Sampler::null() || rs == dummy_sampler {
                                dummy_sampler
                            } else {
                                live.sampler_or_dummy(rs)
                            };
                            hasher.mix(s.as_raw());
                        }
                    }
                }
                vk::DescriptorType::STORAGE_IMAGE => {
                    let spec_dummy = device.dummy_image_view_for(spec.image_view_type());
                    if skip_live_check {
                        for i in 0..count {
                            let rv = tb
                                .images
                                .get(&(spec.binding + i))
                                .map_or(spec_dummy, |&(v, _)| v);
                            let v = if rv == vk::ImageView::null()
                                || rv == dummy_view
                                || rv == spec_dummy
                            {
                                spec_dummy
                            } else {
                                rv
                            };
                            hasher.mix(v.as_raw());
                        }
                    } else {
                        let live = live.get_or_insert_with(|| device.lock_live_handles());
                        for i in 0..count {
                            let rv = tb
                                .images
                                .get(&(spec.binding + i))
                                .map_or(spec_dummy, |&(v, _)| v);
                            let v = if rv == vk::ImageView::null()
                                || rv == dummy_view
                                || rv == spec_dummy
                            {
                                spec_dummy
                            } else {
                                live.image_view_or(rv, spec_dummy)
                            };
                            hasher.mix(v.as_raw());
                        }
                    }
                }
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER => {
                    if skip_live_check {
                        for i in 0..count {
                            let rbv = tb
                                .texel_buffers
                                .get(&(spec.binding + i))
                                .map_or(dummy_bv, |t| t.view);
                            let bv = if rbv == vk::BufferView::null() || rbv == dummy_bv {
                                dummy_bv
                            } else {
                                rbv
                            };
                            hasher.mix(bv.as_raw());
                        }
                    } else {
                        let live = live.get_or_insert_with(|| device.lock_live_handles());
                        for i in 0..count {
                            let rbv = tb
                                .texel_buffers
                                .get(&(spec.binding + i))
                                .map_or(dummy_bv, |t| t.view);
                            let bv = if rbv == vk::BufferView::null() || rbv == dummy_bv {
                                dummy_bv
                            } else {
                                live.buffer_view_or_dummy(rbv)
                            };
                            hasher.mix(bv.as_raw());
                        }
                    }
                }
                vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                    if skip_live_check {
                        for i in 0..count {
                            let b = spec.binding + i;
                            let rbv = tb
                                .image_buffers
                                .get(&b)
                                .or_else(|| tb.texel_buffers.get(&b))
                                .map_or(dummy_bv, |t| t.view);
                            let bv = if rbv == vk::BufferView::null() || rbv == dummy_bv {
                                dummy_bv
                            } else {
                                rbv
                            };
                            hasher.mix(bv.as_raw());
                        }
                    } else {
                        let live = live.get_or_insert_with(|| device.lock_live_handles());
                        for i in 0..count {
                            let b = spec.binding + i;
                            let rbv = tb
                                .image_buffers
                                .get(&b)
                                .or_else(|| tb.texel_buffers.get(&b))
                                .map_or(dummy_bv, |t| t.view);
                            let bv = if rbv == vk::BufferView::null() || rbv == dummy_bv {
                                dummy_bv
                            } else {
                                live.buffer_view_or_dummy(rbv)
                            };
                            hasher.mix(bv.as_raw());
                        }
                    }
                }
                _ => {}
            }
        }
        let (h1, h2) = hasher.finish();
        (layout_entry.set_layouts[set_idx], h1, h2)
    }

    /// Compute the allocated descriptor count for a `VARIABLE_DESCRIPTOR_COUNT`
    /// bindless extra set (`set_idx >= 4`) from the highest populated slot index
    /// currently bound to that set. Returns `None` for fixed-size sets.
    fn effective_variable_descriptor_count(
        layout_entry: &PipelineLayoutEntry,
        tb: &StageTextureBindings,
        set_idx: usize,
    ) -> Option<u32> {
        if !layout_entry
            .set_variable_count
            .get(set_idx)
            .copied()
            .unwrap_or(false)
        {
            return None;
        }
        let spec = layout_entry.key.sets.get(set_idx)?.first()?;
        let max_count = spec.count.max(1);
        let set_u32 = u32::try_from(set_idx).unwrap_or(0);
        let is_image_set = matches!(
            spec.descriptor_type(),
            vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::STORAGE_TEXEL_BUFFER
        );
        let highest_slot = if is_image_set {
            tb.separate_image_arrays
                .get(&set_u32)
                .and_then(|(_, _, _, m, _)| m.last_key_value().map(|(&k, _)| k))
        } else {
            tb.separate_texture_arrays
                .get(&set_u32)
                .and_then(|(_, _, _, m, _)| m.last_key_value().map(|(&k, _)| k))
        };
        let needed = highest_slot.map_or(1, |idx| {
            let next = u32::try_from(idx).unwrap_or(max_count).saturating_add(1);
            next.saturating_add(255) & !255
        });
        Some(needed.clamp(1, max_count))
    }

    /// Estimate the uncached `UPDATE_AFTER_BIND` descriptors needed to bind
    /// all sets in `layout_entry`. Sets already cached in `rec` need zero new
    /// descriptors so repeated dispatches never spuriously flush the CB.
    fn estimated_uab_descriptors(
        rec: &crate::cb_pool::CommandRecorder,
        layout_entry: &PipelineLayoutEntry,
        tb: &StageTextureBindings,
        resolved: &ResolvedBindings,
    ) -> u64 {
        layout_entry
            .key
            .sets
            .iter()
            .enumerate()
            .filter(|(idx, specs)| {
                !specs.is_empty()
                    && layout_entry
                        .set_update_after_bind
                        .get(*idx)
                        .copied()
                        .unwrap_or(false)
                    && Self::descriptor_set_cache_key(layout_entry, tb, resolved, *idx).is_none_or(
                        |key| {
                            if *idx >= 4 {
                                let var_cnt = Self::effective_variable_descriptor_count(
                                    layout_entry,
                                    tb,
                                    *idx,
                                );
                                !rec.has_persistent_extra_set(key.0, key.1, key.2, var_cnt)
                                    && rec.get_cached_extra_set(key).is_none()
                            } else {
                                rec.get_cached_extra_set(key).is_none()
                            }
                        },
                    )
            })
            .map(|(idx, specs)| {
                Self::effective_variable_descriptor_count(layout_entry, tb, idx).map_or_else(
                    || {
                        specs
                            .iter()
                            .map(|s| u64::from(s.count.max(1)))
                            .fold(0u64, u64::saturating_add)
                    },
                    u64::from,
                )
            })
            .fold(0u64, u64::saturating_add)
    }

    /// Allocate, update, and bind descriptor sets for every non-empty set in
    /// `layout_entry`. Unbound shader slots receive dummy zero/black handles so
    /// Vulkan validation layers stay clean; large `PARTIALLY_BOUND` separate
    /// sets write only populated sparse array ranges.
    #[allow(clippy::too_many_lines)]
    fn bind_descriptor_sets(
        &self,
        rec: &mut crate::cb_pool::CommandRecorder,
        cmd: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        layout_entry: &PipelineLayoutEntry,
        state: &PipelineState,
        scratch: &mut DrawScratch,
    ) -> Result<(), VulkanError> {
        let DrawScratch { resolved, desc, .. } = scratch;
        let dev = self.device.device();
        let dummy_buf = self.device.dummy_buffer();
        let dummy_view = self.device.dummy_image_view();
        let dummy_sampler = self.device.dummy_sampler();
        let dummy_bv = self.device.dummy_buffer_view();
        let partially_bound = self.device.descriptor_partially_bound_supported();
        let push_desc_loader = self.device.push_descriptor_loader();

        let cur_live_gen = self.device.live_handles_gen();
        let is_compute = bind_point == vk::PipelineBindPoint::COMPUTE;
        let tb = state.bindings(is_compute);
        rec.sync_persistent_buf_delete_gen(self.device.buf_delete_gen_fast());
        let num_sets = layout_entry.key.sets.len();
        for set_idx in 0..num_sets {
            let specs = &layout_entry.key.sets[set_idx];
            if specs.is_empty() {
                continue;
            }
            let mut live: Option<crate::device::LiveHandlesGuard<'_>> = None;
            let set_u32 = u32::try_from(set_idx).unwrap_or(0);
            let is_extra_set = set_idx >= 4;
            let skip_live_check = !is_extra_set && tb.validated_live_gen == cur_live_gen;
            let use_push =
                set_idx == 0 && layout_entry.set0_is_push_descriptor && push_desc_loader.is_some();
            let update_after_bind = layout_entry
                .set_update_after_bind
                .get(set_idx)
                .copied()
                .unwrap_or(false);
            let is_image_set = !is_extra_set
                && !use_push
                && (set_idx == 2 || set_idx == 3)
                && specs.iter().all(|s| {
                    !matches!(
                        s.descriptor_type(),
                        vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER
                    )
                });
            let is_persistent_img_set = is_image_set && !update_after_bind;
            // Inline arrays too large for regular pools share the bindless set
            // cache instead of being rebuilt in every command buffer.
            let is_persistent_uab_set = is_image_set && update_after_bind;
            let is_persistent_ssbo_set = !is_extra_set
                && !use_push
                && !update_after_bind
                && set_idx == 1
                && specs
                    .iter()
                    .all(|s| s.descriptor_type() == vk::DescriptorType::STORAGE_BUFFER);
            let is_persistent_eligible = is_persistent_img_set || is_persistent_ssbo_set;
            let sep_tex = if is_extra_set {
                tb.separate_texture_arrays
                    .get(&set_u32)
                    .map(|(_, _, _, m, _)| m.as_ref())
            } else {
                None
            };
            let sep_img = if is_extra_set {
                tb.separate_image_arrays
                    .get(&set_u32)
                    .map(|(_, _, _, m, _)| m.as_ref())
            } else {
                None
            };

            let set_layout = layout_entry.set_layouts[set_idx];
            let (extra_cache_key, inline_cache_key) = if is_extra_set {
                (
                    Self::descriptor_set_cache_key(layout_entry, tb, resolved, set_idx),
                    None,
                )
            } else {
                let last_set2_slot = if is_compute {
                    desc.last_set2_comp
                } else {
                    desc.last_set2
                };
                let last_set3_slot = if is_compute {
                    desc.last_set3_comp
                } else {
                    desc.last_set3
                };
                let fast_key = match set_idx {
                    0 if specs
                        .iter()
                        .all(|s| s.descriptor_type() == vk::DescriptorType::UNIFORM_BUFFER) =>
                    {
                        desc.last_set0
                            .filter(|&(l, rgen, _)| {
                                l == set_layout && rgen == resolved.ubo_resolved_gen
                            })
                            .map(|(_, _, k)| k)
                    }
                    1 if is_persistent_ssbo_set => desc
                        .last_set1
                        .filter(|&(l, rgen, _)| {
                            l == set_layout && rgen == resolved.ssbo_resolved_gen
                        })
                        .map(|(_, _, k)| k),
                    2 if is_image_set => last_set2_slot
                        .filter(|&(l, tgen, lgen, _)| {
                            l == set_layout && tgen == tb.textures_gen && lgen == cur_live_gen
                        })
                        .map(|(_, _, _, k)| k),
                    3 if is_image_set => last_set3_slot
                        .filter(|&(l, igen, tgen, lgen, _)| {
                            l == set_layout
                                && igen == tb.images_gen
                                && tgen == tb.textures_gen
                                && lgen == cur_live_gen
                        })
                        .map(|(_, _, _, _, k)| k),
                    _ => None,
                };
                let key = if let Some(k) = fast_key {
                    k
                } else {
                    let computed = Self::inline_descriptor_set_key(
                        layout_entry,
                        specs,
                        tb,
                        resolved,
                        set_idx,
                        &self.device,
                        &mut live,
                        skip_live_check,
                        dummy_buf,
                        dummy_view,
                        dummy_sampler,
                        dummy_bv,
                    );
                    match set_idx {
                        0 if specs
                            .iter()
                            .all(|s| s.descriptor_type() == vk::DescriptorType::UNIFORM_BUFFER) =>
                        {
                            desc.last_set0 =
                                Some((set_layout, resolved.ubo_resolved_gen, computed));
                        }
                        1 if is_persistent_ssbo_set => {
                            desc.last_set1 =
                                Some((set_layout, resolved.ssbo_resolved_gen, computed));
                        }
                        2 if is_image_set => {
                            let val = Some((set_layout, tb.textures_gen, cur_live_gen, computed));
                            if is_compute {
                                desc.last_set2_comp = val;
                            } else {
                                desc.last_set2 = val;
                            }
                        }
                        3 if is_image_set => {
                            let val = Some((
                                set_layout,
                                tb.images_gen,
                                tb.textures_gen,
                                cur_live_gen,
                                computed,
                            ));
                            if is_compute {
                                desc.last_set3_comp = val;
                            } else {
                                desc.last_set3 = val;
                            }
                        }
                        _ => {}
                    }
                    computed
                };
                (None, Some(key))
            };

            let var_desc_count =
                Self::effective_variable_descriptor_count(layout_entry, tb, set_idx);
            let mut use_alt_slot = false;
            let mut set0_still_pushed = false;
            let mut persistent_extra_key: Option<DescSetKey> = None;
            let set = if use_push {
                let (_, h1, h2) =
                    inline_cache_key.unwrap_or((vk::DescriptorSetLayout::null(), 0, 0));
                set0_still_pushed = rec.push_set0_is_live(bind_point, layout_entry.pipeline_layout);
                if !rec.should_push_descriptor_set0(
                    bind_point,
                    layout_entry.pipeline_layout,
                    h1,
                    h2,
                ) {
                    continue;
                }
                vk::DescriptorSet::null()
            } else {
                let primary_hit = if let Some(key) = extra_cache_key {
                    rec.get_persistent_extra_set(key.0, key.1, key.2, var_desc_count)
                } else {
                    inline_cache_key.and_then(|key| {
                        if is_persistent_uab_set {
                            rec.get_persistent_extra_set(key.0, key.1, key.2, None)
                        } else if is_persistent_eligible {
                            rec.get_persistent_set(key)
                        } else {
                            rec.get_cached_inline_set(key)
                        }
                    })
                };

                // Intel drivers silently skip re-applying a `VkDescriptorSet`
                // handle if the exact same handle was most recently bound at
                // this set index before a pipeline-layout disturbance. Ping-pong
                // to a second cached handle (`*_alt`) so alternating pipelines
                // reuse `set_a <-> set_b` forever with zero allocations or writes.
                let cached_hit = match primary_hit {
                    Some(cached_set)
                        if set_idx <= 3
                            && rec.would_rebind_same_handle_after_disturb(
                                bind_point,
                                layout_entry.pipeline_layout,
                                set_idx,
                                cached_set,
                            ) =>
                    {
                        use_alt_slot = true;
                        inline_cache_key
                            .and_then(|key| {
                                if is_persistent_uab_set {
                                    rec.get_persistent_extra_set(
                                        key.0,
                                        key.1 ^ ALT_SET_SALT,
                                        key.2,
                                        None,
                                    )
                                } else if is_persistent_eligible {
                                    rec.get_persistent_set_alt(key)
                                } else {
                                    rec.get_cached_inline_set_alt(key)
                                }
                            })
                            .filter(|&alt_set| {
                                !rec.would_rebind_same_handle_after_disturb(
                                    bind_point,
                                    layout_entry.pipeline_layout,
                                    set_idx,
                                    alt_set,
                                )
                            })
                    }
                    other => other,
                };
                if let Some(cached_set) = cached_hit {
                    if rec.should_bind_descriptor_set(
                        bind_point,
                        layout_entry.pipeline_layout,
                        set_idx,
                        cached_set,
                    ) {
                        let sets = [cached_set];
                        // SAFETY: `cmd` is recording; `cached_set` was allocated and
                        // populated for this exact layout and remains live for this submission.
                        unsafe {
                            dev.cmd_bind_descriptor_sets(
                                cmd,
                                bind_point,
                                layout_entry.pipeline_layout,
                                set_u32,
                                &sets,
                                &[],
                            );
                        }
                    }
                    continue;
                }

                let min_desc = var_desc_count
                    .unwrap_or_else(|| specs.iter().map(|s| s.count.max(1)).max().unwrap_or(1));
                let required_counts = &mut desc.required_counts;
                required_counts.clear();
                for spec in specs {
                    let ty = spec.descriptor_type();
                    let cnt = var_desc_count
                        .map_or_else(|| spec.count.max(1), |vc| vc.min(spec.count.max(1)));
                    if let Some((_, existing)) = required_counts.iter_mut().find(|(t, _)| *t == ty)
                    {
                        *existing = existing.saturating_add(cnt);
                    } else {
                        required_counts.push((ty, cnt));
                    }
                }
                let bindless_key = extra_cache_key.or_else(|| {
                    let salt = if use_alt_slot { ALT_SET_SALT } else { 0 };
                    inline_cache_key
                        .filter(|_| is_persistent_uab_set)
                        .map(|(l, lo, hi)| (l, lo ^ salt, hi))
                });
                let allocated = if let Some((layout, hash_lo, hash_hi)) = bindless_key {
                    persistent_extra_key = bindless_key;
                    rec.allocate_persistent_extra_set(
                        &self.device,
                        layout,
                        hash_lo,
                        hash_hi,
                        min_desc,
                        update_after_bind,
                        required_counts,
                        var_desc_count,
                    )?
                } else if is_persistent_eligible {
                    rec.allocate_persistent_descriptor_set(
                        &self.device,
                        set_layout,
                        min_desc,
                        required_counts,
                    )?
                } else {
                    rec.allocate_descriptor_set(
                        &self.device,
                        set_layout,
                        min_desc,
                        update_after_bind,
                        required_counts,
                        var_desc_count,
                    )?
                };
                if ryujinx_common::performance_counter::perf_prof::enabled() {
                    ryujinx_common::performance_counter::perf_prof::record_vk_desc_alloc();
                }
                crate::cb_pool::record_desc_alloc_set(set_idx);
                allocated
            };

            // Flat backing arrays and coalesced contiguous `VkWriteDescriptorSet` runs.
            // For normal-sized bindless arrays (<= 16384 effective slots), fill unset slots
            // with dummy views/samplers so even divergent 2x2 fragment helper lanes
            // can never sample an uninitialized descriptor slot.
            let sparse_extra = is_extra_set
                && partially_bound
                && specs
                    .iter()
                    .any(|s| var_desc_count.map_or(s.count, |vc| vc.min(s.count)) > 16_384);
            let total_descs: usize = if sparse_extra {
                sep_tex.map_or(0, BTreeMap::len) + sep_img.map_or(0, BTreeMap::len) + specs.len()
            } else {
                specs
                    .iter()
                    .map(|s| {
                        var_desc_count.map_or_else(|| s.count.max(1), |vc| vc.min(s.count.max(1)))
                            as usize
                    })
                    .sum()
            };
            let buf_infos = &mut desc.buf_infos;
            let img_infos = &mut desc.img_infos;
            let texel_views = &mut desc.texel_views;
            let write_runs = &mut desc.write_runs;
            buf_infos.clear();
            img_infos.clear();
            texel_views.clear();
            write_runs.clear();

            let push_run = |runs: &mut Vec<WriteRun>,
                            binding: u32,
                            dst_array_element: u32,
                            ty: vk::DescriptorType,
                            stage_flags_raw: u32,
                            kind: u8,
                            start: usize,
                            count: usize| {
                if count == 0 {
                    return;
                }
                let single = count == 1 && dst_array_element == 0;
                if single {
                    if let Some(last) = runs.last_mut() {
                        if last.8
                            && last.1 == binding
                            && last.2 == 0
                            && last.3 == ty
                            && last.4 == stage_flags_raw
                            && last.5 == kind
                            && last.6 + last.7 == start
                        {
                            last.1 = binding + 1;
                            last.7 += 1;
                            return;
                        }
                    }
                } else if let Some(last) = runs.last_mut() {
                    if last.0 == binding
                        && last.3 == ty
                        && last.5 == kind
                        && last.6 + last.7 == start
                        && last
                            .2
                            .saturating_add(u32::try_from(last.7).unwrap_or(u32::MAX))
                            == dst_array_element
                    {
                        last.7 += count;
                        last.8 = false;
                        return;
                    }
                }
                runs.push((
                    binding,
                    binding + 1,
                    dst_array_element,
                    ty,
                    stage_flags_raw,
                    kind,
                    start,
                    count,
                    single,
                ));
            };

            for spec in specs {
                let ty = spec.descriptor_type();
                let count = var_desc_count
                    .map_or_else(|| spec.count.max(1), |vc| vc.min(spec.count.max(1)));
                match ty {
                    vk::DescriptorType::UNIFORM_BUFFER => {
                        if buf_infos.capacity() == 0 {
                            buf_infos.reserve(total_descs);
                        }
                        let start = buf_infos.len();
                        for i in 0..count {
                            let b = spec.binding + i;
                            let (buffer, offset, range) = resolved
                                .ubos
                                .get(&b)
                                .copied()
                                .unwrap_or((dummy_buf, 0, vk::WHOLE_SIZE));
                            buf_infos.push(
                                vk::DescriptorBufferInfo::default()
                                    .buffer(buffer)
                                    .offset(offset)
                                    .range(range),
                            );
                        }
                        push_run(
                            write_runs,
                            spec.binding,
                            0,
                            ty,
                            spec.stage_flags_raw,
                            0,
                            start,
                            count as usize,
                        );
                    }
                    vk::DescriptorType::STORAGE_BUFFER => {
                        if buf_infos.capacity() == 0 {
                            buf_infos.reserve(total_descs);
                        }
                        let start = buf_infos.len();
                        for i in 0..count {
                            let b = spec.binding + i;
                            let (buffer, offset, range) = resolved
                                .ssbos
                                .get(&b)
                                .copied()
                                .unwrap_or((dummy_buf, 0, vk::WHOLE_SIZE));
                            buf_infos.push(
                                vk::DescriptorBufferInfo::default()
                                    .buffer(buffer)
                                    .offset(offset)
                                    .range(range),
                            );
                        }
                        push_run(
                            write_runs,
                            spec.binding,
                            0,
                            ty,
                            spec.stage_flags_raw,
                            0,
                            start,
                            count as usize,
                        );
                    }
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
                        let spec_dummy = self.device.dummy_image_view_for(spec.image_view_type());
                        if img_infos.capacity() == 0 {
                            img_infos.reserve(total_descs);
                        }
                        if sparse_extra && count > 1 {
                            let live = live.get_or_insert_with(|| self.device.lock_live_handles());
                            let mut wrote_zero = false;
                            if let Some(slots) = sep_tex {
                                for (&idx, slot) in slots.range(..(count as usize)) {
                                    let Some(elem) = u32::try_from(idx).ok() else {
                                        continue;
                                    };
                                    if elem == 0 {
                                        wrote_zero = true;
                                    }
                                    let view = if slot.image_view == vk::ImageView::null()
                                        || slot.image_view == dummy_view
                                        || slot.image_view == spec_dummy
                                    {
                                        spec_dummy
                                    } else {
                                        live.image_view_or(slot.image_view, spec_dummy)
                                    };
                                    let sampler = if slot.sampler == vk::Sampler::null()
                                        || slot.sampler == dummy_sampler
                                    {
                                        dummy_sampler
                                    } else {
                                        live.sampler_or_dummy(slot.sampler)
                                    };
                                    let pos = img_infos.len();
                                    img_infos.push(
                                        vk::DescriptorImageInfo::default()
                                            .sampler(sampler)
                                            .image_view(view)
                                            .image_layout(vk::ImageLayout::GENERAL),
                                    );
                                    push_run(
                                        write_runs,
                                        spec.binding,
                                        elem,
                                        ty,
                                        spec.stage_flags_raw,
                                        1,
                                        pos,
                                        1,
                                    );
                                }
                            }
                            if !wrote_zero {
                                let pos = img_infos.len();
                                img_infos.push(
                                    vk::DescriptorImageInfo::default()
                                        .sampler(dummy_sampler)
                                        .image_view(spec_dummy)
                                        .image_layout(vk::ImageLayout::GENERAL),
                                );
                                push_run(
                                    write_runs,
                                    spec.binding,
                                    0,
                                    ty,
                                    spec.stage_flags_raw,
                                    1,
                                    pos,
                                    1,
                                );
                            }
                        } else {
                            let live_opt = (!skip_live_check).then(|| {
                                live.get_or_insert_with(|| self.device.lock_live_handles())
                            });
                            let start = img_infos.len();
                            for i in 0..count {
                                let (raw_view, raw_sampler) = if is_extra_set {
                                    sep_tex
                                        .and_then(|slots| slots.get(&(i as usize)))
                                        .map_or((spec_dummy, dummy_sampler), |slot| {
                                            (slot.image_view, slot.sampler)
                                        })
                                } else {
                                    let b = spec.binding + i;
                                    tb.textures
                                        .get(&b)
                                        .map_or((spec_dummy, dummy_sampler), |&(v, s, _)| (v, s))
                                };
                                let view = if raw_view == vk::ImageView::null()
                                    || raw_view == dummy_view
                                    || raw_view == spec_dummy
                                {
                                    spec_dummy
                                } else if let Some(ref l) = live_opt {
                                    l.image_view_or(raw_view, spec_dummy)
                                } else {
                                    raw_view
                                };
                                let sampler = if raw_sampler == vk::Sampler::null()
                                    || raw_sampler == dummy_sampler
                                {
                                    dummy_sampler
                                } else if let Some(ref l) = live_opt {
                                    l.sampler_or_dummy(raw_sampler)
                                } else {
                                    raw_sampler
                                };
                                img_infos.push(
                                    vk::DescriptorImageInfo::default()
                                        .sampler(sampler)
                                        .image_view(view)
                                        .image_layout(vk::ImageLayout::GENERAL),
                                );
                            }
                            push_run(
                                write_runs,
                                spec.binding,
                                0,
                                ty,
                                spec.stage_flags_raw,
                                1,
                                start,
                                count as usize,
                            );
                        }
                    }
                    vk::DescriptorType::SAMPLED_IMAGE => {
                        let spec_dummy = self.device.dummy_image_view_for(spec.image_view_type());
                        if img_infos.capacity() == 0 {
                            img_infos.reserve(total_descs);
                        }
                        if sparse_extra && count > 1 {
                            let live = live.get_or_insert_with(|| self.device.lock_live_handles());
                            let mut wrote_zero = false;
                            if let Some(slots) = sep_tex {
                                for (&idx, slot) in slots.range(..(count as usize)) {
                                    if slot.image_view == vk::ImageView::null() {
                                        continue;
                                    }
                                    let Some(elem) = u32::try_from(idx).ok() else {
                                        continue;
                                    };
                                    if elem == 0 {
                                        wrote_zero = true;
                                    }
                                    let view = if slot.image_view == dummy_view
                                        || slot.image_view == spec_dummy
                                    {
                                        spec_dummy
                                    } else {
                                        live.image_view_or(slot.image_view, spec_dummy)
                                    };
                                    let pos = img_infos.len();
                                    img_infos.push(
                                        vk::DescriptorImageInfo::default()
                                            .image_view(view)
                                            .image_layout(vk::ImageLayout::GENERAL),
                                    );
                                    push_run(
                                        write_runs,
                                        spec.binding,
                                        elem,
                                        ty,
                                        spec.stage_flags_raw,
                                        1,
                                        pos,
                                        1,
                                    );
                                }
                            }
                            if !wrote_zero {
                                let pos = img_infos.len();
                                img_infos.push(
                                    vk::DescriptorImageInfo::default()
                                        .image_view(spec_dummy)
                                        .image_layout(vk::ImageLayout::GENERAL),
                                );
                                push_run(
                                    write_runs,
                                    spec.binding,
                                    0,
                                    ty,
                                    spec.stage_flags_raw,
                                    1,
                                    pos,
                                    1,
                                );
                            }
                        } else {
                            let live_opt = (!skip_live_check).then(|| {
                                live.get_or_insert_with(|| self.device.lock_live_handles())
                            });
                            let start = img_infos.len();
                            for i in 0..count {
                                let raw_view = if is_extra_set {
                                    sep_tex
                                        .and_then(|slots| slots.get(&(i as usize)))
                                        .map_or(spec_dummy, |slot| slot.image_view)
                                } else {
                                    let b = spec.binding + i;
                                    tb.textures.get(&b).map_or(spec_dummy, |&(v, _, _)| v)
                                };
                                let view = if raw_view == vk::ImageView::null()
                                    || raw_view == dummy_view
                                    || raw_view == spec_dummy
                                {
                                    spec_dummy
                                } else if let Some(ref l) = live_opt {
                                    l.image_view_or(raw_view, spec_dummy)
                                } else {
                                    raw_view
                                };
                                img_infos.push(
                                    vk::DescriptorImageInfo::default()
                                        .image_view(view)
                                        .image_layout(vk::ImageLayout::GENERAL),
                                );
                            }
                            push_run(
                                write_runs,
                                spec.binding,
                                0,
                                ty,
                                spec.stage_flags_raw,
                                1,
                                start,
                                count as usize,
                            );
                        }
                    }
                    vk::DescriptorType::SAMPLER => {
                        if img_infos.capacity() == 0 {
                            img_infos.reserve(total_descs);
                        }
                        if sparse_extra && count > 1 {
                            let live = live.get_or_insert_with(|| self.device.lock_live_handles());
                            let mut wrote_zero = false;
                            if let Some(slots) = sep_tex {
                                for (&idx, slot) in slots.range(..(count as usize)) {
                                    if slot.sampler == vk::Sampler::null() {
                                        continue;
                                    }
                                    let Some(elem) = u32::try_from(idx).ok() else {
                                        continue;
                                    };
                                    if elem == 0 {
                                        wrote_zero = true;
                                    }
                                    let sampler = if slot.sampler == dummy_sampler {
                                        dummy_sampler
                                    } else {
                                        live.sampler_or_dummy(slot.sampler)
                                    };
                                    let pos = img_infos.len();
                                    img_infos
                                        .push(vk::DescriptorImageInfo::default().sampler(sampler));
                                    push_run(
                                        write_runs,
                                        spec.binding,
                                        elem,
                                        ty,
                                        spec.stage_flags_raw,
                                        1,
                                        pos,
                                        1,
                                    );
                                }
                            }
                            if !wrote_zero {
                                let pos = img_infos.len();
                                img_infos.push(
                                    vk::DescriptorImageInfo::default().sampler(dummy_sampler),
                                );
                                push_run(
                                    write_runs,
                                    spec.binding,
                                    0,
                                    ty,
                                    spec.stage_flags_raw,
                                    1,
                                    pos,
                                    1,
                                );
                            }
                        } else {
                            let live_opt = (!skip_live_check).then(|| {
                                live.get_or_insert_with(|| self.device.lock_live_handles())
                            });
                            let start = img_infos.len();
                            for i in 0..count {
                                let raw_sampler = if is_extra_set {
                                    sep_tex
                                        .and_then(|slots| slots.get(&(i as usize)))
                                        .map_or(dummy_sampler, |slot| slot.sampler)
                                } else {
                                    let b = spec.binding + i;
                                    tb.textures.get(&b).map_or(dummy_sampler, |&(_, s, _)| s)
                                };
                                let sampler = if raw_sampler == vk::Sampler::null()
                                    || raw_sampler == dummy_sampler
                                {
                                    dummy_sampler
                                } else if let Some(ref l) = live_opt {
                                    l.sampler_or_dummy(raw_sampler)
                                } else {
                                    raw_sampler
                                };
                                img_infos.push(vk::DescriptorImageInfo::default().sampler(sampler));
                            }
                            push_run(
                                write_runs,
                                spec.binding,
                                0,
                                ty,
                                spec.stage_flags_raw,
                                1,
                                start,
                                count as usize,
                            );
                        }
                    }
                    vk::DescriptorType::STORAGE_IMAGE => {
                        let spec_dummy = self.device.dummy_image_view_for(spec.image_view_type());
                        if img_infos.capacity() == 0 {
                            img_infos.reserve(total_descs);
                        }
                        if sparse_extra && count > 1 {
                            let live = live.get_or_insert_with(|| self.device.lock_live_handles());
                            let mut wrote_zero = false;
                            if let Some(slots) = sep_img {
                                for (&idx, slot) in slots.range(..(count as usize)) {
                                    if slot.image_view == vk::ImageView::null() {
                                        continue;
                                    }
                                    let Some(elem) = u32::try_from(idx).ok() else {
                                        continue;
                                    };
                                    if elem == 0 {
                                        wrote_zero = true;
                                    }
                                    let view = if slot.image_view == dummy_view
                                        || slot.image_view == spec_dummy
                                    {
                                        spec_dummy
                                    } else {
                                        live.image_view_or(slot.image_view, spec_dummy)
                                    };
                                    let pos = img_infos.len();
                                    img_infos.push(
                                        vk::DescriptorImageInfo::default()
                                            .image_view(view)
                                            .image_layout(vk::ImageLayout::GENERAL),
                                    );
                                    push_run(
                                        write_runs,
                                        spec.binding,
                                        elem,
                                        ty,
                                        spec.stage_flags_raw,
                                        1,
                                        pos,
                                        1,
                                    );
                                }
                            }
                            if !wrote_zero {
                                let pos = img_infos.len();
                                img_infos.push(
                                    vk::DescriptorImageInfo::default()
                                        .image_view(spec_dummy)
                                        .image_layout(vk::ImageLayout::GENERAL),
                                );
                                push_run(
                                    write_runs,
                                    spec.binding,
                                    0,
                                    ty,
                                    spec.stage_flags_raw,
                                    1,
                                    pos,
                                    1,
                                );
                            }
                        } else {
                            let live_opt = (!skip_live_check).then(|| {
                                live.get_or_insert_with(|| self.device.lock_live_handles())
                            });
                            let start = img_infos.len();
                            for i in 0..count {
                                let raw_view = if is_extra_set {
                                    sep_img
                                        .and_then(|slots| slots.get(&(i as usize)))
                                        .map_or(spec_dummy, |slot| slot.image_view)
                                } else {
                                    let b = spec.binding + i;
                                    tb.images.get(&b).map_or(spec_dummy, |&(v, _)| v)
                                };
                                let view = if raw_view == vk::ImageView::null()
                                    || raw_view == dummy_view
                                    || raw_view == spec_dummy
                                {
                                    spec_dummy
                                } else if let Some(ref l) = live_opt {
                                    l.image_view_or(raw_view, spec_dummy)
                                } else {
                                    raw_view
                                };
                                img_infos.push(
                                    vk::DescriptorImageInfo::default()
                                        .image_view(view)
                                        .image_layout(vk::ImageLayout::GENERAL),
                                );
                            }
                            push_run(
                                write_runs,
                                spec.binding,
                                0,
                                ty,
                                spec.stage_flags_raw,
                                1,
                                start,
                                count as usize,
                            );
                        }
                    }
                    vk::DescriptorType::UNIFORM_TEXEL_BUFFER => {
                        if texel_views.capacity() == 0 {
                            texel_views.reserve(total_descs);
                        }
                        if sparse_extra && count > 1 {
                            let live = live.get_or_insert_with(|| self.device.lock_live_handles());
                            let mut wrote_zero = false;
                            if let Some(slots) = sep_tex {
                                for (&idx, slot) in slots.range(..(count as usize)) {
                                    if slot.buffer_view == vk::BufferView::null() {
                                        continue;
                                    }
                                    let Some(elem) = u32::try_from(idx).ok() else {
                                        continue;
                                    };
                                    if elem == 0 {
                                        wrote_zero = true;
                                    }
                                    let bv = if slot.buffer_view == dummy_bv {
                                        dummy_bv
                                    } else {
                                        live.buffer_view_or_dummy(slot.buffer_view)
                                    };
                                    let pos = texel_views.len();
                                    texel_views.push(bv);
                                    push_run(
                                        write_runs,
                                        spec.binding,
                                        elem,
                                        ty,
                                        spec.stage_flags_raw,
                                        2,
                                        pos,
                                        1,
                                    );
                                }
                            }
                            if !wrote_zero {
                                let pos = texel_views.len();
                                texel_views.push(dummy_bv);
                                push_run(
                                    write_runs,
                                    spec.binding,
                                    0,
                                    ty,
                                    spec.stage_flags_raw,
                                    2,
                                    pos,
                                    1,
                                );
                            }
                        } else {
                            let live_opt = (!skip_live_check).then(|| {
                                live.get_or_insert_with(|| self.device.lock_live_handles())
                            });
                            let start = texel_views.len();
                            for i in 0..count {
                                let raw_bv = if is_extra_set {
                                    sep_tex
                                        .and_then(|slots| slots.get(&(i as usize)))
                                        .map_or(dummy_bv, |slot| slot.buffer_view)
                                } else {
                                    let b = spec.binding + i;
                                    tb.texel_buffers.get(&b).map_or(dummy_bv, |t| t.view)
                                };
                                let bv = if raw_bv == vk::BufferView::null() || raw_bv == dummy_bv {
                                    dummy_bv
                                } else if let Some(ref l) = live_opt {
                                    l.buffer_view_or_dummy(raw_bv)
                                } else {
                                    raw_bv
                                };
                                texel_views.push(bv);
                            }
                            push_run(
                                write_runs,
                                spec.binding,
                                0,
                                ty,
                                spec.stage_flags_raw,
                                2,
                                start,
                                count as usize,
                            );
                        }
                    }
                    vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                        if texel_views.capacity() == 0 {
                            texel_views.reserve(total_descs);
                        }
                        if sparse_extra && count > 1 {
                            let live = live.get_or_insert_with(|| self.device.lock_live_handles());
                            let mut wrote_zero = false;
                            if let Some(slots) = sep_img {
                                for (&idx, slot) in slots.range(..(count as usize)) {
                                    if slot.buffer_view == vk::BufferView::null() {
                                        continue;
                                    }
                                    let Some(elem) = u32::try_from(idx).ok() else {
                                        continue;
                                    };
                                    if elem == 0 {
                                        wrote_zero = true;
                                    }
                                    let bv = if slot.buffer_view == dummy_bv {
                                        dummy_bv
                                    } else {
                                        live.buffer_view_or_dummy(slot.buffer_view)
                                    };
                                    let pos = texel_views.len();
                                    texel_views.push(bv);
                                    push_run(
                                        write_runs,
                                        spec.binding,
                                        elem,
                                        ty,
                                        spec.stage_flags_raw,
                                        2,
                                        pos,
                                        1,
                                    );
                                }
                            }
                            if !wrote_zero {
                                let pos = texel_views.len();
                                texel_views.push(dummy_bv);
                                push_run(
                                    write_runs,
                                    spec.binding,
                                    0,
                                    ty,
                                    spec.stage_flags_raw,
                                    2,
                                    pos,
                                    1,
                                );
                            }
                        } else {
                            let live_opt = (!skip_live_check).then(|| {
                                live.get_or_insert_with(|| self.device.lock_live_handles())
                            });
                            let start = texel_views.len();
                            for i in 0..count {
                                let raw_bv = if is_extra_set {
                                    sep_img
                                        .and_then(|slots| slots.get(&(i as usize)))
                                        .map_or(dummy_bv, |slot| slot.buffer_view)
                                } else {
                                    let b = spec.binding + i;
                                    tb.image_buffers
                                        .get(&b)
                                        .or_else(|| tb.texel_buffers.get(&b))
                                        .map_or(dummy_bv, |t| t.view)
                                };
                                let bv = if raw_bv == vk::BufferView::null() || raw_bv == dummy_bv {
                                    dummy_bv
                                } else if let Some(ref l) = live_opt {
                                    l.buffer_view_or_dummy(raw_bv)
                                } else {
                                    raw_bv
                                };
                                texel_views.push(bv);
                            }
                            push_run(
                                write_runs,
                                spec.binding,
                                0,
                                ty,
                                spec.stage_flags_raw,
                                2,
                                start,
                                count as usize,
                            );
                        }
                    }
                    _ => {}
                }
            }
            // Release any acquired live-handle lock before Vulkan descriptor calls.
            drop(live);

            let make_write = |&(binding, _, dst_elem, ty, _, kind, start, len, _): &(
                u32,
                u32,
                u32,
                vk::DescriptorType,
                u32,
                u8,
                usize,
                usize,
                bool,
            )| {
                let base = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding)
                    .dst_array_element(dst_elem)
                    .descriptor_type(ty);
                match kind {
                    0 => base.buffer_info(&buf_infos[start..start + len]),
                    1 => base.image_info(&img_infos[start..start + len]),
                    _ => base.texel_buffer_view(&texel_views[start..start + len]),
                }
            };
            let mut stack_writes = [vk::WriteDescriptorSet::default(); MAX_STACK_WRITES];
            let heap_writes: Vec<vk::WriteDescriptorSet>;
            let buffers_only = img_infos.is_empty() && texel_views.is_empty();
            // Earlier pushes under the same layout stay in effect, so push only the
            // bindings whose buffer range changed (usually one per-draw UBO).
            let push_changes_only = set0_still_pushed
                && buffers_only
                && specs.len() == buf_infos.len()
                && specs.len() <= MAX_STACK_WRITES
                && rec.pushed_set0_buffers(bind_point).len() == buf_infos.len();
            let writes: &[vk::WriteDescriptorSet] = if push_changes_only {
                let pushed = rec.pushed_set0_buffers(bind_point);
                let mut changed = 0;
                for ((spec, new), old) in specs.iter().zip(buf_infos.iter()).zip(pushed.iter()) {
                    if new.buffer != old.buffer
                        || new.offset != old.offset
                        || new.range != old.range
                    {
                        stack_writes[changed] = vk::WriteDescriptorSet::default()
                            .dst_binding(spec.binding)
                            .descriptor_type(spec.descriptor_type())
                            .buffer_info(std::slice::from_ref(new));
                        changed += 1;
                    }
                }
                &stack_writes[..changed]
            } else if write_runs.len() <= stack_writes.len() {
                for (dst, run) in stack_writes.iter_mut().zip(write_runs.iter()) {
                    *dst = make_write(run);
                }
                &stack_writes[..write_runs.len()]
            } else {
                heap_writes = write_runs.iter().map(make_write).collect();
                &heap_writes
            };

            if use_push {
                if let (Some(push_desc), false) = (push_desc_loader, writes.is_empty()) {
                    // SAFETY: `cmd` is recording; set 0 of `layout_entry.pipeline_layout`
                    // was created with `PUSH_DESCRIPTOR_KHR` and all backing arrays outlive
                    // `cmd_push_descriptor_set`.
                    unsafe {
                        push_desc.cmd_push_descriptor_set(
                            cmd,
                            bind_point,
                            layout_entry.pipeline_layout,
                            0,
                            writes,
                        );
                    }
                }
                let pushed = rec.pushed_set0_buffers(bind_point);
                pushed.clear();
                if buffers_only {
                    pushed.extend_from_slice(buf_infos);
                }
            } else {
                if !writes.is_empty() {
                    // SAFETY: `set` was allocated from the active slot's pool and
                    // all backing arrays outlive `update_descriptor_sets`.
                    unsafe { dev.update_descriptor_sets(writes, &[]) };
                }
                if let Some(key) = persistent_extra_key {
                    rec.record_persistent_extra_refs(&self.device, key, img_infos, texel_views);
                } else if let Some(key) = inline_cache_key {
                    if is_persistent_eligible {
                        rec.record_persistent_refs(
                            &self.device,
                            key,
                            img_infos,
                            texel_views,
                            buf_infos,
                        );
                        if use_alt_slot {
                            rec.insert_persistent_set_alt(key, set);
                        } else {
                            rec.insert_persistent_set(key, set);
                        }
                    } else if use_alt_slot {
                        rec.insert_cached_inline_set_alt(key, set);
                    } else {
                        rec.insert_cached_inline_set(key, set);
                    }
                }
                if rec.should_bind_descriptor_set(
                    bind_point,
                    layout_entry.pipeline_layout,
                    set_idx,
                    set,
                ) {
                    let sets = [set];
                    // SAFETY: `cmd` is recording; `set` matches `layout_entry.set_layouts[set_idx]`.
                    unsafe {
                        dev.cmd_bind_descriptor_sets(
                            cmd,
                            bind_point,
                            layout_entry.pipeline_layout,
                            u32::try_from(set_idx).unwrap_or(0),
                            &sets,
                            &[],
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Unified batched graphics draw path for direct, indexed, indirect, and
    /// indirect-count draws.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn execute_draw(&self, kind: &DrawKind) {
        if self.device.is_shutting_down() {
            return;
        }
        let prof = ryujinx_common::performance_counter::perf_prof::enabled();
        let draw_t0 = prof.then(std::time::Instant::now);
        // 1. Borrow pipeline state directly without cloning its HashMaps/Vecs.
        let mut state = self.state.lock();

        if !state.modules.iter().any(|(s, _)| *s == ShaderStage::Vertex) {
            return;
        }
        match kind {
            DrawKind::Direct {
                vertex_count,
                instance_count,
                ..
            } if *vertex_count == 0 || *instance_count == 0 => {
                return;
            }
            DrawKind::Indexed {
                index_count,
                instance_count,
                ..
            } if *index_count == 0 || *instance_count == 0 => {
                return;
            }
            DrawKind::IndirectCount { max_draw_count, .. }
            | DrawKind::IndexedIndirectCount { max_draw_count, .. }
                if *max_draw_count == 0 =>
            {
                return;
            }
            _ => {}
        }

        // 2. Fetch cached render pass, framebuffer, and pipeline layout.
        //    Fast path: reuse validated target while render targets and device
        //    `live_handles_gen` are unchanged (zero `live_handles` / `rp_cache` locks).
        let fb_gen = self.device.live_handles_gen();
        state.ensure_live_handles_validated(&self.device, fb_gen, false);
        let gen_mask = state.general_subpass_mask();
        let cached_target = state.cached_fb.filter(|&(cached_gen, cached_rp, _, _)| {
            cached_gen == fb_gen && cached_rp.general_subpass_mask == gen_mask
        });
        let (rp_key, extent, target) = if let Some((_, rp_key, extent, target)) = cached_target {
            (rp_key, extent, target)
        } else {
            state.cached_fb = None;
            let Some((rp_key, fb_key, extent, _)) = state.framebuffer_spec(&self.device, gen_mask)
            else {
                return;
            };
            let target = self
                .get_render_pass_target(rp_key, fb_key, extent)
                .expect("cached render pass / framebuffer");
            state.cached_fb = Some((fb_gen, rp_key, extent, target));
            (rp_key, extent, target)
        };
        let layout_entry = self
            .resolve_pipeline_layout(&state, vk::ShaderStageFlags::ALL_GRAPHICS)
            .expect("cached graphics pipeline layout");

        // 3. Snapshot current & retired submission ids lock-free, reserve
        //    ring-buffered counter query slots BEFORE locking the recorder, and
        //    resolve all buffer handles outside the recorder lock so `buffers`
        //    and `recorder` never nest.
        if self.device.strict_flush_pending_fast() {
            self.device
                .recorder()
                .flush_strict_sync_before_draw(&self.device, &target);
        }
        let sub_id = self.device.current_submission_id_fast();
        let retired = self.device.retired_submission_id_fast();
        let batched_queries = self.counters.begin_batched_draw(state.tf_active, sub_id);
        let topology = state
            .topology
            .unwrap_or(vk::PrimitiveTopology::TRIANGLE_LIST);
        let primitive_restart = state.primitive_restart
            && matches!(
                kind,
                DrawKind::Indexed { .. }
                    | DrawKind::IndexedIndirect { .. }
                    | DrawKind::IndexedIndirectCount { .. }
            );
        // The guest always programs 16 viewports, but without a viewport-selecting
        // shader stage only the first one is ever used.
        let vp_count = if state.program_uses_viewport_index {
            state.viewports.len().max(state.scissors.len()).clamp(1, 16)
        } else {
            1
        };
        let vp_count_u32 = u32::try_from(vp_count).unwrap_or(1);
        let pso_gen = self.device.pso_evict_gen();
        let eds1 = self.device.extended_dynamic_state_supported();
        let eds2 = self.device.extended_dynamic_state2_supported();
        let topo_key = if eds1 {
            match topology {
                vk::PrimitiveTopology::LINE_STRIP => vk::PrimitiveTopology::LINE_LIST,
                vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY => {
                    vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY
                }
                vk::PrimitiveTopology::TRIANGLE_STRIP | vk::PrimitiveTopology::TRIANGLE_FAN => {
                    vk::PrimitiveTopology::TRIANGLE_LIST
                }
                vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY => {
                    vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY
                }
                other => other,
            }
        } else {
            topology
        };
        let restart_key = if eds2 { false } else { primitive_restart };
        let pso_cache_hit = state.cached_pso.is_some_and(
            |(cached_gen, cached_topo, cached_restart, cached_vp, _)| {
                cached_gen == pso_gen
                    && cached_topo == topo_key
                    && cached_restart == restart_key
                    && cached_vp == vp_count_u32
            },
        );
        // With all remaining state dynamic, a content fingerprint finds pipelines
        // compiled earlier without rebuilding their full key.
        let pso_fingerprint = if !pso_cache_hit && eds1 && eds2 {
            Some(state.pso_fingerprint(
                &rp_key,
                layout_entry.pipeline_layout,
                topo_key,
                vp_count_u32,
            ))
        } else {
            None
        };
        let mut ready_pso = if pso_cache_hit {
            state.cached_pso.map(|(_, _, _, _, pipe)| pipe)
        } else if let Some(fingerprint) = pso_fingerprint {
            state.front_pso(pso_gen, fingerprint)
        } else {
            None
        };

        // If this draw's shader dereferences raw `PhysicalStorageBuffer` (BDA)
        // pointers and any mid-render-pass mirror targeting a BDA-exposed buffer
        // is pending, drain mirrors into canonical `VkBuffer`s ONCE before
        // resolving bindings so BDA reads see up-to-date memory while non-BDA
        // UBO/VB mirrors never shatter open render passes.
        if state.program_uses_bda && self.device.has_bda_deferred_mirrors_fast() {
            self.device.end_render_pass_reason(5);
        }

        let mut scratch = self.scratch.lock();
        let rbuf_t0 = prof.then(std::time::Instant::now);
        self.resolve_buffers_or_drain(
            &state,
            kind,
            false,
            sub_id,
            retired,
            ready_pso.is_none(),
            &mut scratch.resolved,
        );
        if ready_pso.is_some() && scratch.resolved.vb_unresolved {
            // The ready pipeline fetches from a vertex buffer that is gone: build
            // one that reads those attributes from the zero buffer instead.
            ready_pso = None;
            self.resolve_buffers_or_drain(
                &state,
                kind,
                false,
                sub_id,
                retired,
                true,
                &mut scratch.resolved,
            );
        }
        if let Some(t0) = rbuf_t0 {
            ryujinx_common::performance_counter::perf_prof::record_vk_resolve_buf(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }

        // Bail cleanly if an indexed/indirect draw lacks its required buffer,
        // rolling back the reserved query slots so no unwritten slot is waited on.
        let missing_buf = match &kind {
            DrawKind::Indexed { .. } => scratch.resolved.index_buffer.is_none(),
            DrawKind::Indirect { .. } => scratch.resolved.indirect_buffer.is_none(),
            DrawKind::IndexedIndirect { .. } => {
                scratch.resolved.index_buffer.is_none()
                    || scratch.resolved.indirect_buffer.is_none()
            }
            DrawKind::IndirectCount { .. } => {
                scratch.resolved.indirect_buffer.is_none()
                    || scratch.resolved.count_buffer.is_none()
            }
            DrawKind::IndexedIndirectCount { .. } => {
                scratch.resolved.index_buffer.is_none()
                    || scratch.resolved.indirect_buffer.is_none()
                    || scratch.resolved.count_buffer.is_none()
            }
            DrawKind::Direct { .. } => false,
        };
        if missing_buf {
            self.counters.cancel_batched_draw(&batched_queries);
            return;
        }

        // 4b. Pre-build quad-to-triangle index buffer (outside recorder lock)
        //     when emulating Vulkan-unsupported `PrimitiveTopology::Quads`.
        let is_quads = state.raw_topology == Some(PrimitiveTopology::Quads);
        let mut direct_quad_ib: Option<(vk::Buffer, u32)> = None;
        let mut indexed_quad_ib: Option<IndexedQuadBuffer> = None;
        if is_quads {
            match *kind {
                DrawKind::Direct { vertex_count, .. } => {
                    let quads = vertex_count / 4;
                    if quads == 0 {
                        self.counters.cancel_batched_draw(&batched_queries);
                        return;
                    }
                    let Some(ib) = self.ensure_quad_index_buffer(quads, sub_id) else {
                        self.counters.cancel_batched_draw(&batched_queries);
                        return;
                    };
                    direct_quad_ib = Some((ib, quads * 6));
                }
                DrawKind::Indexed {
                    index_count,
                    first_index,
                    ..
                } => {
                    let Some((range, idx_ty)) = state.index_buffer else {
                        self.counters.cancel_batched_draw(&batched_queries);
                        return;
                    };
                    let Some(conv) = self.build_indexed_quad_buffer(
                        range,
                        idx_ty,
                        first_index,
                        index_count,
                        &mut scratch.quad_raw_scratch,
                    ) else {
                        self.counters.cancel_batched_draw(&batched_queries);
                        return;
                    };
                    indexed_quad_ib = Some(conv);
                }
                _ => {}
            }
        }

        // 5. Compile or look up the graphics `VkPipeline` if none was ready.
        let (vk_pipeline, retired_pipes) = if let Some(ready) = ready_pso {
            if !pso_cache_hit {
                state.cached_pso = Some((pso_gen, topo_key, restart_key, vp_count_u32, ready));
            }
            (Some(ready), Vec::new())
        } else {
            let color_blends =
                std::array::from_fn(|i| ColorBlendAttachmentKey::from_blend(&state.blends[i]));
            let pso_key = make_graphics_pipeline_key(
                state.program_id,
                layout_entry.pipeline_layout,
                rp_key,
                topology,
                primitive_restart,
                state.patch_control_points,
                std::mem::take(&mut scratch.resolved.vb_bindings),
                std::mem::take(&mut scratch.resolved.attrib_keys),
                &state.rasterizer,
                &state.depth_stencil,
                state.logic_op_enable,
                state.logic_op,
                state.alpha_to_coverage_enable,
                state.alpha_to_one_enable,
                color_blends,
                vp_count_u32,
            );
            let mut cache = self.device.pso_cache();
            let pipe = match cache.get_or_create_graphics_optional(
                &self.device,
                pso_key,
                &GraphicsPipelineCreateInputs {
                    stages: &state.modules,
                    render_pass: target.render_pass,
                },
            ) {
                Ok(p) => p,
                Err(e) => {
                    tracing::error!(
                        "graphics pipeline creation failed (program_id={}): {e}",
                        state.program_id
                    );
                    None
                }
            };
            let retired = cache.drain_retired();
            drop(cache);
            // A pipeline built around a missing vertex buffer is only right for
            // this draw; everything else can be reused by later draws.
            state.cached_pso = pipe
                .filter(|_| !scratch.resolved.vb_unresolved)
                .map(|p| (pso_gen, topo_key, restart_key, vp_count_u32, p));
            if let (Some((.., p)), Some(fingerprint)) = (state.cached_pso, pso_fingerprint) {
                state.pso_front.insert(fingerprint, p);
            }
            (pipe, retired)
        };

        // 6. Record into the batched command buffer.
        let dev = self.device.device();
        let tf_ext = self.device.transform_feedback_loader();
        let mut rec = self.device.recorder();
        for res in retired_pipes {
            rec.defer_drop(&self.device, res, 0);
        }

        // Optional async skip-draw mode: shader library is compiling off-thread.
        let Some(vk_pipeline) = vk_pipeline else {
            drop(rec);
            self.counters.cancel_batched_draw(&batched_queries);
            return;
        };

        let est_uab =
            Self::estimated_uab_descriptors(&rec, &layout_entry, &state.gfx, &scratch.resolved);
        if est_uab > 0 {
            rec.ensure_uab_headroom(&self.device, est_uab)
                .expect("ensure UAB descriptor heap headroom");
        }

        if !batched_queries.resets().is_empty() {
            rec.end_render_pass_reason(&self.device, 6);
            let (_, cmd) = rec
                .ensure_recording(&self.device)
                .expect("ensure recording");
            for &(pool, first, count) in batched_queries.resets() {
                // SAFETY: `cmd` is recording outside a render pass; range covers chunk in `pool`.
                unsafe { dev.cmd_reset_query_pool(cmd, pool, first, count) };
                rec.note_occ_chunk_reset(pool, first, count);
            }
        }

        // Order prior transform-feedback counter writes before resuming TF append.
        let tf_resume = state.tf_active
            && state.tf_has_counter_data
            && !scratch.resolved.tf_buffers.is_empty()
            && self.device.transform_feedback_loader().is_some();
        if tf_resume {
            if let Some((cbuf, _)) = &self.tf_counter_buf {
                rec.end_render_pass(&self.device);
                let (_, cmd) = rec
                    .ensure_recording(&self.device)
                    .expect("ensure recording");
                let barrier = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT)
                    .dst_access_mask(vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_READ_EXT)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(*cbuf)
                    .offset(0)
                    .size(64);
                // SAFETY: `cmd` is recording outside a render pass.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT,
                        vk::PipelineStageFlags::DRAW_INDIRECT,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[barrier],
                        &[],
                    );
                }
            }
        }

        let (_, cmd) = rec
            .begin_render_pass(&self.device, target)
            .expect("begin cached render pass");

        if rec.bound_graphics_pipeline() != Some(vk_pipeline) {
            // SAFETY: `cmd` is inside a compatible render pass; `vk_pipeline` is cached.
            unsafe { dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, vk_pipeline) };
            rec.set_bound_graphics_pipeline(vk_pipeline);
        }

        // Emit only changed dynamic states matching the bound pipeline's dynamic set.
        let has_ds = rp_key.has_depth_stencil();
        let dyn_key = (
            (state.dyn_state_gen << 1) | u64::from(vp_count > 1),
            has_ds,
            topology,
            primitive_restart,
            extent,
        );
        if rec.bound_graphics_dyn_key() != Some(dyn_key) {
            let bias = state.rasterizer.depth_bias;
            let topology_supports_restart =
                if self.device.primitive_topology_list_restart_supported() {
                    self.device
                        .primitive_topology_patch_list_restart_supported()
                        || topology != vk::PrimitiveTopology::PATCH_LIST
                } else {
                    matches!(
                        topology,
                        vk::PrimitiveTopology::LINE_STRIP
                            | vk::PrimitiveTopology::TRIANGLE_STRIP
                            | vk::PrimitiveTopology::TRIANGLE_FAN
                            | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY
                            | vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
                    )
                };
            let sf = state.depth_stencil.stencil_front;
            let sb = state.depth_stencil.stencil_back;
            // Clamp every scissor to the active framebuffer `extent` to satisfy
            // Vulkan §8.4 (`renderArea` containment): Maxwell disabled-scissor
            // defaults (`0xffff x 0xffff`) or oversized guest scissors would
            // otherwise allow fragments past the color target width and trigger
            // NVIDIA Turing/Ampere `Xid 13: WIDTH CT Violation` (`DEVICE_LOST`).
            let default_vp = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let default_sc = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            };
            let mut viewports = [default_vp; 16];
            let mut scissors = [default_sc; 16];
            for i in 0..vp_count {
                if let Some(&vp) = state.viewports.get(i).or_else(|| state.viewports.last()) {
                    viewports[i] = vp;
                }
                if let Some(&sc) = state.scissors.get(i).or_else(|| state.scissors.last()) {
                    scissors[i] = clamp_scissor_to_extent(sc, extent);
                }
            }
            let mut vp_bits = [[0u32; 6]; 16];
            let mut sc_rects = [vk::Rect2D::default(); 16];
            for i in 0..vp_count {
                let v = viewports[i];
                vp_bits[i] = [
                    v.x.to_bits(),
                    v.y.to_bits(),
                    v.width.to_bits(),
                    v.height.to_bits(),
                    v.min_depth.to_bits(),
                    v.max_depth.to_bits(),
                ];
                sc_rects[i] = scissors[i];
            }
            let bias_const = bias.map_or(0.0, |b| b.constant_factor);
            let bias_clamp = bias.map_or(0.0, |b| b.clamp);
            let bias_slope = bias.map_or(0.0, |b| b.slope_factor);
            let cur_dyn = BoundDynamicGraphicsState {
                vp_count: u8::try_from(vp_count).unwrap_or(1),
                viewports: vp_bits,
                scissors: sc_rects,
                depth_bias: [
                    bias_const.to_bits(),
                    bias_clamp.to_bits(),
                    bias_slope.to_bits(),
                ],
                depth_bias_enable: bias.is_some(),
                discard: state.rasterizer.discard,
                cull_mode_raw: state.rasterizer.cull_mode.as_raw(),
                front_face_raw: state.rasterizer.front_face.as_raw(),
                topology_raw: topology.as_raw(),
                depth_test: state.depth_stencil.depth_test && has_ds,
                depth_write: state.depth_stencil.depth_write && has_ds,
                depth_compare_raw: state.depth_stencil.depth_compare.as_raw(),
                stencil_test: state.depth_stencil.stencil_test && has_ds,
                stencil_front_ops: [
                    sf.fail_op.as_raw(),
                    sf.pass_op.as_raw(),
                    sf.depth_fail_op.as_raw(),
                    sf.compare_op.as_raw(),
                ],
                stencil_back_ops: [
                    sb.fail_op.as_raw(),
                    sb.pass_op.as_raw(),
                    sb.depth_fail_op.as_raw(),
                    sb.compare_op.as_raw(),
                ],
                stencil_front_vals: [sf.compare_mask, sf.write_mask, sf.reference],
                stencil_back_vals: [sb.compare_mask, sb.write_mask, sb.reference],
                primitive_restart: primitive_restart && topology_supports_restart,
                blend_constant: [
                    state.blend_constant[0].to_bits(),
                    state.blend_constant[1].to_bits(),
                    state.blend_constant[2].to_bits(),
                    state.blend_constant[3].to_bits(),
                ],
            };
            let prev_dyn = rec.bound_graphics_dyn().copied();
            if prev_dyn != Some(cur_dyn) {
                let force_all = prev_dyn.is_none();
                let force_non_discard = prev_dyn.is_none_or(|p| p.discard);
                // SAFETY: `cmd` is recording; bound graphics pipeline enables these dynamic states.
                unsafe {
                    if prev_dyn.is_none_or(|p| {
                        p.vp_count != cur_dyn.vp_count || p.viewports != cur_dyn.viewports
                    }) {
                        dev.cmd_set_viewport(cmd, 0, &viewports[..vp_count]);
                    }
                    if prev_dyn.is_none_or(|p| {
                        p.vp_count != cur_dyn.vp_count || p.scissors != cur_dyn.scissors
                    }) {
                        dev.cmd_set_scissor(cmd, 0, &scissors[..vp_count]);
                    }
                    if prev_dyn.is_none_or(|p| p.depth_bias != cur_dyn.depth_bias) {
                        dev.cmd_set_depth_bias(cmd, bias_const, bias_clamp, bias_slope);
                    }
                    if let Some(eds1) = self.device.extended_dynamic_state_loader() {
                        if prev_dyn.is_none_or(|p| p.cull_mode_raw != cur_dyn.cull_mode_raw) {
                            eds1.cmd_set_cull_mode(cmd, state.rasterizer.cull_mode);
                        }
                        if prev_dyn.is_none_or(|p| p.front_face_raw != cur_dyn.front_face_raw) {
                            eds1.cmd_set_front_face(cmd, state.rasterizer.front_face);
                        }
                        if prev_dyn.is_none_or(|p| p.topology_raw != cur_dyn.topology_raw) {
                            eds1.cmd_set_primitive_topology(cmd, topology);
                        }
                        if !cur_dyn.discard {
                            if force_non_discard
                                || prev_dyn.is_none_or(|p| p.depth_test != cur_dyn.depth_test)
                            {
                                eds1.cmd_set_depth_test_enable(cmd, cur_dyn.depth_test);
                            }
                            if force_non_discard
                                || prev_dyn.is_none_or(|p| p.depth_write != cur_dyn.depth_write)
                            {
                                eds1.cmd_set_depth_write_enable(cmd, cur_dyn.depth_write);
                            }
                            if force_non_discard
                                || prev_dyn.is_none_or(|p| {
                                    p.depth_compare_raw != cur_dyn.depth_compare_raw
                                })
                            {
                                eds1.cmd_set_depth_compare_op(
                                    cmd,
                                    state.depth_stencil.depth_compare,
                                );
                            }
                            if force_all || force_non_discard {
                                eds1.cmd_set_depth_bounds_test_enable(cmd, false);
                            }
                            if force_non_discard
                                || prev_dyn.is_none_or(|p| p.stencil_test != cur_dyn.stencil_test)
                            {
                                eds1.cmd_set_stencil_test_enable(cmd, cur_dyn.stencil_test);
                            }
                            if force_non_discard
                                || prev_dyn.is_none_or(|p| {
                                    p.stencil_front_ops != cur_dyn.stencil_front_ops
                                })
                            {
                                eds1.cmd_set_stencil_op(
                                    cmd,
                                    vk::StencilFaceFlags::FRONT,
                                    sf.fail_op,
                                    sf.pass_op,
                                    sf.depth_fail_op,
                                    sf.compare_op,
                                );
                            }
                            if force_non_discard
                                || prev_dyn
                                    .is_none_or(|p| p.stencil_back_ops != cur_dyn.stencil_back_ops)
                            {
                                eds1.cmd_set_stencil_op(
                                    cmd,
                                    vk::StencilFaceFlags::BACK,
                                    sb.fail_op,
                                    sb.pass_op,
                                    sb.depth_fail_op,
                                    sb.compare_op,
                                );
                            }
                        }
                    }
                    if let Some(eds2) = self.device.extended_dynamic_state2_loader() {
                        if prev_dyn.is_none_or(|p| p.depth_bias_enable != cur_dyn.depth_bias_enable)
                        {
                            eds2.cmd_set_depth_bias_enable(cmd, cur_dyn.depth_bias_enable);
                        }
                        if prev_dyn.is_none_or(|p| p.primitive_restart != cur_dyn.primitive_restart)
                        {
                            eds2.cmd_set_primitive_restart_enable(cmd, cur_dyn.primitive_restart);
                        }
                    }
                    if !cur_dyn.discard {
                        if force_non_discard
                            || prev_dyn.is_none_or(|p| p.blend_constant != cur_dyn.blend_constant)
                        {
                            dev.cmd_set_blend_constants(cmd, &state.blend_constant);
                        }
                        if force_non_discard
                            || prev_dyn.is_none_or(|p| {
                                p.stencil_front_vals[0] != cur_dyn.stencil_front_vals[0]
                            })
                        {
                            dev.cmd_set_stencil_compare_mask(
                                cmd,
                                vk::StencilFaceFlags::FRONT,
                                sf.compare_mask,
                            );
                        }
                        if force_non_discard
                            || prev_dyn.is_none_or(|p| {
                                p.stencil_back_vals[0] != cur_dyn.stencil_back_vals[0]
                            })
                        {
                            dev.cmd_set_stencil_compare_mask(
                                cmd,
                                vk::StencilFaceFlags::BACK,
                                sb.compare_mask,
                            );
                        }
                        if force_non_discard
                            || prev_dyn.is_none_or(|p| {
                                p.stencil_front_vals[1] != cur_dyn.stencil_front_vals[1]
                            })
                        {
                            dev.cmd_set_stencil_write_mask(
                                cmd,
                                vk::StencilFaceFlags::FRONT,
                                sf.write_mask,
                            );
                        }
                        if force_non_discard
                            || prev_dyn.is_none_or(|p| {
                                p.stencil_back_vals[1] != cur_dyn.stencil_back_vals[1]
                            })
                        {
                            dev.cmd_set_stencil_write_mask(
                                cmd,
                                vk::StencilFaceFlags::BACK,
                                sb.write_mask,
                            );
                        }
                        if force_non_discard
                            || prev_dyn.is_none_or(|p| {
                                p.stencil_front_vals[2] != cur_dyn.stencil_front_vals[2]
                            })
                        {
                            dev.cmd_set_stencil_reference(
                                cmd,
                                vk::StencilFaceFlags::FRONT,
                                sf.reference,
                            );
                        }
                        if force_non_discard
                            || prev_dyn.is_none_or(|p| {
                                p.stencil_back_vals[2] != cur_dyn.stencil_back_vals[2]
                            })
                        {
                            dev.cmd_set_stencil_reference(
                                cmd,
                                vk::StencilFaceFlags::BACK,
                                sb.reference,
                            );
                        }
                    }
                }
            }
            rec.set_bound_graphics_dyn(&cur_dyn, dyn_key);
        }

        // Bind descriptor sets from per-slot recycled descriptor pools.
        let desc_t0 = prof.then(std::time::Instant::now);
        self.bind_descriptor_sets(
            &mut rec,
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            &layout_entry,
            &state,
            &mut scratch,
        )
        .expect("bind graphics descriptor sets");
        if let Some(t0) = desc_t0 {
            ryujinx_common::performance_counter::perf_prof::record_vk_bind_desc(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        let resolved = &scratch.resolved;

        // Bind the vertex buffers that changed, coalesced into contiguous runs.
        if let Some(changed) = rec.changed_vertex_buffers(&resolved.vertex_buffers) {
            let vbs = &resolved.vertex_buffers[changed];
            let mut idx = 0;
            while idx < vbs.len() {
                let first_slot = vbs[idx].0;
                let mut bufs = [vk::Buffer::null(); 17];
                let mut offs = [0u64; 17];
                let mut run = 0usize;
                while idx < vbs.len()
                    && run < bufs.len()
                    && vbs[idx].0 == first_slot + u32::try_from(run).unwrap_or(u32::MAX)
                {
                    bufs[run] = vbs[idx].1;
                    offs[run] = vbs[idx].2;
                    run += 1;
                    idx += 1;
                }
                // SAFETY: all buffers are live and marked for this submission.
                unsafe {
                    dev.cmd_bind_vertex_buffers(cmd, first_slot, &bufs[..run], &offs[..run]);
                }
            }
        }

        // Bind index buffer (deduplicated when identical to currently bound IB).
        let mut indexed_quad_count: Option<u32> = None;
        if let Some((buf, _)) = direct_quad_ib {
            if rec.should_bind_index_buffer(buf, 0, vk::IndexType::UINT32) {
                // SAFETY: `buf` is cached in `self.quad_ib` and marked for this submission.
                unsafe { dev.cmd_bind_index_buffer(cmd, buf, 0, vk::IndexType::UINT32) };
            }
        } else if let Some((buf, off, count, transient)) = indexed_quad_ib.take() {
            if rec.should_bind_index_buffer(buf, off, vk::IndexType::UINT32) {
                // SAFETY: `buf` is either the persistent quad ring or deferred below.
                unsafe { dev.cmd_bind_index_buffer(cmd, buf, off, vk::IndexType::UINT32) };
            }
            if let Some((alloc, byte_weight)) = transient {
                rec.defer_drop(
                    &self.device,
                    crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                    byte_weight,
                );
            }
            indexed_quad_count = Some(count);
        } else if let Some((buf, offset, idx_ty)) = resolved.index_buffer {
            if rec.should_bind_index_buffer(buf, offset, idx_ty) {
                // SAFETY: `buf` is live and marked for this submission.
                unsafe { dev.cmd_bind_index_buffer(cmd, buf, offset, idx_ty) };
            }
        }

        // Begin counter queries.
        for q in batched_queries.queries() {
            let flags = if q.precise {
                vk::QueryControlFlags::PRECISE
            } else {
                vk::QueryControlFlags::empty()
            };
            if q.indexed {
                if let Some(tf) = tf_ext {
                    // SAFETY: `cmd` is recording; query slot was reset before RP.
                    unsafe { (tf.fp().cmd_begin_query_indexed_ext)(cmd, q.pool, q.slot, flags, 0) };
                }
            } else {
                // SAFETY: `cmd` is recording; query slot was reset before RP.
                unsafe { dev.cmd_begin_query(cmd, q.pool, q.slot, flags) };
            }
        }

        // Begin transform feedback if active and supported.
        let use_tf = !resolved.tf_buffers.is_empty() && tf_ext.is_some();
        let tf_counter_count = resolved.tf_buffers.len().min(4);
        let tf_cbufs = self.tf_counter_buf.as_ref().map(|(b, _)| [*b; 4]);
        let tf_coffs: [vk::DeviceSize; 4] = [0, 16, 32, 48];
        if use_tf {
            if let Some(tf) = tf_ext {
                let bufs: Vec<vk::Buffer> =
                    resolved.tf_buffers.iter().map(|&(b, _, _)| b).collect();
                let offs: Vec<vk::DeviceSize> =
                    resolved.tf_buffers.iter().map(|&(_, o, _)| o).collect();
                let sizes: Vec<vk::DeviceSize> =
                    resolved.tf_buffers.iter().map(|&(_, _, s)| s).collect();
                let count = u32::try_from(bufs.len()).unwrap_or(0);
                // SAFETY: TF buffers are live and created with TRANSFORM_FEEDBACK_BUFFER_EXT.
                unsafe {
                    (tf.fp().cmd_bind_transform_feedback_buffers_ext)(
                        cmd,
                        0,
                        count,
                        bufs.as_ptr(),
                        offs.as_ptr(),
                        sizes.as_ptr(),
                    );
                    if state.tf_has_counter_data {
                        if let Some(ref cbufs) = tf_cbufs {
                            (tf.fp().cmd_begin_transform_feedback_ext)(
                                cmd,
                                0,
                                u32::try_from(tf_counter_count).unwrap_or(0),
                                cbufs.as_ptr(),
                                tf_coffs.as_ptr(),
                            );
                        } else {
                            (tf.fp().cmd_begin_transform_feedback_ext)(
                                cmd,
                                0,
                                0,
                                std::ptr::null(),
                                std::ptr::null(),
                            );
                        }
                    } else {
                        (tf.fp().cmd_begin_transform_feedback_ext)(
                            cmd,
                            0,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                        );
                    }
                }
            }
        }

        // Begin hardware conditional rendering inside the active subpass if armed.
        let predicate = self.begin_predicate(&rec, cmd);

        // Emit draw command.
        // SAFETY: pipeline, descriptors, vertex/index/indirect buffers are bound inside an active RP.
        unsafe {
            match *kind {
                DrawKind::Direct {
                    vertex_count,
                    instance_count,
                    first_vertex,
                    first_instance,
                } => {
                    if let Some((_, quad_indices)) = direct_quad_ib {
                        dev.cmd_draw_indexed(
                            cmd,
                            quad_indices,
                            instance_count,
                            0,
                            i32::try_from(first_vertex).unwrap_or(0),
                            first_instance,
                        );
                    } else {
                        dev.cmd_draw(
                            cmd,
                            vertex_count,
                            instance_count,
                            first_vertex,
                            first_instance,
                        );
                    }
                }
                DrawKind::Indexed {
                    index_count,
                    instance_count,
                    first_index,
                    vertex_offset,
                    first_instance,
                } => {
                    if let Some(quad_indices) = indexed_quad_count {
                        dev.cmd_draw_indexed(
                            cmd,
                            quad_indices,
                            instance_count,
                            0,
                            vertex_offset,
                            first_instance,
                        );
                    } else {
                        dev.cmd_draw_indexed(
                            cmd,
                            index_count,
                            instance_count,
                            first_index,
                            vertex_offset,
                            first_instance,
                        );
                    }
                }
                DrawKind::Indirect { .. } => {
                    if let Some((buf, off)) = resolved.indirect_buffer {
                        dev.cmd_draw_indirect(cmd, buf, off, 1, 16);
                    }
                }
                DrawKind::IndexedIndirect { .. } => {
                    if let Some((buf, off)) = resolved.indirect_buffer {
                        dev.cmd_draw_indexed_indirect(cmd, buf, off, 1, 20);
                    }
                }
                DrawKind::IndirectCount {
                    max_draw_count,
                    stride,
                    ..
                } => {
                    if let (Some((buf, off)), Some((cnt, cnt_off))) =
                        (resolved.indirect_buffer, resolved.count_buffer)
                    {
                        dev.cmd_draw_indirect_count(
                            cmd,
                            buf,
                            off,
                            cnt,
                            cnt_off,
                            max_draw_count,
                            stride,
                        );
                    }
                }
                DrawKind::IndexedIndirectCount {
                    max_draw_count,
                    stride,
                    ..
                } => {
                    if let (Some((buf, off)), Some((cnt, cnt_off))) =
                        (resolved.indirect_buffer, resolved.count_buffer)
                    {
                        dev.cmd_draw_indexed_indirect_count(
                            cmd,
                            buf,
                            off,
                            cnt,
                            cnt_off,
                            max_draw_count,
                            stride,
                        );
                    }
                }
            }
        }

        // End hardware conditional rendering inside the same subpass.
        Self::end_predicate(predicate, cmd);

        // End transform feedback (persist write offsets into counter buffers).
        if use_tf {
            if let Some(tf) = tf_ext {
                // SAFETY: matching `cmd_begin_transform_feedback` above.
                unsafe {
                    if let Some(ref cbufs) = tf_cbufs {
                        (tf.fp().cmd_end_transform_feedback_ext)(
                            cmd,
                            0,
                            u32::try_from(tf_counter_count).unwrap_or(0),
                            cbufs.as_ptr(),
                            tf_coffs.as_ptr(),
                        );
                        state.tf_has_counter_data = true;
                    } else {
                        (tf.fp().cmd_end_transform_feedback_ext)(
                            cmd,
                            0,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                        );
                    }
                }
            }
        }

        // End counter queries.
        for q in batched_queries.queries() {
            if q.indexed {
                if let Some(tf) = tf_ext {
                    // SAFETY: matching `cmd_begin_query_indexed` above.
                    unsafe { (tf.fp().cmd_end_query_indexed_ext)(cmd, q.pool, q.slot, 0) };
                }
            } else {
                // SAFETY: matching `cmd_begin_query` above.
                unsafe { dev.cmd_end_query(cmd, q.pool, q.slot) };
                rec.note_occ_query_ended(q.pool, q.slot);
            }
        }

        // Later barriers must order anything this draw's shaders may have written.
        if layout_entry.usage.storage_images
            || (layout_entry.usage.storage_buffers != 0 && !resolved.ssbo_written.is_empty())
            || !resolved.extra_written.is_empty()
            || state.program_uses_bda
        {
            rec.note_graphics_shader_writes();
        }

        let actual_sub_id = rec.current_submission_id();
        if actual_sub_id != sub_id {
            rec.retag_staging(sub_id, actual_sub_id);
        }
        if state.program_uses_bda {
            self.device.record_bda_submission(actual_sub_id);
        }
        if state.program_writes_bda {
            self.device.note_bda_write();
        }
        if !batched_queries.queries().is_empty() {
            self.counters.note_actual_sub_id(actual_sub_id);
        }
        let actual_retired = rec.retired_submission_id();
        rec.note_command(&self.device).expect("note graphics draw");
        drop(rec);

        if actual_sub_id != sub_id {
            resolved.mark_all_used(&self.buffers, actual_sub_id, actual_retired);
            if direct_quad_ib.is_some() {
                let quad_ib = *self.quad_ib.lock().expect("quad_ib lock");
                if let Some((_, handle)) = quad_ib {
                    self.buffers.mark_ranges_used(
                        &[(handle, 0, usize::MAX)],
                        actual_sub_id,
                        actual_retired,
                    );
                }
            }
        }
        drop(scratch);

        // Keep tracked attachment layouts in sync (`GENERAL`). Every path leaves
        // images in `GENERAL`, so the first draw on a target is enough.
        if cached_target.is_none() {
            for att in state.colors.iter().flatten() {
                att.layout.set(vk::ImageLayout::GENERAL);
            }
            if let Some(ds) = &state.depth_stencil_target {
                ds.layout.set(vk::ImageLayout::GENERAL);
            }
        }
        drop(state);
        if let Some(t0) = draw_t0 {
            ryujinx_common::performance_counter::perf_prof::record_vk_draw(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    /// Read the actual draw count for fallback indirect-count draws when
    /// Vulkan 1.2 `drawIndirectCount` is unavailable.
    fn fallback_indirect_count(&self, parameter_buffer: BufferRange, max_draw_count: i32) -> i32 {
        if self.device.is_shutting_down() {
            return 0;
        }
        let data = self.buffers.get_data(
            parameter_buffer.handle,
            usize::try_from(parameter_buffer.offset).unwrap_or(0),
            4,
        );
        read_words::<1>(&data).map_or(0, |[count]| count.clamp(0, max_draw_count.max(0)))
    }
}

/// Read `N` little-endian `i32` words from the start of `data`.
fn read_words<const N: usize>(data: &[u8]) -> Option<[i32; N]> {
    if data.len() < N * 4 {
        return None;
    }
    let mut out = [0i32; N];
    for (i, word) in out.iter_mut().enumerate() {
        *word = i32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
    }
    Some(out)
}

/// Map a GAL [`Face`] to its Vulkan cull-mode flags.
const fn cull_mode_to_vk(face: Face) -> vk::CullModeFlags {
    match face {
        Face::Front => vk::CullModeFlags::FRONT,
        Face::Back => vk::CullModeFlags::BACK,
        Face::FrontAndBack => vk::CullModeFlags::FRONT_AND_BACK,
    }
}

/// Map a GAL [`FrontFace`] winding to its Vulkan front-face (flipped to account
/// for Vulkan's top-left framebuffer origin vs GAL's OpenGL-style bottom-left).
const fn front_face_to_vk(front_face: FrontFace) -> vk::FrontFace {
    match front_face {
        FrontFace::Clockwise => vk::FrontFace::COUNTER_CLOCKWISE,
        FrontFace::CounterClockwise => vk::FrontFace::CLOCKWISE,
    }
}

/// Map a GAL [`BlendFactor`] to its Vulkan blend factor.
const fn blend_factor_to_vk(factor: BlendFactor) -> vk::BlendFactor {
    match factor {
        BlendFactor::Zero | BlendFactor::ZeroGl => vk::BlendFactor::ZERO,
        BlendFactor::One | BlendFactor::OneGl => vk::BlendFactor::ONE,
        BlendFactor::SrcColor | BlendFactor::SrcColorGl => vk::BlendFactor::SRC_COLOR,
        BlendFactor::OneMinusSrcColor | BlendFactor::OneMinusSrcColorGl => {
            vk::BlendFactor::ONE_MINUS_SRC_COLOR
        }
        BlendFactor::SrcAlpha | BlendFactor::SrcAlphaGl => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha | BlendFactor::OneMinusSrcAlphaGl => {
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA
        }
        BlendFactor::DstAlpha | BlendFactor::DstAlphaGl => vk::BlendFactor::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha | BlendFactor::OneMinusDstAlphaGl => {
            vk::BlendFactor::ONE_MINUS_DST_ALPHA
        }
        BlendFactor::DstColor | BlendFactor::DstColorGl => vk::BlendFactor::DST_COLOR,
        BlendFactor::OneMinusDstColor | BlendFactor::OneMinusDstColorGl => {
            vk::BlendFactor::ONE_MINUS_DST_COLOR
        }
        BlendFactor::SrcAlphaSaturate | BlendFactor::SrcAlphaSaturateGl => {
            vk::BlendFactor::SRC_ALPHA_SATURATE
        }
        BlendFactor::Src1Color | BlendFactor::Src1ColorGl => vk::BlendFactor::SRC1_COLOR,
        BlendFactor::OneMinusSrc1Color | BlendFactor::OneMinusSrc1ColorGl => {
            vk::BlendFactor::ONE_MINUS_SRC1_COLOR
        }
        BlendFactor::Src1Alpha | BlendFactor::Src1AlphaGl => vk::BlendFactor::SRC1_ALPHA,
        BlendFactor::OneMinusSrc1Alpha | BlendFactor::OneMinusSrc1AlphaGl => {
            vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
        }
        BlendFactor::ConstantColor => vk::BlendFactor::CONSTANT_COLOR,
        BlendFactor::OneMinusConstantColor => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        BlendFactor::ConstantAlpha => vk::BlendFactor::CONSTANT_ALPHA,
        BlendFactor::OneMinusConstantAlpha => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
    }
}

/// Map a GAL [`BlendOp`] to its Vulkan blend operation.
const fn blend_op_to_vk(op: BlendOp) -> vk::BlendOp {
    match op {
        BlendOp::Add | BlendOp::AddGl => vk::BlendOp::ADD,
        BlendOp::Subtract | BlendOp::SubtractGl => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract | BlendOp::ReverseSubtractGl => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Minimum | BlendOp::MinimumGl => vk::BlendOp::MIN,
        BlendOp::Maximum | BlendOp::MaximumGl => vk::BlendOp::MAX,
    }
}

/// Map a GAL [`PrimitiveTopology`] to its Vulkan topology.
const fn topology_to_vk(topology: PrimitiveTopology) -> vk::PrimitiveTopology {
    match topology {
        PrimitiveTopology::Points => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopology::Lines => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopology::LineLoop | PrimitiveTopology::LineStrip => {
            vk::PrimitiveTopology::LINE_STRIP
        }
        PrimitiveTopology::Triangles | PrimitiveTopology::Quads => {
            vk::PrimitiveTopology::TRIANGLE_LIST
        }
        PrimitiveTopology::TriangleStrip | PrimitiveTopology::QuadStrip => {
            vk::PrimitiveTopology::TRIANGLE_STRIP
        }
        PrimitiveTopology::TriangleFan | PrimitiveTopology::Polygon => {
            vk::PrimitiveTopology::TRIANGLE_FAN
        }
        PrimitiveTopology::LinesAdjacency => vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY,
        PrimitiveTopology::LineStripAdjacency => vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY,
        PrimitiveTopology::TrianglesAdjacency => {
            vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY
        }
        PrimitiveTopology::TriangleStripAdjacency => {
            vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
        }
        PrimitiveTopology::Patches => vk::PrimitiveTopology::PATCH_LIST,
    }
}

/// Map a GAL [`PolygonMode`] to its Vulkan polygon mode.
const fn polygon_mode_to_vk(mode: PolygonMode) -> vk::PolygonMode {
    match mode {
        PolygonMode::Point => vk::PolygonMode::POINT,
        PolygonMode::Line => vk::PolygonMode::LINE,
        PolygonMode::Fill => vk::PolygonMode::FILL,
    }
}

/// Map a GAL [`LogicalOp`] to its Vulkan logic op.
const fn logic_op_to_vk(op: LogicalOp) -> vk::LogicOp {
    match op {
        LogicalOp::Clear => vk::LogicOp::CLEAR,
        LogicalOp::And => vk::LogicOp::AND,
        LogicalOp::AndReverse => vk::LogicOp::AND_REVERSE,
        LogicalOp::Copy => vk::LogicOp::COPY,
        LogicalOp::AndInverted => vk::LogicOp::AND_INVERTED,
        LogicalOp::Noop => vk::LogicOp::NO_OP,
        LogicalOp::Xor => vk::LogicOp::XOR,
        LogicalOp::Or => vk::LogicOp::OR,
        LogicalOp::Nor => vk::LogicOp::NOR,
        LogicalOp::Equiv => vk::LogicOp::EQUIVALENT,
        LogicalOp::Invert => vk::LogicOp::INVERT,
        LogicalOp::OrReverse => vk::LogicOp::OR_REVERSE,
        LogicalOp::CopyInverted => vk::LogicOp::COPY_INVERTED,
        LogicalOp::OrInverted => vk::LogicOp::OR_INVERTED,
        LogicalOp::Nand => vk::LogicOp::NAND,
        LogicalOp::Set => vk::LogicOp::SET,
    }
}

/// Map a GAL [`CompareOp`] to its Vulkan compare op.
pub(crate) const fn compare_op_to_vk(op: CompareOp) -> vk::CompareOp {
    match op {
        CompareOp::Never | CompareOp::NeverGl => vk::CompareOp::NEVER,
        CompareOp::Less | CompareOp::LessGl => vk::CompareOp::LESS,
        CompareOp::Equal | CompareOp::EqualGl => vk::CompareOp::EQUAL,
        CompareOp::LessOrEqual | CompareOp::LessOrEqualGl => vk::CompareOp::LESS_OR_EQUAL,
        CompareOp::Greater | CompareOp::GreaterGl => vk::CompareOp::GREATER,
        CompareOp::NotEqual | CompareOp::NotEqualGl => vk::CompareOp::NOT_EQUAL,
        CompareOp::GreaterOrEqual | CompareOp::GreaterOrEqualGl => vk::CompareOp::GREATER_OR_EQUAL,
        CompareOp::Always | CompareOp::AlwaysGl => vk::CompareOp::ALWAYS,
    }
}

/// Map a GAL [`StencilOp`] to its Vulkan stencil op.
const fn stencil_op_to_vk(op: StencilOp) -> vk::StencilOp {
    match op {
        StencilOp::Keep | StencilOp::KeepGl => vk::StencilOp::KEEP,
        StencilOp::Zero | StencilOp::ZeroGl => vk::StencilOp::ZERO,
        StencilOp::Replace | StencilOp::ReplaceGl => vk::StencilOp::REPLACE,
        StencilOp::IncrementAndClamp | StencilOp::IncrementAndClampGl => {
            vk::StencilOp::INCREMENT_AND_CLAMP
        }
        StencilOp::DecrementAndClamp | StencilOp::DecrementAndClampGl => {
            vk::StencilOp::DECREMENT_AND_CLAMP
        }
        StencilOp::Invert | StencilOp::InvertGl => vk::StencilOp::INVERT,
        StencilOp::IncrementAndWrap | StencilOp::IncrementAndWrapGl => {
            vk::StencilOp::INCREMENT_AND_WRAP
        }
        StencilOp::DecrementAndWrap | StencilOp::DecrementAndWrapGl => {
            vk::StencilOp::DECREMENT_AND_WRAP
        }
    }
}

/// Reinterpret an `i32` GAL mask/reference as the `u32` bit pattern Vulkan expects.
const fn mask_bits(x: i32) -> u32 {
    u32::from_ne_bytes(x.to_ne_bytes())
}

/// Build a Vulkan per-face `StencilOpState`.
const fn stencil_face_to_vk(
    fail: StencilOp,
    depth_pass: StencilOp,
    depth_fail: StencilOp,
    func: CompareOp,
    func_ref: i32,
    compare_mask: i32,
    write_mask: i32,
) -> vk::StencilOpState {
    vk::StencilOpState {
        fail_op: stencil_op_to_vk(fail),
        pass_op: stencil_op_to_vk(depth_pass),
        depth_fail_op: stencil_op_to_vk(depth_fail),
        compare_op: compare_op_to_vk(func),
        compare_mask: mask_bits(compare_mask),
        write_mask: mask_bits(write_mask),
        reference: mask_bits(func_ref),
    }
}

/// Fieldwise equality for `vk::StencilOpState` (does not derive `PartialEq` in `ash`).
const fn stencil_op_eq(a: vk::StencilOpState, b: vk::StencilOpState) -> bool {
    a.fail_op.as_raw() == b.fail_op.as_raw()
        && a.pass_op.as_raw() == b.pass_op.as_raw()
        && a.depth_fail_op.as_raw() == b.depth_fail_op.as_raw()
        && a.compare_op.as_raw() == b.compare_op.as_raw()
        && a.compare_mask == b.compare_mask
        && a.write_mask == b.write_mask
        && a.reference == b.reference
}

/// Map a GAL [`BlendDescriptor`] to [`BlendState`] (preserving write mask/logic op).
const fn blend_descriptor_to_vk(blend: &BlendDescriptor) -> BlendState {
    BlendState {
        enable: blend.enable,
        src_color: blend_factor_to_vk(blend.color_src_factor),
        dst_color: blend_factor_to_vk(blend.color_dst_factor),
        color_op: blend_op_to_vk(blend.color_op),
        src_alpha: blend_factor_to_vk(blend.alpha_src_factor),
        dst_alpha: blend_factor_to_vk(blend.alpha_dst_factor),
        alpha_op: blend_op_to_vk(blend.alpha_op),
        constant: [
            blend.blend_constant.red,
            blend.blend_constant.green,
            blend.blend_constant.blue,
            blend.blend_constant.alpha,
        ],
        write_mask: vk::ColorComponentFlags::RGBA,
        #[cfg(test)]
        logic_op_enable: false,
        #[cfg(test)]
        logic_op: vk::LogicOp::COPY,
    }
}

/// Map a GAL [`IndexType`] to its Vulkan index type.
const fn index_type_to_vk(index_type: IndexType) -> vk::IndexType {
    match index_type {
        IndexType::UByte => vk::IndexType::UINT8_KHR,
        IndexType::UShort => vk::IndexType::UINT16,
        IndexType::UInt => vk::IndexType::UINT32,
    }
}

impl VulkanPipeline {
    #[allow(clippy::too_many_lines)]
    fn execute_compute_dispatch(
        &self,
        direct: Option<(u32, u32, u32)>,
        indirect: Option<BufferRange>,
    ) {
        if self.device.is_shutting_down() {
            return;
        }
        let (gx, gy, gz) = direct.unwrap_or((0, 0, 0));
        let mut state = self.state.lock();
        let Some(comp) = state
            .modules
            .iter()
            .find(|(s, _)| *s == ShaderStage::Compute)
            .map(|(_, m)| *m)
        else {
            return;
        };

        let layout_entry = self
            .resolve_pipeline_layout(&state, vk::ShaderStageFlags::COMPUTE)
            .expect("cached compute pipeline layout");
        let Some(vk_pipeline) = self
            .device
            .compute_pipeline(
                ComputePipelineKey {
                    program_id: state.program_id,
                    pipeline_layout: layout_entry.pipeline_layout,
                },
                comp,
                state.program_uses_subgroups,
            )
            .expect("cached compute pipeline")
        else {
            return;
        };

        // Compute always runs outside a render pass. Queued mirror copies can stay
        // queued: uniform buffers resolve to their staging mirrors, and a binding
        // that needs the canonical buffer drains them during resolution below.
        {
            let mut rec = self.device.recorder();
            rec.flush_strict_sync(&self.device);
            rec.end_render_pass_keep_mirrors(&self.device, 3);
        }
        // If this shader dereferences raw `PhysicalStorageBuffer` (BDA) pointers
        // and a queued mirror targets a BDA-exposed buffer, write mirrors back
        // before resolving bindings so BDA reads see up-to-date memory.
        if state.program_uses_bda && self.device.has_bda_deferred_mirrors_fast() {
            self.device.end_render_pass_reason(5);
        }
        // Pre-resolve buffer bindings outside the recorder lock (lock-free ids).
        let live_gen = self.device.live_handles_gen();
        state.ensure_live_handles_validated(&self.device, live_gen, true);
        let sub_id = self.device.current_submission_id_fast();
        let retired = self.device.retired_submission_id_fast();

        let mut scratch = self.scratch.lock();
        let draw_kind = indirect.map_or(
            DrawKind::Direct {
                vertex_count: 0,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            },
            |buffer| DrawKind::Indirect { buffer },
        );
        self.resolve_buffers_or_drain(
            &state,
            &draw_kind,
            true,
            sub_id,
            retired,
            false,
            &mut scratch.resolved,
        );
        let indirect_vk = if indirect.is_some() {
            let Some(pair) = scratch.resolved.indirect_buffer else {
                return;
            };
            Some(pair)
        } else {
            None
        };

        let dev = self.device.device();
        let mut rec = self.device.recorder();
        rec.end_render_pass_keep_mirrors(&self.device, 3);
        let est_uab =
            Self::estimated_uab_descriptors(&rec, &layout_entry, &state.comp, &scratch.resolved);
        if est_uab > 0 {
            rec.ensure_uab_headroom(&self.device, est_uab)
                .expect("ensure UAB descriptor heap headroom");
        }
        let (_, cmd, had_prev_compute) = rec
            .ensure_recording_for_compute(&self.device)
            .expect("ensure recording");

        if rec.bound_compute_pipeline() != Some(vk_pipeline) {
            // SAFETY: `cmd` is recording outside a render pass.
            unsafe { dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, vk_pipeline) };
            rec.set_bound_compute_pipeline(vk_pipeline);
        }

        self.bind_descriptor_sets(
            &mut rec,
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            &layout_entry,
            &state,
            &mut scratch,
        )
        .expect("bind compute descriptor sets");

        collect_compute_accesses(
            &state,
            indirect,
            self.device.has_sparse_buffers(),
            &mut scratch.compute_accesses,
        );
        if rec.needs_compute_barrier(&scratch.compute_accesses, had_prev_compute) {
            let (pre_src_stages, pre_barrier) = if had_prev_compute {
                // Back-to-back compute dispatch: narrow COMPUTE -> COMPUTE barrier
                // avoids draining graphics/transfer pipelines on every pass.
                (
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE
                                | vk::AccessFlags::UNIFORM_READ
                                | vk::AccessFlags::INDIRECT_COMMAND_READ,
                        ),
                )
            } else {
                (
                    vk::PipelineStageFlags::ALL_GRAPHICS
                        | vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::MemoryBarrier::default()
                        .src_access_mask(
                            vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                                | vk::AccessFlags::SHADER_WRITE
                                | vk::AccessFlags::TRANSFER_WRITE,
                        )
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE
                                | vk::AccessFlags::UNIFORM_READ
                                | vk::AccessFlags::INDIRECT_COMMAND_READ,
                        ),
                )
            };
            // SAFETY: `cmd` is recording outside a render pass; the barrier orders
            // prior writes before the accesses of this dispatch.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    pre_src_stages,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::DependencyFlags::empty(),
                    &[pre_barrier],
                    &[],
                    &[],
                );
            }
        }
        // SAFETY: compute pipeline and descriptors are bound, and the post-barrier is
        // deferred via `mark_compute_dispatched()` until a non-compute consumer or CB
        // flush.
        unsafe {
            if let Some((ind_buf, ind_off)) = indirect_vk {
                dev.cmd_dispatch_indirect(cmd, ind_buf, ind_off);
            } else {
                dev.cmd_dispatch(cmd, gx, gy, gz);
            }
        }
        rec.mark_compute_dispatched();
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            ryujinx_common::performance_counter::perf_prof::record_vk_compute();
        }
        let actual_sub_id = rec.current_submission_id();
        if actual_sub_id != sub_id {
            rec.retag_staging(sub_id, actual_sub_id);
        }
        if state.program_uses_bda {
            self.device.record_bda_submission(actual_sub_id);
        }
        if state.program_writes_bda {
            self.device.note_bda_write();
        }
        let actual_retired = rec.retired_submission_id();
        let compute_weight = if indirect.is_some() {
            16
        } else {
            let groups = u64::from(gx)
                .saturating_mul(u64::from(gy))
                .saturating_mul(u64::from(gz));
            if groups >= 4096 {
                16
            } else if groups >= 512 {
                8
            } else if groups >= 64 {
                4
            } else {
                1
            }
        };
        rec.note_compute_command_weighted(&self.device, compute_weight)
            .expect("note compute dispatch");
        drop(rec);
        drop(state);

        if actual_sub_id != sub_id {
            scratch
                .resolved
                .mark_all_used(&self.buffers, actual_sub_id, actual_retired);
        }
        drop(scratch);
    }
}

/// List the memory a dispatch with the bindings in `state` can touch.
///
/// Raw device addresses and bindless arrays reach memory no binding names, and
/// `may_alias` means two handles can name the same memory: neither can be listed.
fn collect_compute_accesses(
    state: &PipelineState,
    indirect: Option<BufferRange>,
    may_alias: bool,
    out: &mut ComputeAccesses,
) {
    out.clear();
    let usage = state.program_usage;
    let tb = &state.comp;
    let bindless = tb
        .separate_texture_arrays
        .keys()
        .chain(tb.separate_image_arrays.keys())
        .any(|&set| usage.has_set(set));
    if state.program_uses_bda || bindless || may_alias {
        out.set_opaque();
        return;
    }
    let start_of = |range: &BufferRange| u64::try_from(range.offset).unwrap_or(0);
    let end_of = |range: &BufferRange| match u64::try_from(range.size) {
        Ok(size) if size > 0 => start_of(range).saturating_add(size),
        _ => u64::MAX,
    };
    for (binding, range) in state.uniform_buffers.iter() {
        if LayoutUsage::has_binding(usage.uniform_buffers, binding) {
            out.add_buffer(range.handle.as_raw(), start_of(range), end_of(range), false);
        }
    }
    for (binding, range) in state.storage_buffers.iter() {
        if LayoutUsage::has_binding(usage.storage_buffers, binding) {
            // Shaders see the rest of the buffer, not just the declared size.
            out.add_buffer(
                range.handle.as_raw(),
                start_of(range),
                u64::MAX,
                range.write,
            );
        }
    }
    for (texels, written) in [(&tb.texel_buffers, false), (&tb.image_buffers, true)] {
        for (binding, texel) in texels.iter() {
            if LayoutUsage::has_binding(usage.texel_buffers, binding) {
                let start = texel.offset as u64;
                let end = if texel.len == 0 {
                    u64::MAX
                } else {
                    start.saturating_add(texel.len as u64)
                };
                out.add_buffer(texel.handle.as_raw(), start, end, written);
            }
        }
    }
    for &(_, _, image) in tb.textures.values() {
        out.add_image(image, false);
    }
    if usage.storage_images {
        for &(_, image) in tb.images.values() {
            out.add_image(image, true);
        }
    }
    if let Some(range) = &indirect {
        out.add_buffer(range.handle.as_raw(), start_of(range), end_of(range), false);
    }
}

/// The texel-buffer binding for `texture` (null view for ordinary images).
fn texel_binding_of(texture: &VulkanTexture) -> TexelBinding {
    let (view, handle, offset, len) = texture.buffer_view_and_range();
    TexelBinding {
        view,
        handle,
        offset,
        len,
    }
}

/// Intersect a dynamic scissor rectangle with the active framebuffer `extent`
/// (`[0, extent.width] x [0, extent.height]`) per Vulkan §8.4 so oversized
/// guest scissors cannot rasterize past a bound attachment's dimensions.
fn clamp_scissor_to_extent(sc: vk::Rect2D, extent: vk::Extent2D) -> vk::Rect2D {
    let max_x = i32::try_from(extent.width).unwrap_or(i32::MAX);
    let max_y = i32::try_from(extent.height).unwrap_or(i32::MAX);
    let x0 = sc.offset.x.clamp(0, max_x);
    let y0 = sc.offset.y.clamp(0, max_y);
    let sc_w = i32::try_from(sc.extent.width).unwrap_or(i32::MAX);
    let sc_h = i32::try_from(sc.extent.height).unwrap_or(i32::MAX);
    let x1 = sc.offset.x.saturating_add(sc_w).clamp(x0, max_x);
    let y1 = sc.offset.y.saturating_add(sc_h).clamp(y0, max_y);
    vk::Rect2D {
        offset: vk::Offset2D { x: x0, y: y0 },
        extent: vk::Extent2D {
            width: u32::try_from(x1 - x0).unwrap_or(0),
            height: u32::try_from(y1 - y0).unwrap_or(0),
        },
    }
}

impl Pipeline for VulkanPipeline {
    type Texture = VulkanTexture;
    type Sampler = VulkanSampler;
    type Program = VulkanProgram;
    type CounterEvent = VulkanCounterEvent;
    type ImageArray = VulkanImageArray;
    type TextureArray = VulkanTextureArray;

    fn set_program(&self, program: &Self::Program) {
        let mut state = self.state.lock();
        let pid = program.id();
        if pid != 0 && state.program_id == pid {
            return;
        }
        state.program_id = pid;
        state.program_uses_bda = program.uses_bda();
        state.program_writes_bda = program.writes_bda();
        state.program_uses_subgroups = program.uses_subgroups();
        state.program_uses_viewport_index = program.uses_viewport_index();
        state.vertex_input_mask = program.vertex_input_mask();
        state.modules.clear();
        state.modules.extend_from_slice(program.modules());
        state.layout_entry = program.layout_entry();
        state.program_usage = state
            .layout_entry
            .as_ref()
            .map_or(LayoutUsage::ANY, |entry| entry.usage);
        state.ubo_used_sizes = Some(program.ubo_used_sizes());
        state.cached_pso = None;
    }

    fn set_render_targets(
        &self,
        colors: &[Option<&Self::Texture>],
        depth_stencil: Option<&Self::Texture>,
    ) {
        let mut state = self.state.lock();
        let colors = &colors[..colors.len().min(MAX_COLOR_ATTACHMENTS)];
        let same = |bound: Option<&BoundAttachment>, next: Option<&VulkanTexture>| {
            let next = next.filter(|rt| rt.attachment_view() != vk::ImageView::null());
            match (bound, next) {
                (Some(bound), Some(next)) => bound.is_texture(next),
                (None, None) => true,
                _ => false,
            }
        };
        // Rebinding the current targets keeps everything derived from them. A
        // destroyed view invalidates that separately, through `live_handles_gen`.
        if same(state.depth_stencil_target.as_ref(), depth_stencil)
            && (0..colors.len().max(state.colors.len())).all(|i| {
                same(
                    state.colors.get(i).and_then(Option::as_ref),
                    colors.get(i).copied().flatten(),
                )
            })
        {
            return;
        }
        state.cached_fb = None;
        state.cached_general_mask = None;
        state.cached_pso = None;
        state.colors.clear();
        state.colors.extend(
            colors
                .iter()
                .map(|slot| slot.and_then(BoundAttachment::from_texture)),
        );
        while state.colors.last().is_some_and(Option::is_none) {
            state.colors.pop();
        }
        state.depth_stencil_target = depth_stencil.and_then(BoundAttachment::from_texture);
    }

    #[allow(clippy::too_many_lines)]
    fn clear_render_target_color(
        &self,
        index: i32,
        layer: i32,
        layer_count: i32,
        component_mask: u32,
        color: ColorF,
    ) {
        let mask = component_mask & 0xf;
        if mask == 0 || self.device.is_shutting_down() {
            return;
        }
        let Ok(att_idx) = usize::try_from(index) else {
            return;
        };
        let state = self.state.lock();
        let Some(att) = state.colors.get(att_idx).and_then(Option::as_ref) else {
            return;
        };
        let att_layout = att.layout.clone();
        if mask != 0xf {
            // `vkCmdClearAttachments` ignores pipeline color write masks, so
            // partial-channel clears must render a masked fullscreen triangle
            // targeting only this attachment (mirrors C# `HelperShader.Clear`).
            if !self.device.is_image_view_live(att.view) {
                return;
            }
            let att_extent = vk::Extent2D {
                width: att.width.max(1),
                height: att.height.max(1),
            };
            let Some(rect) = state.clear_rect(att_extent, att.layers.max(1), layer, layer_count)
            else {
                return;
            };
            let att_image = att.image;
            let att_aspect = att.aspect;
            let att_base_level = att.base_level;
            let att_base_layer = att.base_layer;
            let att_format = att.format;
            let att_samples = att.samples;
            let att_view = att.view;
            let att_layers = att.layers.max(1);
            drop(state);
            let mut color_formats = [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS];
            color_formats[0] = att_format;
            let mut views = [vk::ImageView::null(); MAX_COLOR_ATTACHMENTS + 1];
            views[0] = att_view;
            let rp_key = RenderPassKey {
                color_formats,
                color_count: 1,
                depth_stencil_format: vk::Format::UNDEFINED,
                samples: att_samples,
                clear_mask: 0,
                general_subpass_mask: 0,
            };
            let fb_key = FramebufferKey {
                render_pass: vk::RenderPass::null(),
                views,
                view_count: 1,
                width: att_extent.width,
                height: att_extent.height,
                layers: att_layers,
            };
            let Ok(target) = self.get_render_pass_target(rp_key, fb_key, att_extent) else {
                return;
            };
            let Ok((layout, pipe)) = self
                .masked_clear
                .lock()
                .expect("masked_clear")
                .get_or_create_color(
                    &self.device,
                    target.render_pass,
                    mask,
                    att_format,
                    att_samples,
                )
            else {
                return;
            };
            let mut pc_bytes = [0u8; 16];
            pc_bytes[0..4].copy_from_slice(&color.red.to_le_bytes());
            pc_bytes[4..8].copy_from_slice(&color.green.to_le_bytes());
            pc_bytes[8..12].copy_from_slice(&color.blue.to_le_bytes());
            pc_bytes[12..16].copy_from_slice(&color.alpha.to_le_bytes());
            #[allow(clippy::cast_precision_loss)]
            let vp = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: att_extent.width as f32,
                height: att_extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            if rect.base_array_layer == 0 && rect.layer_count <= 1 {
                let mut rec = self.device.recorder();
                if let Ok((_, cmd)) = rec.begin_render_pass(&self.device, target) {
                    let dev = self.device.device();
                    // SAFETY: `cmd` is inside the matching single-attachment render pass.
                    unsafe {
                        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                        rec.set_bound_graphics_pipeline(pipe);
                        rec.clear_bound_graphics_state();
                        dev.cmd_set_viewport(cmd, 0, &[vp]);
                        dev.cmd_set_scissor(cmd, 0, &[rect.rect]);
                        dev.cmd_push_constants(
                            cmd,
                            layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            &pc_bytes,
                        );
                        let predicate = self.begin_predicate(&rec, cmd);
                        dev.cmd_draw(cmd, 3, 1, 0, 0);
                        Self::end_predicate(predicate, cmd);
                    }
                    let _ = rec.note_command(&self.device);
                }
            } else {
                // Multi-layer or non-zero base layer masked clear: draw once per targeted slice.
                for lyr in
                    rect.base_array_layer..rect.base_array_layer.saturating_add(rect.layer_count)
                {
                    let Ok(slice_view) = self.device.create_image_view(
                        att_image,
                        vk::ImageViewType::TYPE_2D,
                        att_format,
                        att_aspect,
                        vk::ComponentMapping::default(),
                        att_base_level,
                        1,
                        att_base_layer.saturating_add(lyr),
                        1,
                        vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    ) else {
                        continue;
                    };
                    let fb_attachments = [slice_view];
                    let fb_info = vk::FramebufferCreateInfo::default()
                        .render_pass(target.render_pass)
                        .attachments(&fb_attachments)
                        .width(att_extent.width)
                        .height(att_extent.height)
                        .layers(1);
                    // SAFETY: `target.render_pass` and `slice_view` are live and compatible.
                    let Ok(slice_fb) =
                        (unsafe { self.device.device().create_framebuffer(&fb_info, None) })
                    else {
                        self.device
                            .defer_drop(DeferredResource::ImageView(slice_view), 0);
                        continue;
                    };
                    let slice_target = ActiveRenderPass {
                        render_pass: target.render_pass,
                        rp_key: target.rp_key,
                        framebuffer: slice_fb,
                        extent: att_extent,
                    };
                    {
                        let mut rec = self.device.recorder();
                        if let Ok((_, cmd)) = rec.begin_render_pass(&self.device, slice_target) {
                            let dev = self.device.device();
                            // SAFETY: `cmd` is inside `slice_target`.
                            unsafe {
                                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                                rec.set_bound_graphics_pipeline(pipe);
                                rec.clear_bound_graphics_state();
                                dev.cmd_set_viewport(cmd, 0, &[vp]);
                                dev.cmd_set_scissor(cmd, 0, &[rect.rect]);
                                dev.cmd_push_constants(
                                    cmd,
                                    layout,
                                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                                    0,
                                    &pc_bytes,
                                );
                                let predicate = self.begin_predicate(&rec, cmd);
                                dev.cmd_draw(cmd, 3, 1, 0, 0);
                                Self::end_predicate(predicate, cmd);
                            }
                            rec.end_render_pass(&self.device);
                            let _ = rec.note_command(&self.device);
                        }
                    }
                    self.device
                        .defer_drop(DeferredResource::Framebuffer(slice_fb), 0);
                    self.device
                        .defer_drop(DeferredResource::ImageView(slice_view), 0);
                }
            }
            att_layout.set(vk::ImageLayout::GENERAL);
            return;
        }
        let Some((rp_key, fb_key, extent, fb_layers)) = state.framebuffer_spec(&self.device, 0)
        else {
            return;
        };
        let Some(rect) = state.clear_rect(extent, fb_layers, layer, layer_count) else {
            return;
        };
        drop(state);
        let Ok(target) = self.get_render_pass_target(rp_key, fb_key, extent) else {
            return;
        };
        let clear_value = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [color.red, color.green, color.blue, color.alpha],
            },
        };
        let is_full_clear = rect.rect.offset.x == 0
            && rect.rect.offset.y == 0
            && rect.rect.extent == extent
            && rect.base_array_layer == 0
            && rect.layer_count == fb_layers;
        let attachment = vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment: u32::try_from(att_idx).unwrap_or(0),
            clear_value,
        };
        {
            let mut rec = self.device.recorder();
            if is_full_clear
                && rec.pending_conditional_render().is_none()
                && rec.queue_render_pass_clear(
                    &self.device,
                    rp_key,
                    target.framebuffer,
                    extent,
                    1u16 << att_idx,
                    Some((att_idx, clear_value)),
                    None,
                )
            {
                if ryujinx_common::performance_counter::perf_prof::enabled() {
                    ryujinx_common::performance_counter::perf_prof::record_vk_clear_color();
                }
                drop(rec);
                att_layout.set(vk::ImageLayout::GENERAL);
                return;
            }
            if let Ok((_, cmd)) = rec.begin_render_pass(&self.device, target) {
                let predicate = self.begin_predicate(&rec, cmd);
                // SAFETY: `cmd` is inside a render pass with valid color attachment `att_idx`.
                unsafe {
                    self.device
                        .device()
                        .cmd_clear_attachments(cmd, &[attachment], &[rect]);
                }
                if ryujinx_common::performance_counter::perf_prof::enabled() {
                    ryujinx_common::performance_counter::perf_prof::record_vk_clear_color();
                }
                Self::end_predicate(predicate, cmd);
                let _ = rec.note_command(&self.device);
            }
        }
        att_layout.set(vk::ImageLayout::GENERAL);
    }

    #[allow(clippy::too_many_lines)]
    fn clear_render_target_depth_stencil(
        &self,
        layer: i32,
        layer_count: i32,
        depth_value: f32,
        depth_mask: bool,
        stencil_value: i32,
        stencil_mask: i32,
    ) {
        if self.device.is_shutting_down() {
            return;
        }
        let state = self.state.lock();
        let Some(ds) = &state.depth_stencil_target else {
            return;
        };
        if !self.device.is_image_view_live(ds.view) {
            return;
        }
        let ds_layout = ds.layout.clone();
        let smask = mask_bits(stencil_mask) & 0xff;
        let has_depth = depth_mask && ds.aspect.contains(vk::ImageAspectFlags::DEPTH);
        let has_stencil = smask != 0 && ds.aspect.contains(vk::ImageAspectFlags::STENCIL);
        if !has_depth && !has_stencil {
            return;
        }
        if has_stencil && smask != 0xff {
            // Partial stencil write mask: `vkCmdClearAttachments` overwrites all
            // 8 stencil bits, so draw a fullscreen triangle with the stencil mask.
            let ds_extent = vk::Extent2D {
                width: ds.width.max(1),
                height: ds.height.max(1),
            };
            let ds_image = ds.image;
            let ds_aspect = ds.aspect;
            let ds_base_level = ds.base_level;
            let ds_base_layer = ds.base_layer;
            let ds_layers = ds.layers.max(1);
            let ds_view = ds.view;
            let ds_format = ds.format;
            let ds_samples = ds.samples;
            let Some(rect) = state.clear_rect(ds_extent, ds_layers, layer, layer_count) else {
                return;
            };
            drop(state);
            let mut views = [vk::ImageView::null(); MAX_COLOR_ATTACHMENTS + 1];
            views[0] = ds_view;
            let rp_key = RenderPassKey {
                color_formats: [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS],
                color_count: 0,
                depth_stencil_format: ds_format,
                samples: ds_samples,
                clear_mask: 0,
                general_subpass_mask: 0,
            };
            let fb_key = FramebufferKey {
                render_pass: vk::RenderPass::null(),
                views,
                view_count: 1,
                width: ds_extent.width,
                height: ds_extent.height,
                layers: ds_layers,
            };
            let Ok(target) = self.get_render_pass_target(rp_key, fb_key, ds_extent) else {
                return;
            };
            let Ok((layout, pipe)) = self
                .masked_clear
                .lock()
                .expect("masked_clear")
                .get_or_create_depth_stencil(
                    &self.device,
                    target.render_pass,
                    has_depth,
                    true,
                    ds_samples,
                )
            else {
                return;
            };
            let mut pc_bytes = [0u8; 16];
            pc_bytes[0..4].copy_from_slice(&depth_value.to_le_bytes());
            #[allow(clippy::cast_precision_loss)]
            let vp = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: ds_extent.width as f32,
                height: ds_extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            if rect.base_array_layer == 0 && rect.layer_count <= 1 {
                let mut rec = self.device.recorder();
                if let Ok((_, cmd)) = rec.begin_render_pass(&self.device, target) {
                    let dev = self.device.device();
                    // SAFETY: `cmd` is inside the matching DS-only render pass.
                    unsafe {
                        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                        rec.set_bound_graphics_pipeline(pipe);
                        rec.clear_bound_graphics_state();
                        dev.cmd_set_viewport(cmd, 0, &[vp]);
                        dev.cmd_set_scissor(cmd, 0, &[rect.rect]);
                        dev.cmd_set_stencil_write_mask(
                            cmd,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            smask,
                        );
                        dev.cmd_set_stencil_reference(
                            cmd,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            mask_bits(stencil_value) & 0xff,
                        );
                        dev.cmd_push_constants(
                            cmd,
                            layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            &pc_bytes,
                        );
                        let predicate = self.begin_predicate(&rec, cmd);
                        dev.cmd_draw(cmd, 3, 1, 0, 0);
                        Self::end_predicate(predicate, cmd);
                    }
                    let _ = rec.note_command(&self.device);
                }
            } else {
                for lyr in
                    rect.base_array_layer..rect.base_array_layer.saturating_add(rect.layer_count)
                {
                    let Ok(slice_view) = self.device.create_image_view(
                        ds_image,
                        vk::ImageViewType::TYPE_2D,
                        ds_format,
                        ds_aspect,
                        vk::ComponentMapping::default(),
                        ds_base_level,
                        1,
                        ds_base_layer.saturating_add(lyr),
                        1,
                        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                    ) else {
                        continue;
                    };
                    let fb_attachments = [slice_view];
                    let fb_info = vk::FramebufferCreateInfo::default()
                        .render_pass(target.render_pass)
                        .attachments(&fb_attachments)
                        .width(ds_extent.width)
                        .height(ds_extent.height)
                        .layers(1);
                    // SAFETY: `target.render_pass` and `slice_view` are live and compatible.
                    let Ok(slice_fb) =
                        (unsafe { self.device.device().create_framebuffer(&fb_info, None) })
                    else {
                        self.device
                            .defer_drop(DeferredResource::ImageView(slice_view), 0);
                        continue;
                    };
                    let slice_target = ActiveRenderPass {
                        render_pass: target.render_pass,
                        rp_key: target.rp_key,
                        framebuffer: slice_fb,
                        extent: ds_extent,
                    };
                    {
                        let mut rec = self.device.recorder();
                        if let Ok((_, cmd)) = rec.begin_render_pass(&self.device, slice_target) {
                            let dev = self.device.device();
                            // SAFETY: `cmd` is inside `slice_target`.
                            unsafe {
                                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                                rec.set_bound_graphics_pipeline(pipe);
                                rec.clear_bound_graphics_state();
                                dev.cmd_set_viewport(cmd, 0, &[vp]);
                                dev.cmd_set_scissor(cmd, 0, &[rect.rect]);
                                dev.cmd_set_stencil_write_mask(
                                    cmd,
                                    vk::StencilFaceFlags::FRONT_AND_BACK,
                                    smask,
                                );
                                dev.cmd_set_stencil_reference(
                                    cmd,
                                    vk::StencilFaceFlags::FRONT_AND_BACK,
                                    mask_bits(stencil_value) & 0xff,
                                );
                                dev.cmd_push_constants(
                                    cmd,
                                    layout,
                                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                                    0,
                                    &pc_bytes,
                                );
                                let predicate = self.begin_predicate(&rec, cmd);
                                dev.cmd_draw(cmd, 3, 1, 0, 0);
                                Self::end_predicate(predicate, cmd);
                            }
                            rec.end_render_pass(&self.device);
                            let _ = rec.note_command(&self.device);
                        }
                    }
                    self.device
                        .defer_drop(DeferredResource::Framebuffer(slice_fb), 0);
                    self.device
                        .defer_drop(DeferredResource::ImageView(slice_view), 0);
                }
            }
            ds_layout.set(vk::ImageLayout::GENERAL);
            return;
        }
        let mut clear_aspect = vk::ImageAspectFlags::empty();
        if has_depth {
            clear_aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if has_stencil {
            clear_aspect |= vk::ImageAspectFlags::STENCIL;
        }
        let Some((rp_key, fb_key, extent, fb_layers)) = state.framebuffer_spec(&self.device, 0)
        else {
            return;
        };
        let Some(rect) = state.clear_rect(extent, fb_layers, layer, layer_count) else {
            return;
        };
        drop(state);
        let Ok(target) = self.get_render_pass_target(rp_key, fb_key, extent) else {
            return;
        };
        let is_full_clear = rect.rect.offset.x == 0
            && rect.rect.offset.y == 0
            && rect.rect.extent == extent
            && rect.base_array_layer == 0
            && rect.layer_count == fb_layers;
        let stencil_bits = mask_bits(stencil_value);
        let attachment = vk::ClearAttachment {
            aspect_mask: clear_aspect,
            color_attachment: 0,
            clear_value: vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: depth_value,
                    stencil: stencil_bits,
                },
            },
        };
        {
            let mut rec = self.device.recorder();
            if is_full_clear && rec.pending_conditional_render().is_none() {
                let mut clear_bits = 0u16;
                if has_depth {
                    clear_bits |= 1u16 << 8;
                }
                if has_stencil {
                    clear_bits |= 1u16 << 9;
                }
                if rec.queue_render_pass_clear(
                    &self.device,
                    rp_key,
                    target.framebuffer,
                    extent,
                    clear_bits,
                    None,
                    Some((has_depth, depth_value, has_stencil, stencil_bits)),
                ) {
                    if ryujinx_common::performance_counter::perf_prof::enabled() {
                        ryujinx_common::performance_counter::perf_prof::record_vk_clear_ds();
                    }
                    drop(rec);
                    ds_layout.set(vk::ImageLayout::GENERAL);
                    return;
                }
            }
            if let Ok((_, cmd)) = rec.begin_render_pass(&self.device, target) {
                let predicate = self.begin_predicate(&rec, cmd);
                // SAFETY: `cmd` is inside a render pass with a depth-stencil attachment.
                unsafe {
                    self.device
                        .device()
                        .cmd_clear_attachments(cmd, &[attachment], &[rect]);
                }
                if ryujinx_common::performance_counter::perf_prof::enabled() {
                    ryujinx_common::performance_counter::perf_prof::record_vk_clear_ds();
                }
                Self::end_predicate(predicate, cmd);
                let _ = rec.note_command(&self.device);
            }
        }
        ds_layout.set(vk::ImageLayout::GENERAL);
    }

    fn draw(&self, vertex_count: i32, instance_count: i32, first_vertex: i32, first_instance: i32) {
        self.execute_draw(&DrawKind::Direct {
            vertex_count: u32::try_from(vertex_count).unwrap_or(0),
            instance_count: u32::try_from(instance_count).unwrap_or(0),
            first_vertex: u32::try_from(first_vertex).unwrap_or(0),
            first_instance: u32::try_from(first_instance).unwrap_or(0),
        });
    }

    fn draw_indexed(
        &self,
        index_count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
    ) {
        self.execute_draw(&DrawKind::Indexed {
            index_count: u32::try_from(index_count).unwrap_or(0),
            instance_count: u32::try_from(instance_count).unwrap_or(0),
            first_index: u32::try_from(first_index).unwrap_or(0),
            vertex_offset: first_vertex,
            first_instance: u32::try_from(first_instance).unwrap_or(0),
        });
    }

    fn draw_indirect(&self, indirect_buffer: BufferRange) {
        self.execute_draw(&DrawKind::Indirect {
            buffer: indirect_buffer,
        });
    }

    fn draw_indexed_indirect(&self, indirect_buffer: BufferRange) {
        self.execute_draw(&DrawKind::IndexedIndirect {
            buffer: indirect_buffer,
        });
    }

    fn draw_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    ) {
        let stride_u = if stride > 0 {
            u32::try_from(stride).unwrap_or(16)
        } else {
            16
        };
        if self.device.draw_indirect_count_supported() {
            self.execute_draw(&DrawKind::IndirectCount {
                buffer: indirect_buffer,
                count_buffer: parameter_buffer,
                max_draw_count: u32::try_from(max_draw_count).unwrap_or(0),
                stride: stride_u,
            });
            return;
        }
        let count = self.fallback_indirect_count(parameter_buffer, max_draw_count);
        let step = if stride > 0 { stride } else { 16 };
        for i in 0..count {
            self.draw_indirect(BufferRange {
                handle: indirect_buffer.handle,
                offset: indirect_buffer
                    .offset
                    .saturating_add(i.saturating_mul(step)),
                size: 16,
                write: false,
            });
        }
    }

    fn draw_indexed_indirect_count(
        &self,
        indirect_buffer: BufferRange,
        parameter_buffer: BufferRange,
        max_draw_count: i32,
        stride: i32,
    ) {
        let stride_u = if stride > 0 {
            u32::try_from(stride).unwrap_or(20)
        } else {
            20
        };
        if self.device.draw_indirect_count_supported() {
            self.execute_draw(&DrawKind::IndexedIndirectCount {
                buffer: indirect_buffer,
                count_buffer: parameter_buffer,
                max_draw_count: u32::try_from(max_draw_count).unwrap_or(0),
                stride: stride_u,
            });
            return;
        }
        let count = self.fallback_indirect_count(parameter_buffer, max_draw_count);
        let step = if stride > 0 { stride } else { 20 };
        for i in 0..count {
            self.draw_indexed_indirect(BufferRange {
                handle: indirect_buffer.handle,
                offset: indirect_buffer
                    .offset
                    .saturating_add(i.saturating_mul(step)),
                size: 20,
                write: false,
            });
        }
    }

    fn dispatch_compute(&self, groups_x: i32, groups_y: i32, groups_z: i32) {
        let (gx, gy, gz) = (
            u32::try_from(groups_x).unwrap_or(0),
            u32::try_from(groups_y).unwrap_or(0),
            u32::try_from(groups_z).unwrap_or(0),
        );
        if gx == 0 || gy == 0 || gz == 0 {
            return;
        }
        self.execute_compute_dispatch(Some((gx, gy, gz)), None);
    }

    fn dispatch_compute_indirect(&self, indirect_buffer: BufferRange) {
        if indirect_buffer.handle == BufferHandle::NULL {
            return;
        }
        self.execute_compute_dispatch(None, Some(indirect_buffer));
    }

    fn set_primitive_topology(&self, topology: PrimitiveTopology) {
        let vk_topo = topology_to_vk(topology);
        let mut state = self.state.lock();
        if state.raw_topology == Some(topology) && state.topology == Some(vk_topo) {
            return;
        }
        state.raw_topology = Some(topology);
        state.topology = Some(vk_topo);
        state.dyn_state_gen = state.dyn_state_gen.wrapping_add(1);
    }

    fn set_blend_state(&self, index: i32, blend: BlendDescriptor) {
        let Ok(idx) = usize::try_from(index) else {
            return;
        };
        if idx >= MAX_COLOR_ATTACHMENTS {
            return;
        }
        let mapped = blend_descriptor_to_vk(&blend);
        let mut state = self.state.lock();
        let cur = &state.blends[idx];
        let pso_changed = cur.enable != mapped.enable
            || cur.src_color != mapped.src_color
            || cur.dst_color != mapped.dst_color
            || cur.color_op != mapped.color_op
            || cur.src_alpha != mapped.src_alpha
            || cur.dst_alpha != mapped.dst_alpha
            || cur.alpha_op != mapped.alpha_op;
        let const_changed = state.blend_constant[0].to_bits() != mapped.constant[0].to_bits()
            || state.blend_constant[1].to_bits() != mapped.constant[1].to_bits()
            || state.blend_constant[2].to_bits() != mapped.constant[2].to_bits()
            || state.blend_constant[3].to_bits() != mapped.constant[3].to_bits();
        if !pso_changed && !const_changed {
            return;
        }
        let write_mask = state.blends[idx].write_mask;
        state.blend_constant = mapped.constant;
        state.blends[idx] = mapped;
        state.blends[idx].write_mask = write_mask;
        if pso_changed {
            state.cached_pso = None;
            state.blend_fingerprint = None;
        }
        if const_changed {
            state.dyn_state_gen = state.dyn_state_gen.wrapping_add(1);
        }
    }

    fn set_blend_state_advanced(&self, _blend: AdvancedBlendDescriptor) {}

    fn set_depth_bias(&self, enables: PolygonModeMask, factor: f32, units: f32, clamp: f32) {
        let new_bias = (!enables.is_empty()).then_some(crate::device::DepthBias {
            slope_factor: factor,
            constant_factor: units,
            clamp,
        });
        let mut state = self.state.lock();
        let same = match (state.rasterizer.depth_bias, new_bias) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.slope_factor.to_bits() == b.slope_factor.to_bits()
                    && a.constant_factor.to_bits() == b.constant_factor.to_bits()
                    && a.clamp.to_bits() == b.clamp.to_bits()
            }
            _ => false,
        };
        if same {
            return;
        }
        state.rasterizer.depth_bias = new_bias;
        if !self.device.extended_dynamic_state2_supported() {
            state.cached_pso = None;
        }
        state.dyn_state_gen = state.dyn_state_gen.wrapping_add(1);
    }

    fn set_depth_clamp(&self, clamp: bool) {
        let mut state = self.state.lock();
        if state.rasterizer.depth_clamp == clamp {
            return;
        }
        state.rasterizer.depth_clamp = clamp;
        state.cached_pso = None;
    }

    fn set_depth_mode(&self, mode: DepthMode) {
        let neg = matches!(mode, DepthMode::MinusOneToOne);
        let mut state = self.state.lock();
        if state.rasterizer.negative_one_to_one == neg {
            return;
        }
        state.rasterizer.negative_one_to_one = neg;
        state.cached_pso = None;
    }

    fn set_depth_test(&self, depth_test: DepthTestDescriptor) {
        let compare = compare_op_to_vk(depth_test.func);
        let mut state = self.state.lock();
        if state.depth_stencil.depth_test == depth_test.test_enable
            && state.depth_stencil.depth_write == depth_test.write_enable
            && state.depth_stencil.depth_compare == compare
        {
            return;
        }
        state.depth_stencil.depth_test = depth_test.test_enable;
        state.depth_stencil.depth_write = depth_test.write_enable;
        state.depth_stencil.depth_compare = compare;
        if !self.device.extended_dynamic_state_supported() {
            state.cached_pso = None;
        }
        state.dyn_state_gen = state.dyn_state_gen.wrapping_add(1);
    }

    fn set_face_culling(&self, enable: bool, face: Face) {
        let cull = if enable {
            cull_mode_to_vk(face)
        } else {
            vk::CullModeFlags::NONE
        };
        let mut state = self.state.lock();
        if state.rasterizer.cull_mode == cull {
            return;
        }
        state.rasterizer.cull_mode = cull;
        if !self.device.extended_dynamic_state_supported() {
            state.cached_pso = None;
        }
        state.dyn_state_gen = state.dyn_state_gen.wrapping_add(1);
    }

    fn set_front_face(&self, front_face: FrontFace) {
        let ff = front_face_to_vk(front_face);
        let mut state = self.state.lock();
        if state.rasterizer.front_face == ff {
            return;
        }
        state.rasterizer.front_face = ff;
        if !self.device.extended_dynamic_state_supported() {
            state.cached_pso = None;
        }
        state.dyn_state_gen = state.dyn_state_gen.wrapping_add(1);
    }

    fn set_alpha_test(&self, _enable: bool, _reference: f32, _op: CompareOp) {}

    fn set_line_parameters(&self, width: f32, _smooth: bool) {
        let mut state = self.state.lock();
        if state.rasterizer.line_width.to_bits() == width.to_bits() {
            return;
        }
        state.rasterizer.line_width = width;
        state.cached_pso = None;
    }

    fn set_logic_op_state(&self, enable: bool, op: LogicalOp) {
        let vk_op = logic_op_to_vk(op);
        let mut state = self.state.lock();
        if state.logic_op_enable == enable && state.logic_op == vk_op {
            return;
        }
        state.logic_op_enable = enable;
        state.logic_op = vk_op;
        state.cached_pso = None;
    }

    fn set_multisample_state(&self, multisample: MultisampleDescriptor) {
        let mut state = self.state.lock();
        if state.alpha_to_coverage_enable == multisample.alpha_to_coverage_enable
            && state.alpha_to_one_enable == multisample.alpha_to_one_enable
        {
            return;
        }
        state.alpha_to_coverage_enable = multisample.alpha_to_coverage_enable;
        state.alpha_to_one_enable = multisample.alpha_to_one_enable;
        state.cached_pso = None;
    }

    fn set_patch_parameters(&self, vertices: i32, _outer_level: &[f32], _inner_level: &[f32]) {
        let cp = u32::try_from(vertices).unwrap_or(1).max(1);
        let mut state = self.state.lock();
        if state.patch_control_points == cp {
            return;
        }
        state.patch_control_points = cp;
        state.cached_pso = None;
    }

    fn set_point_parameters(
        &self,
        _size: f32,
        _is_program_point_size: bool,
        _enable_point_sprite: bool,
        _origin: Origin,
    ) {
    }

    fn set_polygon_mode(&self, front_mode: PolygonMode, _back_mode: PolygonMode) {
        let mode = polygon_mode_to_vk(front_mode);
        let mut state = self.state.lock();
        if state.rasterizer.polygon_mode == mode {
            return;
        }
        state.rasterizer.polygon_mode = mode;
        state.cached_pso = None;
    }

    fn set_primitive_restart(&self, enable: bool, _index: i32) {
        let mut state = self.state.lock();
        if state.primitive_restart == enable {
            return;
        }
        state.primitive_restart = enable;
        state.dyn_state_gen = state.dyn_state_gen.wrapping_add(1);
    }

    fn set_rasterizer_discard(&self, discard: bool) {
        let mut state = self.state.lock();
        if state.rasterizer.discard == discard {
            return;
        }
        state.rasterizer.discard = discard;
        state.cached_pso = None;
        state.dyn_state_gen = state.dyn_state_gen.wrapping_add(1);
    }

    fn set_render_target_color_masks(&self, component_mask: &[u32]) {
        let mut state = self.state.lock();
        let mut changed = false;
        for (i, &mask) in component_mask
            .iter()
            .take(MAX_COLOR_ATTACHMENTS)
            .enumerate()
        {
            let new_mask = vk::ColorComponentFlags::from_raw(mask & 0xF);
            if state.blends[i].write_mask != new_mask {
                state.blends[i].write_mask = new_mask;
                changed = true;
            }
        }
        if changed {
            state.cached_pso = None;
            state.blend_fingerprint = None;
        }
    }

    fn set_scissors(&self, regions: &[Rectangle<i32>]) {
        let new_clear = regions.first().copied();
        let mut buf = [vk::Rect2D::default(); 16];
        let count = regions.len().min(16);
        for (dst, r) in buf.iter_mut().zip(regions.iter().take(count)) {
            let x = r.x.max(0);
            let y = r.y.max(0);
            let width = if r.x < 0 {
                r.width.saturating_add(r.x).max(0)
            } else {
                r.width.max(0)
            };
            let height = if r.y < 0 {
                r.height.saturating_add(r.y).max(0)
            } else {
                r.height.max(0)
            };
            *dst = vk::Rect2D {
                offset: vk::Offset2D { x, y },
                extent: vk::Extent2D {
                    width: u32::try_from(width).unwrap_or(0),
                    height: u32::try_from(height).unwrap_or(0),
                },
            };
        }
        let mut state = self.state.lock();
        if state.clear_scissor == new_clear && state.scissors.as_slice() == &buf[..count] {
            return;
        }
        state.clear_scissor = new_clear;
        state.scissors.clear();
        state.scissors.extend_from_slice(&buf[..count]);
        state.dyn_state_gen = state.dyn_state_gen.wrapping_add(1);
    }

    fn set_stencil_test(&self, stencil_test: StencilTestDescriptor) {
        let front = stencil_face_to_vk(
            stencil_test.front_s_fail,
            stencil_test.front_dp_pass,
            stencil_test.front_dp_fail,
            stencil_test.front_func,
            stencil_test.front_func_ref,
            stencil_test.front_func_mask,
            stencil_test.front_mask,
        );
        let back = stencil_face_to_vk(
            stencil_test.back_s_fail,
            stencil_test.back_dp_pass,
            stencil_test.back_dp_fail,
            stencil_test.back_func,
            stencil_test.back_func_ref,
            stencil_test.back_func_mask,
            stencil_test.back_mask,
        );
        let mut state = self.state.lock();
        if state.depth_stencil.stencil_test == stencil_test.test_enable
            && stencil_op_eq(state.depth_stencil.stencil_front, front)
            && stencil_op_eq(state.depth_stencil.stencil_back, back)
        {
            return;
        }
        state.depth_stencil.stencil_test = stencil_test.test_enable;
        state.depth_stencil.stencil_front = front;
        state.depth_stencil.stencil_back = back;
        if !self.device.extended_dynamic_state_supported() {
            state.cached_pso = None;
        }
        state.dyn_state_gen = state.dyn_state_gen.wrapping_add(1);
    }

    fn set_user_clip_distance(&self, _index: i32, _enable_clip: bool) {}

    fn set_vertex_attribs(&self, vertex_attribs: &[VertexAttribDescriptor]) {
        let mut state = self.state.lock();
        if state.vertex_attribs.as_slice() == vertex_attribs {
            return;
        }
        state.vertex_attribs.clear();
        state.vertex_attribs.extend_from_slice(vertex_attribs);
        state.cached_pso = None;
        state.vertex_fingerprint = None;
        state.vb_ib_gen = state.vb_ib_gen.wrapping_add(1);
    }

    fn set_vertex_buffers(&self, vertex_buffers: &[VertexBufferDescriptor]) {
        let mut state = self.state.lock();
        if state.vertex_buffers.as_slice() == vertex_buffers {
            return;
        }
        let layout_changed = state.vertex_buffers.len() != vertex_buffers.len()
            || state
                .vertex_buffers
                .iter()
                .zip(vertex_buffers.iter())
                .any(|(a, b)| {
                    a.stride != b.stride
                        || a.divisor != b.divisor
                        || (a.buffer.handle == BufferHandle::NULL)
                            != (b.buffer.handle == BufferHandle::NULL)
                });
        state.vertex_buffers.clear();
        state.vertex_buffers.extend_from_slice(vertex_buffers);
        if layout_changed {
            state.cached_pso = None;
            state.vertex_fingerprint = None;
        }
        state.vb_ib_gen = state.vb_ib_gen.wrapping_add(1);
    }

    fn set_viewports(&self, viewports: &[Viewport]) {
        const MAX_VP_BOUND: f32 = 65_536.0;
        const MAX_VP_DIM: f32 = 32_768.0;
        let sanitize_bound = |v: f32| {
            if v.is_finite() {
                v.clamp(-MAX_VP_BOUND, MAX_VP_BOUND)
            } else {
                0.0
            }
        };
        let sanitize_dim = |v: f32| {
            if !v.is_finite() || v == 0.0 {
                1.0
            } else {
                v.clamp(-MAX_VP_DIM, MAX_VP_DIM)
            }
        };
        let mut buf = [vk::Viewport::default(); 16];
        let count = viewports.len().min(16);
        for (dst, v) in buf.iter_mut().zip(viewports.iter().take(count)) {
            let min_d = if v.depth_near.is_finite() {
                v.depth_near.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let max_d = if v.depth_far.is_finite() {
                v.depth_far.clamp(0.0, 1.0)
            } else {
                1.0
            };
            *dst = vk::Viewport {
                x: sanitize_bound(v.region.x),
                y: sanitize_bound(v.region.y),
                width: sanitize_dim(v.region.width),
                height: sanitize_dim(v.region.height),
                min_depth: min_d,
                max_depth: max_d,
            };
        }
        let mut state = self.state.lock();
        let same = state.viewports.len() == count
            && state.viewports.iter().zip(&buf[..count]).all(|(a, b)| {
                a.x.to_bits() == b.x.to_bits()
                    && a.y.to_bits() == b.y.to_bits()
                    && a.width.to_bits() == b.width.to_bits()
                    && a.height.to_bits() == b.height.to_bits()
                    && a.min_depth.to_bits() == b.min_depth.to_bits()
                    && a.max_depth.to_bits() == b.max_depth.to_bits()
            });
        if same {
            return;
        }
        state.viewports.clear();
        state.viewports.extend_from_slice(&buf[..count]);
        state.dyn_state_gen = state.dyn_state_gen.wrapping_add(1);
    }

    fn set_index_buffer(&self, buffer: BufferRange, index_type: IndexType) {
        let mut state = self.state.lock();
        let next = Some((buffer, index_type));
        if state.index_buffer == next {
            return;
        }
        state.index_buffer = next;
        state.vb_ib_gen = state.vb_ib_gen.wrapping_add(1);
    }

    fn set_image(&self, stage: ShaderStage, binding: i32, texture: &Self::Texture) {
        let Ok(binding) = u32::try_from(binding) else {
            return;
        };
        let texel = texel_binding_of(texture);
        let entry = if texel.view == vk::BufferView::null() {
            Some((texture.storage_view(), texture.image()))
        } else {
            None
        };
        let mut st = self.state.lock();
        let tb = st.bindings_mut(stage == ShaderStage::Compute);
        if let Some(entry) = entry {
            let had_buf = tb.image_buffers.get(&binding).is_some();
            if !had_buf && tb.images.get(&binding).copied() == Some(entry) {
                drop(st);
                return;
            }
            if had_buf {
                tb.image_buffers.remove(&binding);
                tb.texel_gen = tb.texel_gen.wrapping_add(1);
            }
            tb.images.insert(binding, entry);
            tb.images_gen = tb.images_gen.wrapping_add(1);
        } else {
            let had_img = tb.images.get(&binding).is_some();
            if !had_img && tb.image_buffers.get(&binding).copied() == Some(texel) {
                drop(st);
                return;
            }
            if had_img {
                tb.images.remove(&binding);
            }
            tb.image_buffers.insert(binding, texel);
            tb.images_gen = tb.images_gen.wrapping_add(1);
            tb.texel_gen = tb.texel_gen.wrapping_add(1);
        }
        drop(st);
    }

    fn set_image_array(&self, stage: ShaderStage, binding: i32, array: &Self::ImageArray) {
        let Ok(base) = u32::try_from(binding) else {
            return;
        };
        let snapshot = array.snapshot();
        let mut st = self.state.lock();
        let tb = st.bindings_mut(stage == ShaderStage::Compute);
        let mut images_changed = false;
        let mut buffers_changed = false;
        for (i, slot) in snapshot.into_iter().enumerate() {
            let b = base.saturating_add(u32::try_from(i).unwrap_or(0));
            if slot.is_buffer {
                let next = (slot.buffer_view != vk::BufferView::null()).then_some(TexelBinding {
                    view: slot.buffer_view,
                    handle: slot.buffer_handle,
                    offset: 0,
                    len: 0,
                });
                buffers_changed |= tb.image_buffers.replace_if_changed(b, next);
            } else {
                let next = (slot.image_view != vk::ImageView::null())
                    .then_some((slot.image_view, slot.image));
                images_changed |= tb.images.replace_if_changed(b, next);
            }
        }
        // Rebinding the same array every draw must not invalidate the resolved
        // descriptors or trigger another liveness check.
        if images_changed || buffers_changed {
            tb.validated_live_gen = 0;
            tb.images_gen = tb.images_gen.wrapping_add(1);
        }
        if buffers_changed {
            tb.texel_gen = tb.texel_gen.wrapping_add(1);
        }
        drop(st);
    }

    fn set_image_array_separate(&self, stage: ShaderStage, set: i32, array: &Self::ImageArray) {
        let Ok(set_idx) = u32::try_from(set) else {
            return;
        };
        let snapshot = array.snapshot_arc_with_images();
        let mut st = self.state.lock();
        let tb = st.bindings_mut(stage == ShaderStage::Compute);
        tb.separate_image_arrays.insert(set_idx, snapshot);
        tb.texel_gen = tb.texel_gen.wrapping_add(1);
        drop(st);
    }

    fn set_texture_and_sampler(
        &self,
        stage: ShaderStage,
        binding: i32,
        texture: &Self::Texture,
        sampler: Option<&Self::Sampler>,
    ) {
        let Ok(binding) = u32::try_from(binding) else {
            return;
        };
        let texel = texel_binding_of(texture);
        let entry = if texel.view == vk::BufferView::null() {
            let sampler_handle =
                sampler.map_or_else(|| self.device.dummy_sampler(), VulkanSampler::handle);
            Some((texture.sampled_view(), sampler_handle, texture.image()))
        } else {
            None
        };
        let mut st = self.state.lock();
        let tb = st.bindings_mut(stage == ShaderStage::Compute);
        if let Some(entry) = entry {
            let had_buf = tb.texel_buffers.get(&binding).is_some();
            if !had_buf && tb.textures.get(&binding).copied() == Some(entry) {
                drop(st);
                return;
            }
            if had_buf {
                tb.texel_buffers.remove(&binding);
                tb.texel_gen = tb.texel_gen.wrapping_add(1);
            }
            tb.textures.insert(binding, entry);
            tb.textures_gen = tb.textures_gen.wrapping_add(1);
        } else {
            let had_tex = tb.textures.get(&binding).is_some();
            if !had_tex && tb.texel_buffers.get(&binding).copied() == Some(texel) {
                drop(st);
                return;
            }
            if had_tex {
                tb.textures.remove(&binding);
            }
            tb.texel_buffers.insert(binding, texel);
            tb.textures_gen = tb.textures_gen.wrapping_add(1);
            tb.texel_gen = tb.texel_gen.wrapping_add(1);
        }
        drop(st);
    }

    fn unbind_texture(&self, stage: ShaderStage, binding: i32) {
        let Ok(binding) = u32::try_from(binding) else {
            return;
        };
        let mut st = self.state.lock();
        let tb = st.bindings_mut(stage == ShaderStage::Compute);
        let had_tex = tb.textures.get(&binding).is_some();
        let had_buf = tb.texel_buffers.get(&binding).is_some();
        if !had_tex && !had_buf {
            drop(st);
            return;
        }
        if had_tex {
            tb.textures.remove(&binding);
        }
        if had_buf {
            tb.texel_buffers.remove(&binding);
            tb.texel_gen = tb.texel_gen.wrapping_add(1);
        }
        tb.textures_gen = tb.textures_gen.wrapping_add(1);
        drop(st);
    }

    fn set_texture_array(&self, stage: ShaderStage, binding: i32, array: &Self::TextureArray) {
        let Ok(base) = u32::try_from(binding) else {
            return;
        };
        let snapshot = array.snapshot();
        let mut st = self.state.lock();
        let tb = st.bindings_mut(stage == ShaderStage::Compute);
        let mut textures_changed = false;
        let mut buffers_changed = false;
        for (i, slot) in snapshot.into_iter().enumerate() {
            let b = base.saturating_add(u32::try_from(i).unwrap_or(0));
            if slot.is_buffer {
                let next = (slot.buffer_view != vk::BufferView::null()).then_some(TexelBinding {
                    view: slot.buffer_view,
                    handle: slot.buffer_handle,
                    offset: 0,
                    len: 0,
                });
                buffers_changed |= tb.texel_buffers.replace_if_changed(b, next);
            } else {
                let bound =
                    slot.image_view != vk::ImageView::null() || slot.sampler != vk::Sampler::null();
                let next = bound.then_some((slot.image_view, slot.sampler, slot.image));
                textures_changed |= tb.textures.replace_if_changed(b, next);
            }
        }
        // Rebinding the same array every draw must not invalidate the resolved
        // descriptors or trigger another liveness check.
        if textures_changed || buffers_changed {
            tb.validated_live_gen = 0;
            tb.textures_gen = tb.textures_gen.wrapping_add(1);
        }
        if buffers_changed {
            tb.texel_gen = tb.texel_gen.wrapping_add(1);
        }
        drop(st);
    }

    fn set_texture_array_separate(&self, stage: ShaderStage, set: i32, array: &Self::TextureArray) {
        let Ok(set_idx) = u32::try_from(set) else {
            return;
        };
        let snapshot = array.snapshot_arc_with_images();
        let mut st = self.state.lock();
        let tb = st.bindings_mut(stage == ShaderStage::Compute);
        tb.separate_texture_arrays.insert(set_idx, snapshot);
        tb.texel_gen = tb.texel_gen.wrapping_add(1);
        drop(st);
    }

    fn set_storage_buffers(&self, buffers: &[BufferAssignment]) {
        let mut state = self.state.lock();
        let mut changed = false;
        for a in buffers {
            let Ok(binding) = u32::try_from(a.binding) else {
                continue;
            };
            if a.range.handle == BufferHandle::NULL {
                if state.storage_buffers.get(&binding).is_some() {
                    state.storage_buffers.remove(&binding);
                    changed = true;
                }
            } else if state.storage_buffers.get(&binding).copied() != Some(a.range) {
                state.storage_buffers.insert(binding, a.range);
                changed = true;
            }
        }
        if changed {
            state.ssbo_gen = state.ssbo_gen.wrapping_add(1);
        }
    }

    fn set_uniform_buffers(&self, buffers: &[BufferAssignment]) {
        let mut state = self.state.lock();
        let mut changed = false;
        for a in buffers {
            let Ok(binding) = u32::try_from(a.binding) else {
                continue;
            };
            if a.range.handle == BufferHandle::NULL {
                if state.uniform_buffers.get(&binding).is_some() {
                    state.uniform_buffers.remove(&binding);
                    changed = true;
                }
            } else if state.uniform_buffers.get(&binding).copied() != Some(a.range) {
                state.uniform_buffers.insert(binding, a.range);
                changed = true;
            }
        }
        if changed {
            state.ubo_gen = state.ubo_gen.wrapping_add(1);
        }
    }

    fn set_transform_feedback_buffers(&self, buffers: &[BufferRange]) {
        let mut state = self.state.lock();
        state.tf_buffers = buffers.to_vec();
        state.tf_has_counter_data = false;
    }

    fn barrier(&self) {
        if self.device.is_shutting_down() {
            return;
        }
        // Compute dispatches, transfers, and render passes already order their own
        // writes against every later consumer (`flush_compute_post_barrier`, the
        // transfer post-barriers, and the subpass `0 -> EXTERNAL` dependency). The
        // exception is storage written by graphics shaders and then read by fixed
        // function stages, which only an explicit barrier covers.
        let dev = self.device.device();
        let mut rec = self.device.recorder();
        rec.force_compute_barrier();
        let dirty = rec.consume_full_barrier_needed();
        if let Some(cmd) = rec.active_cmd_in_render_pass() {
            rec.request_full_barrier_after_pass();
            if !dirty || !rec.open_pass_has_self_hazard() {
                return;
            }
            rec.clear_pending_texture_barrier();
            if ryujinx_common::performance_counter::perf_prof::enabled() {
                ryujinx_common::performance_counter::perf_prof::record_vk_barrier_all();
            }
            // Stay inside the active render pass using the subpass 0 -> 0 self-dependency
            // so we avoid ending/reopening the render pass and reloading all attachments.
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags::SHADER_WRITE,
                )
                .dst_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::UNIFORM_READ
                        | vk::AccessFlags::VERTEX_ATTRIBUTE_READ
                        | vk::AccessFlags::INDEX_READ
                        | vk::AccessFlags::INDIRECT_COMMAND_READ,
                );
            // SAFETY: `cmd` is inside a render pass whose `dep_self` matches these masks.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_GRAPHICS,
                    vk::PipelineStageFlags::ALL_GRAPHICS,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
            return;
        }
        if !rec.has_unsynced_graphics_writes() {
            return;
        }
        if let Ok((_, cmd)) = rec.ensure_recording_for_superset_barrier(&self.device) {
            if ryujinx_common::performance_counter::perf_prof::enabled() {
                ryujinx_common::performance_counter::perf_prof::record_vk_barrier_all();
            }
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            let stages = vk::PipelineStageFlags::ALL_GRAPHICS
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER;
            // SAFETY: `cmd` is recording outside a render pass.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    stages,
                    stages,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
            rec.clear_unsynced_graphics_writes();
            let _ = rec.note_barrier_command(&self.device);
        }
    }

    fn command_buffer_barrier(&self) {
        self.barrier();
    }

    fn texture_barrier(&self) {
        if self.device.is_shutting_down() {
            return;
        }
        self.device.recorder().request_texture_barrier(false);
    }

    fn texture_barrier_tiled(&self) {
        if self.device.is_shutting_down() {
            return;
        }
        self.device.recorder().request_texture_barrier(true);
    }

    fn clear_buffer(&self, dest: BufferHandle, offset: i32, size: i32, value: u32) {
        self.buffers.fill(
            dest,
            usize::try_from(offset).unwrap_or(0),
            usize::try_from(size).unwrap_or(0),
            value,
        );
    }

    fn copy_buffer(
        &self,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: i32,
        dst_offset: i32,
        size: i32,
    ) {
        self.buffers.copy(
            src,
            dst,
            usize::try_from(src_offset).unwrap_or(0),
            usize::try_from(dst_offset).unwrap_or(0),
            usize::try_from(size).unwrap_or(0),
        );
    }

    fn draw_texture(
        &self,
        texture: &Self::Texture,
        _sampler: &Self::Sampler,
        src_region: Extents2DF,
        dst_region: Extents2DF,
    ) {
        if texture.image() == vk::Image::null() {
            return;
        }
        let rt_info = {
            let state = self.state.lock();
            state.colors.first().and_then(Option::as_ref).map(|c| {
                (
                    c.image,
                    c.view,
                    c.aspect,
                    c.format,
                    c.width,
                    c.height,
                    c.base_level,
                    c.base_layer,
                    c.is_3d_image,
                    c.layout.clone(),
                )
            })
        };
        let Some((
            rt,
            rt_view,
            rt_aspect,
            rt_format,
            rt_w,
            rt_h,
            rt_lvl,
            rt_lyr,
            rt_is_3d,
            rt_layout,
        )) = rt_info
        else {
            return;
        };
        if !self.device.is_image_view_live(rt_view)
            || texture.aspect() != rt_aspect
            || crate::format_table::vk_format_is_compressed(texture.vk_format())
            || crate::format_table::vk_format_is_compressed(rt_format)
        {
            return;
        }
        let rt_current = rt_layout.get();
        let to_i = |v: f32| num_traits::ToPrimitive::to_i32(&v).unwrap_or(0);
        let sw = i32::try_from(texture.width()).unwrap_or(i32::MAX);
        let sh = i32::try_from(texture.height()).unwrap_or(i32::MAX);
        let dw = i32::try_from(rt_w).unwrap_or(i32::MAX);
        let dh = i32::try_from(rt_h).unwrap_or(i32::MAX);
        let src = [
            to_i(src_region.x1).clamp(0, sw),
            to_i(src_region.y1).clamp(0, sh),
            to_i(src_region.x2).clamp(0, sw),
            to_i(src_region.y2).clamp(0, sh),
        ];
        let dst = [
            to_i(dst_region.x1).clamp(0, dw),
            to_i(dst_region.y1).clamp(0, dh),
            to_i(dst_region.x2).clamp(0, dw),
            to_i(dst_region.y2).clamp(0, dh),
        ];
        if src[0] == src[2] || src[1] == src[3] || dst[0] == dst[2] || dst[1] == dst[3] {
            return;
        }
        let allow_linear = rt_aspect == vk::ImageAspectFlags::COLOR
            && !crate::format_table::vk_format_is_integer(texture.vk_format())
            && !crate::format_table::vk_format_is_integer(rt_format);
        let (src_arr, src_z) = texture.resolve_slice_layer_z(0, 0);
        let (rt_arr, rt_z) = if rt_is_3d {
            (0, i32::try_from(rt_lyr).unwrap_or(0))
        } else {
            (rt_lyr, 0)
        };
        if self
            .device
            .blit_image(
                (
                    texture.image(),
                    texture.current_layout(),
                    texture.aspect(),
                    texture.base_level(),
                    src_arr,
                    src_z,
                ),
                (rt, rt_current, rt_aspect, rt_lvl, rt_arr, rt_z),
                src,
                dst,
                allow_linear,
            )
            .is_ok()
        {
            texture.set_layout(vk::ImageLayout::GENERAL);
            rt_layout.set(vk::ImageLayout::GENERAL);
        }
    }

    fn begin_transform_feedback(&self, _topology: PrimitiveTopology) {
        self.state.lock().tf_active = true;
    }

    fn end_transform_feedback(&self) {
        let mut state = self.state.lock();
        state.tf_active = false;
        state.tf_has_counter_data = false;
    }

    fn try_host_conditional_rendering_value(
        &self,
        value: &Self::CounterEvent,
        compare: u64,
        is_equal: bool,
    ) -> bool {
        let Some((pred_buf, _)) = self.cond_pred_buf.as_ref() else {
            return false;
        };
        let Some(span) = value.async_span() else {
            return false;
        };
        if compare == 0 {
            if let Some((pool, slot)) = span.single_occlusion_slot() {
                return self.arm_single_query_conditional_render(*pred_buf, pool, slot, is_equal);
            }
            if let Some((pool, segments)) = span.occlusion_segments() {
                let pre_slot = span.reduced_pred_slot();
                if pre_slot > crate::queries::QUERY_POOL_SLOTS {
                    self.device.recorder().set_pending_conditional_render(Some((
                        *pred_buf,
                        u64::from(pre_slot) * 4,
                        is_equal,
                    )));
                    return true;
                }
                if let Some(dst_slot) =
                    self.arm_multi_query_conditional_render(*pred_buf, pool, &segments, is_equal)
                {
                    span.set_reduced_pred_slot(dst_slot);
                    return true;
                }
            }
        }
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            static MISS_LOG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if MISS_LOG.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
                eprintln!(
                    "[cond-miss-val] cmp={compare} eq={is_equal} resolved={} segs={}",
                    span.is_resolved(),
                    span.debug_summary(),
                );
            }
        }
        false
    }

    fn try_host_conditional_rendering_event(
        &self,
        value: &Self::CounterEvent,
        compare: &Self::CounterEvent,
        is_equal: bool,
    ) -> bool {
        let Some((pred_buf, _)) = self.cond_pred_buf.as_ref() else {
            return false;
        };
        let (Some(a), Some(b)) = (value.async_span(), compare.async_span()) else {
            return false;
        };
        if crate::queries::AsyncCounterSpan::is_same_value(a, b) {
            return self.arm_const_zero_conditional_render(*pred_buf, is_equal);
        }
        if let Some((pool, slot)) =
            crate::queries::AsyncCounterSpan::diff_single_occlusion_slot(a, b)
        {
            return self.arm_single_query_conditional_render(*pred_buf, pool, slot, is_equal);
        }
        if let Some(pre_slot) = crate::queries::AsyncCounterSpan::diff_pre_reduced_slot(a, b) {
            self.device.recorder().set_pending_conditional_render(Some((
                *pred_buf,
                u64::from(pre_slot) * 4,
                is_equal,
            )));
            return true;
        }
        if let Some((pool, segments)) =
            crate::queries::AsyncCounterSpan::diff_occlusion_segments(a, b)
        {
            if let Some(dst_slot) =
                self.arm_multi_query_conditional_render(*pred_buf, pool, &segments, is_equal)
            {
                if let Some(delta) = crate::queries::AsyncCounterSpan::single_hop_delta(a, b) {
                    delta.set_reduced_pred_slot(dst_slot);
                }
                return true;
            }
        }
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            static MISS_LOG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if MISS_LOG.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
                eprintln!(
                    "[cond-miss-evt] eq={is_equal} a=[{}] b=[{}]",
                    a.debug_summary(),
                    b.debug_summary(),
                );
            }
        }
        false
    }

    fn begin_host_conditional_rendering_value(
        &self,
        value: &Self::CounterEvent,
        compare: u64,
        is_equal: bool,
    ) {
        if !self.try_host_conditional_rendering_value(value, compare, is_equal) {
            value.flush();
            let equal = value.poll_result().unwrap_or(0) == compare;
            self.arm_known_condition(equal == is_equal);
        }
    }

    fn begin_host_conditional_rendering_event(
        &self,
        value: &Self::CounterEvent,
        compare: &Self::CounterEvent,
        is_equal: bool,
    ) {
        if !self.try_host_conditional_rendering_event(value, compare, is_equal) {
            value.flush();
            compare.flush();
            let equal = value.poll_result().unwrap_or(0) == compare.poll_result().unwrap_or(0);
            self.arm_known_condition(equal == is_equal);
        }
    }

    fn end_host_conditional_rendering(&self) {
        self.device.recorder().set_pending_conditional_render(None);
    }

    fn try_host_conditional_rendering_dyn_value(
        &self,
        value: &dyn ryujinx_graphics_gal::CounterEvent,
        compare: u64,
        is_equal: bool,
    ) -> bool {
        let Some(vk_evt) = value
            .as_any()
            .and_then(|a| a.downcast_ref::<crate::resources::VulkanCounterEvent>())
        else {
            return false;
        };
        self.try_host_conditional_rendering_value(vk_evt, compare, is_equal)
    }

    fn try_host_conditional_rendering_dyn_event(
        &self,
        value: &dyn ryujinx_graphics_gal::CounterEvent,
        compare: &dyn ryujinx_graphics_gal::CounterEvent,
        is_equal: bool,
    ) -> bool {
        let (Some(v), Some(c)) = (
            value
                .as_any()
                .and_then(|a| a.downcast_ref::<crate::resources::VulkanCounterEvent>()),
            compare
                .as_any()
                .and_then(|a| a.downcast_ref::<crate::resources::VulkanCounterEvent>()),
        ) else {
            return false;
        };
        self.try_host_conditional_rendering_event(v, c, is_equal)
    }
}

impl VulkanPipeline {
    /// Predicate the commands recorded next on the armed host condition, if there is
    /// one. Every draw and clear has to go through this, since the frontend no longer
    /// skips them once it has handed the condition over.
    ///
    /// `cmd` must be inside a render pass. Pass the result to [`Self::end_predicate`]
    /// before the subpass ends.
    fn begin_predicate(
        &self,
        rec: &crate::cb_pool::CommandRecorder,
        cmd: vk::CommandBuffer,
    ) -> Option<&ash::ext::conditional_rendering::Device> {
        let (buffer, offset, inverted) = rec.pending_conditional_render()?;
        let loader = self.device.conditional_rendering_loader()?;
        let flags = if inverted {
            vk::ConditionalRenderingFlagsEXT::INVERTED
        } else {
            vk::ConditionalRenderingFlagsEXT::empty()
        };
        let begin_info = vk::ConditionalRenderingBeginInfoEXT::default()
            .buffer(buffer)
            .offset(offset)
            .flags(flags);
        // SAFETY: `cmd` is recording inside a render pass; `buffer` is live and `offset`
        // is 4-byte aligned; matched by `end_predicate` in the same subpass.
        unsafe { (loader.fp().cmd_begin_conditional_rendering_ext)(cmd, &raw const begin_info) };
        Some(loader)
    }

    /// End the predicate started by [`Self::begin_predicate`], if any.
    fn end_predicate(
        predicate: Option<&ash::ext::conditional_rendering::Device>,
        cmd: vk::CommandBuffer,
    ) {
        if let Some(loader) = predicate {
            // SAFETY: matches the begin recorded into `cmd` in the same subpass.
            unsafe { (loader.fp().cmd_end_conditional_rendering_ext)(cmd) };
        }
    }

    /// Arms `VK_EXT_conditional_rendering` for a single hardware occlusion query
    /// using the 1:1 shadow predicate buffer. When the occlusion query was ended
    /// in an earlier render pass (the common prepass -> main-pass case), its slot
    /// is ALREADY copied into `pred_buf` so this binds the predicate with ZERO
    /// render-pass breaks, ZERO copies, and ZERO pipeline barriers.
    fn arm_single_query_conditional_render(
        &self,
        pred_buf: vk::Buffer,
        pool: vk::QueryPool,
        slot: u32,
        inverted: bool,
    ) -> bool {
        if slot >= crate::queries::QUERY_POOL_SLOTS {
            return false;
        }
        let pred_offset = u64::from(slot) * 4;
        let mut rec = self.device.recorder();
        if rec.is_occ_slot_copied(pool, slot) {
            rec.set_pending_conditional_render(Some((pred_buf, pred_offset, inverted)));
            return true;
        }
        // Query was recorded inside the currently open render pass (or prior to
        // shadow tracking): close the pass (which batch-copies all ended occlusion
        // queries in one shot), then fallback-copy only if still not marked copied.
        rec.end_render_pass_reason(&self.device, 2);
        if !rec.is_occ_slot_copied(pool, slot) {
            let Ok((_, cmd)) = rec.ensure_recording(&self.device) else {
                return false;
            };
            let dev = self.device.device();
            let barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(pred_buf)
                .offset(pred_offset)
                .size(4);
            // SAFETY: `cmd` is recording outside a render pass; `pool` + `slot`
            // were recorded before this point and `pred_buf` covers `[pred_offset, +4)`.
            unsafe {
                dev.cmd_copy_query_pool_results(
                    cmd,
                    pool,
                    slot,
                    1,
                    pred_buf,
                    pred_offset,
                    4,
                    vk::QueryResultFlags::WAIT,
                );
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[barrier],
                    &[],
                );
            }
            rec.mark_occ_slot_copied(pool, slot);
            let _ = rec.note_command(&self.device);
        }
        rec.set_pending_conditional_render(Some((pred_buf, pred_offset, inverted)));
        true
    }

    /// Arms `VK_EXT_conditional_rendering` for a multi-draw occlusion span (up
    /// to 4 contiguous slot ranges) by OR-reducing the shadow predicate slots
    /// on GPU into a ring-allocated `u32` slot in `pred_buf` with ZERO CPU stalls.
    fn arm_multi_query_conditional_render(
        &self,
        pred_buf: vk::Buffer,
        pool: vk::QueryPool,
        segments: &[(u32, u32)],
        inverted: bool,
    ) -> Option<u32> {
        let reducer = self.cond_pred_reducer.as_ref()?;
        if segments.is_empty() || segments.len() > 4 {
            return None;
        }
        let mut rec = self.device.recorder();
        // Close any open render pass first (batch-copying ended occlusion slots
        // into `pred_buf` with a TRANSFER -> COMPUTE_SHADER | CONDITIONAL barrier).
        rec.end_render_pass_reason(&self.device, 2);
        let Ok((_, cmd)) = rec.ensure_recording(&self.device) else {
            return None;
        };
        let dev = self.device.device();
        let mut copied_any = false;
        for &(first, count) in segments {
            if count == 0 || first.saturating_add(count) > crate::queries::QUERY_POOL_SLOTS {
                return None;
            }
            let all_copied = (first..first + count).all(|s| rec.is_occ_slot_copied(pool, s));
            if !all_copied {
                // SAFETY: `cmd` is recording outside a render pass; slots in
                // `[first..first+count)` were recorded before this point.
                unsafe {
                    dev.cmd_copy_query_pool_results(
                        cmd,
                        pool,
                        first,
                        count,
                        pred_buf,
                        u64::from(first) * 4,
                        4,
                        vk::QueryResultFlags::WAIT,
                    );
                }
                for s in first..first + count {
                    rec.mark_occ_slot_copied(pool, s);
                }
                copied_any = true;
            }
        }
        if copied_any {
            let xfer_barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(pred_buf)
                .offset(0)
                .size(u64::from(crate::queries::QUERY_POOL_SLOTS) * 4);
            // SAFETY: `cmd` is recording outside a render pass.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[xfer_barrier],
                    &[],
                );
            }
        }

        let dst_slot = reducer.next_dst_slot();
        let dst_offset = u64::from(dst_slot) * 4;
        let mut pc = [0u32; 9];
        pc[0] = dst_slot;
        for (i, &(first, count)) in segments.iter().enumerate() {
            pc[1 + i * 2] = first;
            pc[2 + i * 2] = count;
        }
        let mut pc_bytes = [0u8; 36];
        for (i, &w) in pc.iter().enumerate() {
            pc_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let post_barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(pred_buf)
            .offset(dst_offset)
            .size(4);
        // SAFETY: `cmd` is recording outside a render pass; `reducer` pipeline,
        // layout, descriptor set, and `pred_buf` are live for this submission.
        unsafe {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, reducer.pipeline);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                reducer.pipeline_layout,
                0,
                &[reducer.desc_set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                reducer.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &pc_bytes,
            );
            dev.cmd_dispatch(cmd, 1, 1, 1);
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT,
                vk::DependencyFlags::empty(),
                &[],
                &[post_barrier],
                &[],
            );
        }
        rec.clear_bound_compute_pipeline();
        let _ = rec.note_command(&self.device);
        rec.set_pending_conditional_render(Some((pred_buf, dst_offset, inverted)));
        drop(rec);
        Some(dst_slot)
    }

    /// Render or skip the following draws according to a condition decided on the
    /// CPU: the caller of `begin_host_conditional_rendering_*` can no longer drop
    /// them itself when the GPU has nothing to predicate on, such as a counter that
    /// resolved in the meantime.
    fn arm_known_condition(&self, met: bool) {
        let skips = !met
            && self
                .cond_pred_buf
                .as_ref()
                .is_some_and(|&(buf, _)| self.arm_const_zero_conditional_render(buf, false));
        if !skips {
            self.device.recorder().set_pending_conditional_render(None);
        }
    }

    /// Arms a constant `0u32` predicate for provably-equal counter spans with
    /// ZERO render-pass breaks: `inverted == true` (`0 == 0` -> always render)
    /// disables conditional rendering entirely; `inverted == false` (`0 != 0` ->
    /// always skip) binds the once-initialized permanent `0u32` tail slot.
    fn arm_const_zero_conditional_render(&self, pred_buf: vk::Buffer, inverted: bool) -> bool {
        let mut rec = self.device.recorder();
        if inverted {
            rec.set_pending_conditional_render(None);
            return true;
        }
        let pred_offset = u64::from(crate::queries::QUERY_POOL_SLOTS) * 4;
        if !rec.ensure_const_zero_pred(&self.device, pred_buf, pred_offset) {
            return false;
        }
        rec.set_pending_conditional_render(Some((pred_buf, pred_offset, false)));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::VulkanPipeline;
    use crate::buffer::BufferRegistry;
    use crate::device::VulkanDevice;
    use crate::{VulkanProgram, VulkanTexture};
    use ryujinx_graphics_gal::{
        BlendDescriptor, BlendFactor, BlendOp, BufferRange, ColorF, Format, IndexType, Pipeline,
        ShaderSource, ShaderStage, TargetLanguage, VertexAttribDescriptor, VertexBufferDescriptor,
    };
    use std::sync::Arc;

    fn spirv_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn spirv_source(words: &[u32], stage: ShaderStage) -> ShaderSource {
        ShaderSource {
            code: None,
            binary_code: Some(spirv_bytes(words)),
            stage,
            language: TargetLanguage::Spirv,
        }
    }

    const BLACK: ColorF = ColorF {
        red: 0.0,
        green: 0.0,
        blue: 0.0,
        alpha: 1.0,
    };
    const RED: ColorF = ColorF {
        red: 1.0,
        green: 0.0,
        blue: 0.0,
        alpha: 1.0,
    };
    const WHITE: ColorF = ColorF {
        red: 1.0,
        green: 1.0,
        blue: 1.0,
        alpha: 1.0,
    };

    #[test]
    fn renders_a_triangle_through_the_gal_pipeline() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.draw(3, 1, 0, 0);

        let (pixels, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
            .expect("readback");
        for texel in pixels.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "triangle rendered green via GAL pipeline"
            );
        }
    }

    #[test]
    fn rasterizer_state_culls_and_discards() {
        use ryujinx_graphics_gal::{Face, FrontFace};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);

        let read = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
                .expect("readback")
                .0
        };
        let all = |pixels: &[u8], texel: [u8; 4]| pixels.chunks_exact(4).all(|t| t == texel);

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all(&read(), [0, 255, 0, 255]),
            "control draw renders the green triangle"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_face_culling(true, Face::FrontAndBack);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all(&read(), [0, 0, 0, 255]),
            "culling both faces discards the triangle"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_face_culling(false, Face::Back);
        pipeline.set_rasterizer_discard(true);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all(&read(), [0, 0, 0, 255]),
            "rasterizer discard produces no fragments"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_rasterizer_discard(false);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all(&read(), [0, 255, 0, 255]),
            "clearing discard restores rendering"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_face_culling(true, Face::Back);
        pipeline.set_front_face(FrontFace::CounterClockwise);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all(&read(), [0, 255, 0, 255]),
            "CCW front face keeps the CCW triangle under back-face culling"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_front_face(FrontFace::Clockwise);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all(&read(), [0, 0, 0, 255]),
            "CW front face makes the CCW triangle back-facing"
        );
    }

    #[test]
    fn blend_state_blends_over_the_cleared_background() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);

        let read = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
                .expect("readback")
                .0
        };
        let half_blend = BlendDescriptor {
            enable: true,
            blend_constant: ColorF {
                red: 0.5,
                green: 0.5,
                blue: 0.5,
                alpha: 0.5,
            },
            color_op: BlendOp::Add,
            color_src_factor: BlendFactor::ConstantColor,
            color_dst_factor: BlendFactor::OneMinusConstantColor,
            alpha_op: BlendOp::Add,
            alpha_src_factor: BlendFactor::ConstantAlpha,
            alpha_dst_factor: BlendFactor::OneMinusConstantAlpha,
        };

        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        pipeline.draw(3, 1, 0, 0);
        for texel in read().chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "blend off writes the source colour"
            );
        }

        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        pipeline.set_blend_state(0, half_blend);
        pipeline.draw(3, 1, 0, 0);
        for texel in read().chunks_exact(4) {
            assert!(
                (127..=128).contains(&texel[0]),
                "blended red channel ~half: {texel:?}"
            );
            assert!(
                (127..=128).contains(&texel[1]),
                "blended green channel ~half: {texel:?}"
            );
            assert_eq!(texel[2], 0, "blue stays zero: {texel:?}");
            assert_eq!(texel[3], 255, "alpha blends to one: {texel:?}");
        }

        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        pipeline.set_blend_state(
            0,
            BlendDescriptor {
                enable: false,
                ..half_blend
            },
        );
        pipeline.draw(3, 1, 0, 0);
        for texel in read().chunks_exact(4) {
            assert_eq!(texel, [0, 255, 0, 255], "disabling blend overwrites again");
        }

        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        pipeline.set_blend_state(
            0,
            BlendDescriptor {
                enable: true,
                blend_constant: ColorF {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 0.0,
                },
                color_op: BlendOp::Add,
                color_src_factor: BlendFactor::Zero,
                color_dst_factor: BlendFactor::One,
                alpha_op: BlendOp::Add,
                alpha_src_factor: BlendFactor::Zero,
                alpha_dst_factor: BlendFactor::One,
            },
        );
        pipeline.draw(3, 1, 0, 0);
        for texel in read().chunks_exact(4) {
            assert_eq!(
                texel,
                [255, 0, 0, 255],
                "src*0 + dst*1 keeps the destination (red)"
            );
        }
    }

    #[test]
    fn depth_test_occludes_through_the_gal_pipeline() {
        use crate::shaders::{DEPTH_COLOR_VERT_SPV, VERTEX_COLOR_FRAG_SPV};
        use ryujinx_graphics_gal::{CompareOp, DepthTestDescriptor};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let verts: [[f32; 6]; 6] = [
            [-1.0, -1.0, 0.25, 0.0, 1.0, 0.0],
            [3.0, -1.0, 0.25, 0.0, 1.0, 0.0],
            [-1.0, 3.0, 0.25, 0.0, 1.0, 0.0],
            [-1.0, -1.0, 0.75, 1.0, 0.0, 0.0],
            [3.0, -1.0, 0.75, 1.0, 0.0, 0.0],
            [-1.0, 3.0, 0.75, 1.0, 0.0, 0.0],
        ];
        let vertex_data: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let index_bytes: Vec<u8> = [0u16, 1, 2, 3, 4, 5]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();

        let vb = buffers.create(&device, vertex_data.len()).expect("vb");
        buffers.set_data(vb, 0, &vertex_data);
        let ib = buffers.create(&device, index_bytes.len()).expect("ib");
        buffers.set_data(ib, 0, &index_bytes);

        let shaders = [
            spirv_source(DEPTH_COLOR_VERT_SPV, ShaderStage::Vertex),
            spirv_source(VERTEX_COLOR_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");
        let ds = VulkanTexture::new_depth(Arc::clone(&device), 8, 8, Format::D32FloatS8Uint)
            .expect("depth target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], Some(&ds));
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vb,
                offset: 0,
                size: i32::try_from(vertex_data.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ib,
                offset: 0,
                size: i32::try_from(index_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );

        let read = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
                .expect("readback")
                .0
        };
        let all = |pixels: &[u8], texel: [u8; 4]| pixels.chunks_exact(4).all(|t| t == texel);

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        assert!(
            all(&read(), [255, 0, 0, 255]),
            "no depth test: last-drawn far red wins"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_depth_test(DepthTestDescriptor {
            test_enable: true,
            write_enable: true,
            func: CompareOp::Less,
        });
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        assert!(
            all(&read(), [0, 255, 0, 255]),
            "LESS depth test occludes the far red triangle"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_depth_test(DepthTestDescriptor {
            test_enable: false,
            write_enable: false,
            func: CompareOp::Less,
        });
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        assert!(
            all(&read(), [255, 0, 0, 255]),
            "disabling depth test restores last-drawn-wins"
        );

        buffers.clear(&device);
    }

    #[test]
    fn stencil_test_masks_through_the_gal_pipeline() {
        use crate::shaders::{DEPTH_COLOR_VERT_SPV, VERTEX_COLOR_FRAG_SPV};
        use ryujinx_graphics_gal::{CompareOp, StencilOp, StencilTestDescriptor};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let verts: [[f32; 6]; 6] = [
            [-1.0, -1.0, 0.5, 0.0, 1.0, 0.0],
            [3.0, -1.0, 0.5, 0.0, 1.0, 0.0],
            [-1.0, 3.0, 0.5, 0.0, 1.0, 0.0],
            [-1.0, -1.0, 0.5, 1.0, 0.0, 0.0],
            [3.0, -1.0, 0.5, 1.0, 0.0, 0.0],
            [-1.0, 3.0, 0.5, 1.0, 0.0, 0.0],
        ];
        let vertex_data: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let index_bytes: Vec<u8> = [0u16, 1, 2, 3, 4, 5]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();

        let vb = buffers.create(&device, vertex_data.len()).expect("vb");
        buffers.set_data(vb, 0, &vertex_data);
        let ib = buffers.create(&device, index_bytes.len()).expect("ib");
        buffers.set_data(ib, 0, &index_bytes);

        let shaders = [
            spirv_source(DEPTH_COLOR_VERT_SPV, ShaderStage::Vertex),
            spirv_source(VERTEX_COLOR_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");
        let ds = VulkanTexture::new_depth(Arc::clone(&device), 8, 8, Format::D32FloatS8Uint)
            .expect("depth stencil target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], Some(&ds));
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vb,
                offset: 0,
                size: i32::try_from(vertex_data.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ib,
                offset: 0,
                size: i32::try_from(index_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );

        let read = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
                .expect("readback")
                .0
        };
        let all = |pixels: &[u8], texel: [u8; 4]| pixels.chunks_exact(4).all(|t| t == texel);

        let stencil = StencilTestDescriptor {
            test_enable: true,
            front_func: CompareOp::Equal,
            front_s_fail: StencilOp::Keep,
            front_dp_pass: StencilOp::IncrementAndClamp,
            front_dp_fail: StencilOp::Keep,
            front_func_ref: 0,
            front_func_mask: 0xFF,
            front_mask: 0xFF,
            back_func: CompareOp::Equal,
            back_s_fail: StencilOp::Keep,
            back_dp_pass: StencilOp::IncrementAndClamp,
            back_dp_fail: StencilOp::Keep,
            back_func_ref: 0,
            back_func_mask: 0xFF,
            back_mask: 0xFF,
        };

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        assert!(
            all(&read(), [255, 0, 0, 255]),
            "no stencil test: last-drawn red wins"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_stencil_test(stencil);
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        assert!(
            all(&read(), [0, 255, 0, 255]),
            "stencil test masks the second (red) triangle"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_stencil_test(StencilTestDescriptor {
            test_enable: false,
            ..stencil
        });
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        assert!(
            all(&read(), [255, 0, 0, 255]),
            "disabling stencil test restores last-drawn-wins"
        );

        buffers.clear(&device);
    }

    #[test]
    fn viewport_and_scissor_restrict_the_drawn_region() {
        use ryujinx_graphics_gal::{Rectangle, Viewport, ViewportSwizzle};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);

        let read = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
                .expect("readback")
                .0
        };
        let green_at = |px: &[u8], x: usize, y: usize| {
            px[(y * 8 + x) * 4..(y * 8 + x) * 4 + 4] == [0, 255, 0, 255]
        };
        let only_sub_region = |px: &[u8]| {
            (0..8).all(|y| {
                (0..8).all(|x| {
                    let inside = (2..6).contains(&x) && (2..6).contains(&y);
                    green_at(px, x, y) == inside
                })
            })
        };

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            (0..64).all(|i| read()[i * 4..i * 4 + 4] == [0, 255, 0, 255]),
            "control draw fills the target"
        );

        pipeline.set_scissors(&[]);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_scissors(&[Rectangle::new(2, 2, 4, 4)]);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            only_sub_region(&read()),
            "scissor clips the draw to the sub-region"
        );

        pipeline.set_scissors(&[]);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_viewports(&[Viewport::new(
            Rectangle::new(2.0, 2.0, 4.0, 4.0),
            ViewportSwizzle::PositiveX,
            ViewportSwizzle::PositiveY,
            ViewportSwizzle::PositiveZ,
            ViewportSwizzle::PositiveW,
            0.0,
            1.0,
        )]);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            only_sub_region(&read()),
            "viewport maps the draw into the sub-region"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_viewports(&[]);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            (0..64).all(|i| read()[i * 4..i * 4 + 4] == [0, 255, 0, 255]),
            "clearing viewport/scissor restores the full draw",
        );
    }

    #[test]
    fn color_write_mask_blocks_channels_through_the_gal_pipeline() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);

        let read = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
                .expect("readback")
                .0
        };
        let all = |pixels: &[u8], texel: [u8; 4]| pixels.chunks_exact(4).all(|t| t == texel);

        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all(&read(), [0, 255, 0, 255]),
            "full mask writes the green source"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        pipeline.set_render_target_color_masks(&[0b1110]);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all(&read(), [255, 255, 0, 255]),
            "masking red keeps the cleared red channel"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        pipeline.set_render_target_color_masks(&[0b1111]);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all(&read(), [0, 255, 0, 255]),
            "restoring the mask writes green again"
        );
    }

    #[test]
    fn depth_bias_pushes_geometry_through_the_gal_pipeline() {
        use crate::shaders::{DEPTH_COLOR_VERT_SPV, VERTEX_COLOR_FRAG_SPV};
        use ryujinx_graphics_gal::{CompareOp, DepthTestDescriptor, PolygonModeMask};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let verts: [[f32; 6]; 3] = [
            [-1.0, -1.0, 1.0, 0.0, 1.0, 0.0],
            [3.0, -1.0, 1.0, 0.0, 1.0, 0.0],
            [-1.0, 3.0, 1.0, 0.0, 1.0, 0.0],
        ];
        let vertex_data: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let index_bytes: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();

        let vb = buffers.create(&device, vertex_data.len()).expect("vb");
        buffers.set_data(vb, 0, &vertex_data);
        let ib = buffers.create(&device, index_bytes.len()).expect("ib");
        buffers.set_data(ib, 0, &index_bytes);

        let shaders = [
            spirv_source(DEPTH_COLOR_VERT_SPV, ShaderStage::Vertex),
            spirv_source(VERTEX_COLOR_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");
        let ds = VulkanTexture::new_depth(Arc::clone(&device), 8, 8, Format::D32FloatS8Uint)
            .expect("depth target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], Some(&ds));
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vb,
                offset: 0,
                size: i32::try_from(vertex_data.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ib,
                offset: 0,
                size: i32::try_from(index_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );

        let read = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
                .expect("readback")
                .0
        };
        let all = |pixels: &[u8], texel: [u8; 4]| pixels.chunks_exact(4).all(|t| t == texel);

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all(&read(), [0, 255, 0, 255]),
            "no depth test: the far-plane triangle draws"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_depth_test(DepthTestDescriptor {
            test_enable: true,
            write_enable: true,
            func: CompareOp::Less,
        });
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all(&read(), [0, 0, 0, 255]),
            "without bias the equal-depth triangle fails LESS"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_depth_bias(PolygonModeMask::FILL, 0.0, -512.0, 0.0);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all(&read(), [0, 255, 0, 255]),
            "negative depth bias makes the triangle pass LESS"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0xFF);
        pipeline.set_depth_bias(PolygonModeMask::empty(), 0.0, 0.0, 0.0);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all(&read(), [0, 0, 0, 255]),
            "clearing the bias restores the LESS failure"
        );

        buffers.clear(&device);
    }

    #[test]
    fn depth_clamp_keeps_geometry_beyond_the_far_plane() {
        use crate::shaders::{DEPTH_COLOR_VERT_SPV, VERTEX_COLOR_FRAG_SPV};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let verts: [[f32; 6]; 3] = [
            [-1.0, -1.0, 2.0, 0.0, 1.0, 0.0],
            [3.0, -1.0, 2.0, 0.0, 1.0, 0.0],
            [-1.0, 3.0, 2.0, 0.0, 1.0, 0.0],
        ];
        let vertex_data: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let index_bytes: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();

        let vb = buffers.create(&device, vertex_data.len()).expect("vb");
        buffers.set_data(vb, 0, &vertex_data);
        let ib = buffers.create(&device, index_bytes.len()).expect("ib");
        buffers.set_data(ib, 0, &index_bytes);

        let shaders = [
            spirv_source(DEPTH_COLOR_VERT_SPV, ShaderStage::Vertex),
            spirv_source(VERTEX_COLOR_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vb,
                offset: 0,
                size: i32::try_from(vertex_data.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ib,
                offset: 0,
                size: i32::try_from(index_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );

        let read = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
                .expect("readback")
                .0
        };
        let all = |pixels: &[u8], texel: [u8; 4]| pixels.chunks_exact(4).all(|t| t == texel);

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all(&read(), [0, 0, 0, 255]),
            "without depth clamp the beyond-far triangle is clipped"
        );

        if device.depth_clamp_supported() {
            pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
            pipeline.set_depth_clamp(true);
            pipeline.draw_indexed(3, 1, 0, 0, 0);
            assert!(
                all(&read(), [0, 255, 0, 255]),
                "depth clamp keeps the beyond-far triangle"
            );

            pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
            pipeline.set_depth_clamp(false);
            pipeline.draw_indexed(3, 1, 0, 0, 0);
            assert!(
                all(&read(), [0, 0, 0, 255]),
                "clearing depth clamp restores clipping"
            );
        } else {
            eprintln!("skipping depth-clamp assertions: device lacks the depthClamp feature");
        }

        buffers.clear(&device);
    }

    #[test]
    fn logic_op_xors_through_the_gal_pipeline() {
        use ryujinx_graphics_gal::LogicalOp;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);

        let read = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
                .expect("readback")
                .0
        };
        let all = |pixels: &[u8], texel: [u8; 4]| pixels.chunks_exact(4).all(|t| t == texel);

        pipeline.clear_render_target_color(0, 0, 1, 0xF, WHITE);
        pipeline.draw(3, 1, 0, 0);
        assert!(
            all(&read(), [0, 255, 0, 255]),
            "no logic op writes the green source"
        );

        if device.logic_op_supported() {
            pipeline.clear_render_target_color(0, 0, 1, 0xF, WHITE);
            pipeline.set_logic_op_state(true, LogicalOp::Xor);
            pipeline.draw(3, 1, 0, 0);
            assert!(
                all(&read(), [255, 0, 255, 0]),
                "XOR logic op combines source and destination bits"
            );

            pipeline.clear_render_target_color(0, 0, 1, 0xF, WHITE);
            pipeline.set_logic_op_state(false, LogicalOp::Xor);
            pipeline.draw(3, 1, 0, 0);
            assert!(
                all(&read(), [0, 255, 0, 255]),
                "disabling the logic op restores the green write"
            );
        } else {
            eprintln!("skipping logic-op assertions: device lacks the logicOp feature");
        }
    }

    #[test]
    fn polygon_mode_line_leaves_the_interior_unfilled() {
        use ryujinx_graphics_gal::PolygonMode;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);

        let read = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
                .expect("readback")
                .0
        };
        let center = |pixels: &[u8]| {
            let o = (4 * 8 + 4) * 4;
            [pixels[o], pixels[o + 1], pixels[o + 2], pixels[o + 3]]
        };

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.draw(3, 1, 0, 0);
        assert_eq!(
            center(&read()),
            [0, 255, 0, 255],
            "FILL mode fills the interior"
        );

        if device.fill_mode_non_solid_supported() {
            pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
            pipeline.set_polygon_mode(PolygonMode::Line, PolygonMode::Line);
            pipeline.draw(3, 1, 0, 0);
            assert_eq!(
                center(&read()),
                [0, 0, 0, 255],
                "LINE mode leaves the interior unfilled"
            );

            pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
            pipeline.set_polygon_mode(PolygonMode::Fill, PolygonMode::Fill);
            pipeline.draw(3, 1, 0, 0);
            assert_eq!(
                center(&read()),
                [0, 255, 0, 255],
                "restoring FILL fills the interior again"
            );
        } else {
            eprintln!(
                "skipping polygon-mode assertions: device lacks the fillModeNonSolid feature"
            );
        }
    }

    #[test]
    fn line_width_widens_the_wireframe_edges() {
        use crate::shaders::{DEPTH_COLOR_VERT_SPV, VERTEX_COLOR_FRAG_SPV};
        use ryujinx_graphics_gal::PolygonMode;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        if !device.fill_mode_non_solid_supported() || !device.wide_lines_supported() {
            eprintln!("skipping line-width test: device lacks fillModeNonSolid/wideLines");
            return;
        }

        let verts: [[f32; 6]; 3] = [
            [-0.6, -0.6, 0.0, 0.0, 1.0, 0.0],
            [0.6, -0.6, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.6, 0.0, 0.0, 1.0, 0.0],
        ];
        let vertex_data: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let index_bytes: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();

        let vb = buffers.create(&device, vertex_data.len()).expect("vb");
        buffers.set_data(vb, 0, &vertex_data);
        let ib = buffers.create(&device, index_bytes.len()).expect("ib");
        buffers.set_data(ib, 0, &index_bytes);

        let shaders = [
            spirv_source(DEPTH_COLOR_VERT_SPV, ShaderStage::Vertex),
            spirv_source(VERTEX_COLOR_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 16, 16).expect("render target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vb,
                offset: 0,
                size: i32::try_from(vertex_data.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ib,
                offset: 0,
                size: i32::try_from(index_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        pipeline.set_polygon_mode(PolygonMode::Line, PolygonMode::Line);

        let count_green = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 16, 16)
                .expect("readback")
                .0
                .chunks_exact(4)
                .filter(|t| *t == [0, 255, 0, 255])
                .count()
        };

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_line_parameters(1.0, false);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        let thin = count_green();
        assert!(thin > 0, "the width-1 wireframe draws some edge texels");

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_line_parameters(3.0, false);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        let wide = count_green();
        assert!(
            wide > thin,
            "a wider line covers more edge texels ({wide} > {thin})"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_line_parameters(1.0, false);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert_eq!(
            count_green(),
            thin,
            "restoring width 1 restores the thin wireframe"
        );

        buffers.clear(&device);
    }

    #[test]
    fn depth_mode_selects_the_clip_depth_range() {
        use crate::shaders::{DEPTH_COLOR_VERT_SPV, VERTEX_COLOR_FRAG_SPV};
        use ryujinx_graphics_gal::DepthMode;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        if !device.depth_clip_control_supported() {
            eprintln!("skipping depth-mode test: device lacks VK_EXT_depth_clip_control");
            return;
        }

        let verts: [[f32; 6]; 3] = [
            [-1.0, -1.0, -0.5, 0.0, 1.0, 0.0],
            [3.0, -1.0, -0.5, 0.0, 1.0, 0.0],
            [-1.0, 3.0, -0.5, 0.0, 1.0, 0.0],
        ];
        let vertex_data: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let index_bytes: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();

        let vb = buffers.create(&device, vertex_data.len()).expect("vb");
        buffers.set_data(vb, 0, &vertex_data);
        let ib = buffers.create(&device, index_bytes.len()).expect("ib");
        buffers.set_data(ib, 0, &index_bytes);

        let shaders = [
            spirv_source(DEPTH_COLOR_VERT_SPV, ShaderStage::Vertex),
            spirv_source(VERTEX_COLOR_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vb,
                offset: 0,
                size: i32::try_from(vertex_data.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ib,
                offset: 0,
                size: i32::try_from(index_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );

        let read = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
                .expect("readback")
                .0
        };
        let all = |pixels: &[u8], texel: [u8; 4]| pixels.chunks_exact(4).all(|t| t == texel);

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_depth_mode(DepthMode::MinusOneToOne);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all(&read(), [0, 255, 0, 255]),
            "[-1,1] range keeps the z=-0.5 triangle"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_depth_mode(DepthMode::ZeroToOne);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all(&read(), [0, 0, 0, 255]),
            "[0,1] range clips the z=-0.5 triangle"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_depth_mode(DepthMode::MinusOneToOne);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert!(
            all(&read(), [0, 255, 0, 255]),
            "restoring [-1,1] keeps the triangle again"
        );

        buffers.clear(&device);
    }

    #[test]
    fn primitive_restart_splits_the_triangle_strip() {
        use crate::shaders::{DEPTH_COLOR_VERT_SPV, VERTEX_COLOR_FRAG_SPV};
        use ryujinx_graphics_gal::PrimitiveTopology;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let verts: [[f32; 6]; 6] = [
            [-0.8, -0.6, 0.0, 0.0, 1.0, 0.0],
            [-0.8, 0.6, 0.0, 0.0, 1.0, 0.0],
            [-0.2, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.2, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.8, -0.6, 0.0, 0.0, 1.0, 0.0],
            [0.8, 0.6, 0.0, 0.0, 1.0, 0.0],
        ];
        let vertex_data: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let plain_bytes: Vec<u8> = [0u16, 1, 2, 3, 4, 5]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        let restart_bytes: Vec<u8> = [0u16, 1, 2, 0xFFFF, 3, 4, 5]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();

        let vb = buffers.create(&device, vertex_data.len()).expect("vb");
        buffers.set_data(vb, 0, &vertex_data);
        let ib_plain = buffers
            .create(&device, plain_bytes.len())
            .expect("ib_plain");
        buffers.set_data(ib_plain, 0, &plain_bytes);
        let ib_restart = buffers
            .create(&device, restart_bytes.len())
            .expect("ib_restart");
        buffers.set_data(ib_restart, 0, &restart_bytes);

        let shaders = [
            spirv_source(DEPTH_COLOR_VERT_SPV, ShaderStage::Vertex),
            spirv_source(VERTEX_COLOR_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 16, 16).expect("render target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vb,
                offset: 0,
                size: i32::try_from(vertex_data.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_primitive_topology(PrimitiveTopology::TriangleStrip);

        let count_green = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 16, 16)
                .expect("readback")
                .0
                .chunks_exact(4)
                .filter(|t| *t == [0, 255, 0, 255])
                .count()
        };

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ib_plain,
                offset: 0,
                size: i32::try_from(plain_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        pipeline.draw_indexed(6, 1, 0, 0, 0);
        let continuous = count_green();
        assert!(continuous > 0, "the continuous strip covers some texels");

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_primitive_restart(true, 0xFFFF);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ib_restart,
                offset: 0,
                size: i32::try_from(restart_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        pipeline.draw_indexed(7, 1, 0, 0, 0);
        let split = count_green();
        assert!(split > 0, "the split strip still draws the two triangles");
        assert!(
            continuous > split,
            "restart removes the bridge texels ({continuous} > {split})"
        );

        buffers.clear(&device);
    }

    #[test]
    fn instanced_draw_renders_each_instance() {
        use crate::shaders::{INSTANCED_COLOR_VERT_SPV, VERTEX_COLOR_FRAG_SPV};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let verts: [[f32; 6]; 3] = [
            [-0.9, -0.8, 0.0, 0.0, 1.0, 0.0],
            [-0.6, -0.8, 0.0, 0.0, 1.0, 0.0],
            [-0.75, 0.8, 0.0, 0.0, 1.0, 0.0],
        ];
        let vertex_data: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let index_bytes: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();

        let vb = buffers.create(&device, vertex_data.len()).expect("vb");
        buffers.set_data(vb, 0, &vertex_data);
        let ib = buffers.create(&device, index_bytes.len()).expect("ib");
        buffers.set_data(ib, 0, &index_bytes);

        let shaders = [
            spirv_source(INSTANCED_COLOR_VERT_SPV, ShaderStage::Vertex),
            spirv_source(VERTEX_COLOR_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 16, 16).expect("render target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vb,
                offset: 0,
                size: i32::try_from(vertex_data.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ib,
                offset: 0,
                size: i32::try_from(index_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );

        let count_green = || {
            device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 16, 16)
                .expect("readback")
                .0
                .chunks_exact(4)
                .filter(|t| *t == [0, 255, 0, 255])
                .count()
        };

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        let one = count_green();
        assert!(one > 0, "one instance draws the left triangle");

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.draw_indexed(3, 4, 0, 0, 0);
        let four = count_green();
        assert!(
            four > one,
            "four instances cover more texels than one ({four} > {one})"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert_eq!(
            count_green(),
            one,
            "one instance again restores the single triangle"
        );

        let count_green_right = || {
            let px = device
                .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 16, 16)
                .expect("readback")
                .0;
            let mut n = 0;
            for y in 0..16usize {
                for x in 8..16usize {
                    let o = (y * 16 + x) * 4;
                    if px[o..o + 4] == [0, 255, 0, 255] {
                        n += 1;
                    }
                }
            }
            n
        };
        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        assert_eq!(
            count_green_right(),
            0,
            "first_instance 0 keeps the triangle in the left half"
        );

        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.draw_indexed(3, 1, 0, 0, 3);
        assert!(
            count_green_right() > 0,
            "first_instance 3 shifts the triangle into the right half"
        );

        buffers.clear(&device);
    }

    #[test]
    fn occlusion_counter_counts_draws_through_the_pipeline() {
        use ryujinx_graphics_gal::CounterType;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");
        let precise = device.occlusion_query_precise_supported();

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);

        assert_eq!(pipeline.report_counter(CounterType::SamplesPassed, 1.0), 0);

        pipeline.draw(3, 1, 0, 0);
        let r1 = pipeline.report_counter(CounterType::SamplesPassed, 1.0);
        assert!(r1 > 0, "the bracketed covering draw passed samples");
        if precise {
            assert_eq!(r1, 64, "precise occlusion counts all 64 covered samples");
        }

        pipeline.draw(3, 1, 0, 0);
        let r2 = pipeline.report_counter(CounterType::SamplesPassed, 1.0);
        assert!(r2 > r1, "the occlusion total accumulates across reports");
        if precise {
            assert_eq!(r2, 128);
        }

        pipeline.reset_counter(CounterType::SamplesPassed);
        pipeline.draw(3, 1, 0, 0);
        let r3 = pipeline.report_counter(CounterType::SamplesPassed, 1.0);
        assert!(
            r3 > 0 && r3 < r2,
            "reset_counter cleared the accumulated total before the next span"
        );
        if precise {
            assert_eq!(r3, 64);
        }

        assert_eq!(
            pipeline.report_counter(CounterType::PrimitivesGenerated, 1.0),
            0
        );
    }

    #[test]
    fn renders_an_indexed_quad_through_the_gal_pipeline() {
        use crate::shaders::{VERTEX_COLOR_FRAG_SPV, VERTEX_COLOR_VERT_SPV};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let verts: [[f32; 5]; 4] = [
            [-1.0, -1.0, 0.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 1.0],
            [-1.0, 1.0, 0.0, 0.0, 1.0],
        ];
        let vertex_data: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let index_bytes: Vec<u8> = [0u16, 1, 2, 0, 2, 3]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();

        let vb = buffers.create(&device, vertex_data.len()).expect("vb");
        buffers.set_data(vb, 0, &vertex_data);
        let ib = buffers.create(&device, index_bytes.len()).expect("ib");
        buffers.set_data(ib, 0, &index_bytes);

        let shaders = [
            spirv_source(VERTEX_COLOR_VERT_SPV, ShaderStage::Vertex),
            spirv_source(VERTEX_COLOR_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 8,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vb,
                offset: 0,
                size: i32::try_from(vertex_data.len()).unwrap(),
                write: false,
            },
            stride: 20,
            divisor: 0,
        }]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ib,
                offset: 0,
                size: i32::try_from(index_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        pipeline.draw_indexed(6, 1, 0, 0, 0);

        let (pixels, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
            .expect("readback");
        for texel in pixels.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 0, 255, 255],
                "indexed quad rendered blue via GAL pipeline"
            );
        }

        buffers.clear(&device);
    }

    #[test]
    fn draws_an_indexed_quad_indirectly_through_the_gal_pipeline() {
        use crate::shaders::{VERTEX_COLOR_FRAG_SPV, VERTEX_COLOR_VERT_SPV};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let verts: [[f32; 5]; 4] = [
            [-1.0, -1.0, 0.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 1.0],
            [-1.0, 1.0, 0.0, 0.0, 1.0],
        ];
        let vertex_data: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let index_bytes: Vec<u8> = [0u16, 1, 2, 0, 2, 3]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        let vb = buffers.create(&device, vertex_data.len()).expect("vb");
        buffers.set_data(vb, 0, &vertex_data);
        let ib = buffers.create(&device, index_bytes.len()).expect("ib");
        buffers.set_data(ib, 0, &index_bytes);

        let indirect_cmd: Vec<u8> = [6u32, 1, 0, 0, 0]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let indirect = buffers
            .create(&device, indirect_cmd.len())
            .expect("indirect");
        buffers.set_data(indirect, 0, &indirect_cmd);

        let shaders = [
            spirv_source(VERTEX_COLOR_VERT_SPV, ShaderStage::Vertex),
            spirv_source(VERTEX_COLOR_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 8,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vb,
                offset: 0,
                size: i32::try_from(vertex_data.len()).unwrap(),
                write: false,
            },
            stride: 20,
            divisor: 0,
        }]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ib,
                offset: 0,
                size: i32::try_from(index_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        pipeline.draw_indexed_indirect(BufferRange {
            handle: indirect,
            offset: 0,
            size: 20,
            write: false,
        });

        let (pixels, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
            .expect("readback");
        for texel in pixels.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 0, 255, 255],
                "indirect indexed quad rendered blue"
            );
        }
        buffers.clear(&device);
    }

    #[test]
    fn dispatches_compute_through_the_gal_pipeline() {
        use ryujinx_graphics_gal::BufferAssignment;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let shaders = [spirv_source(
            crate::shaders::FILL_COMP_SPV,
            ShaderStage::Compute,
        )];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let handle = buffers.create(&device, 128 * 4).expect("storage buffer");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_storage_buffers(&[BufferAssignment {
            binding: 0,
            range: BufferRange {
                handle,
                offset: 0,
                size: 128 * 4,
                write: true,
            },
        }]);
        pipeline.dispatch_compute(2, 1, 1);

        let data = buffers.get_data(handle, 0, 128 * 4);
        let values: Vec<u32> = data
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 128);
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(
                v,
                u32::try_from(i).unwrap() * 2,
                "compute ran via the GAL pipeline"
            );
        }

        buffers.clear(&device);
    }

    #[test]
    fn draw_texture_blits_a_source_into_the_render_target() {
        use crate::VulkanSampler;
        use ryujinx_graphics_gal::Texture as _;
        use ryujinx_graphics_gal::{Extents2DF, MagFilter, MinFilter, SamplerCreateInfo};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let src = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("source");
        src.set_data([255u8, 0, 255, 255].repeat(16));
        let rt = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("render target");
        let sampler = VulkanSampler::new(
            Arc::clone(&device),
            &SamplerCreateInfo::create(MinFilter::Linear, MagFilter::Linear),
        )
        .expect("sampler");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_render_targets(&[Some(&rt)], None);
        let full = Extents2DF {
            x1: 0.0,
            y1: 0.0,
            x2: 4.0,
            y2: 4.0,
        };
        pipeline.draw_texture(&src, &sampler, full, full);

        let (pixels, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 4, 4)
            .expect("readback");
        for texel in pixels.chunks_exact(4) {
            assert_eq!(
                texel,
                [255, 0, 255, 255],
                "source magenta blitted into the render target"
            );
        }
    }

    #[test]
    fn clear_depth_stencil_clears_the_bound_depth_target() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let depth = VulkanTexture::new_depth(Arc::clone(&device), 4, 4, Format::D32Float)
            .expect("depth target");
        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_render_targets(&[], Some(&depth));
        pipeline.clear_render_target_depth_stencil(0, 1, 0.5, true, 0, 0);

        let depths = device
            .download_depth(depth.image(), depth.current_layout(), 4, 4)
            .expect("depth readback");
        assert_eq!(depths.len(), 16);
        for d in depths {
            assert!((d - 0.5).abs() < 1e-6, "depth cleared to 0.5, got {d}");
        }
    }

    #[test]
    fn set_texture_and_sampler_samples_a_bound_texture() {
        use crate::VulkanSampler;
        use ryujinx_graphics_gal::Texture as _;
        use ryujinx_graphics_gal::{MagFilter, MinFilter, SamplerCreateInfo};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let src = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("source");
        src.set_data([0u8, 255, 0, 255].repeat(16));
        let sampler = VulkanSampler::new(
            Arc::clone(&device),
            &SamplerCreateInfo::create(MinFilter::Nearest, MagFilter::Nearest),
        )
        .expect("sampler");

        let shaders = [
            spirv_source(crate::shaders::TEXTURED_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TEXTURED_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("render target");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_texture_and_sampler(ShaderStage::Fragment, 0, &src, Some(&sampler));
        pipeline.draw(3, 1, 0, 0);

        let (pixels, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 4, 4)
            .expect("readback");
        for texel in pixels.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "fragment sampled the bound green texture via a descriptor set"
            );
        }
    }

    #[test]
    fn set_uniform_buffers_feeds_a_ubo_to_the_shader() {
        use ryujinx_graphics_gal::BufferAssignment;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let color: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
        let bytes: Vec<u8> = color.iter().flat_map(|f| f.to_le_bytes()).collect();
        let ubo = buffers.create(&device, bytes.len()).expect("ubo");
        buffers.set_data(ubo, 0, &bytes);

        let shaders = [
            spirv_source(crate::shaders::TEXTURED_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::UBO_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("render target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_uniform_buffers(&[BufferAssignment {
            binding: 0,
            range: BufferRange {
                handle: ubo,
                offset: 0,
                size: i32::try_from(bytes.len()).unwrap(),
                write: false,
            },
        }]);
        pipeline.draw(3, 1, 0, 0);

        let (pixels, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 4, 4)
            .expect("readback");
        for texel in pixels.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "fragment read the green UBO colour via a descriptor set"
            );
        }
        buffers.clear(&device);
    }

    #[test]
    fn set_image_allows_shader_image_store() {
        use ryujinx_graphics_gal::Texture as _;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let img = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("image");
        img.set_data(vec![0u8; 4 * 4 * 4]);
        let rt = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("render target");

        let shaders = [
            spirv_source(crate::shaders::TEXTURED_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::IMAGE_STORE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_image(ShaderStage::Fragment, 0, &img);
        pipeline.draw(3, 1, 0, 0);

        let (pixels, _) = device
            .download_pixels(img.image(), ash::vk::ImageLayout::GENERAL, 4, 4)
            .expect("readback");
        for texel in pixels.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 0, 255, 255],
                "shader image-stored blue via a STORAGE_IMAGE descriptor"
            );
        }
    }

    #[test]
    fn set_storage_buffer_texture_is_sampled_via_texel_fetch() {
        use crate::VulkanSampler;
        use ryujinx_graphics_gal::Texture as _;
        use ryujinx_graphics_gal::{MagFilter, MinFilter, SamplerCreateInfo};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let texels: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
        let bytes: Vec<u8> = texels.iter().flat_map(|f| f.to_le_bytes()).collect();
        let buf = buffers.create(&device, bytes.len()).expect("buffer");
        buffers.set_data(buf, 0, &bytes);

        let tex = VulkanTexture::new_buffer_texture(Arc::clone(&device), Format::R32Float)
            .with_buffer_registry(Arc::clone(&buffers));
        tex.set_storage(BufferRange {
            handle: buf,
            offset: 0,
            size: i32::try_from(bytes.len()).unwrap(),
            write: false,
        });
        let sampler = VulkanSampler::new(
            Arc::clone(&device),
            &SamplerCreateInfo::create(MinFilter::Nearest, MagFilter::Nearest),
        )
        .expect("sampler");

        let shaders = [
            spirv_source(crate::shaders::TEXTURED_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TEXEL_BUFFER_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("render target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_texture_and_sampler(ShaderStage::Fragment, 0, &tex, Some(&sampler));
        pipeline.draw(3, 1, 0, 0);

        let (pixels, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 4, 4)
            .expect("readback");
        for texel in pixels.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "buffer-texture texel 0 read back as 10.0 via UNIFORM_TEXEL_BUFFER"
            );
        }
        buffers.clear(&device);
    }

    #[test]
    fn transform_feedback_captures_vertex_outputs() {
        use ryujinx_graphics_gal::PrimitiveTopology;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.transform_feedback_supported() {
            eprintln!("skipping: VK_EXT_transform_feedback unavailable");
            return;
        }
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let tf = buffers.create(&device, 3 * 4).expect("tf buffer");
        buffers.set_data(tf, 0, &[0u8; 12]);

        let shaders = [
            spirv_source(crate::shaders::TF_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("render target");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_transform_feedback_buffers(&[BufferRange {
            handle: tf,
            offset: 0,
            size: 12,
            write: true,
        }]);
        pipeline.begin_transform_feedback(PrimitiveTopology::Points);
        pipeline.draw(3, 1, 0, 0);
        pipeline.end_transform_feedback();

        let data = buffers.get_data(tf, 0, 12);
        let vals: Vec<f32> = data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            vals,
            vec![100.0, 101.0, 102.0],
            "vertex outputs captured via VK_EXT_transform_feedback"
        );

        if device.transform_feedback_queries_supported() {
            use ryujinx_graphics_gal::CounterType;
            let written =
                pipeline.report_counter(CounterType::TransformFeedbackPrimitivesWritten, 1.0);
            assert_eq!(written, 1, "TF counter recorded the written primitive");
        }
        buffers.clear(&device);
    }

    // -- Increment 4 batched/cached architecture tests --

    #[test]
    fn consecutive_draws_accumulate_without_reclearing() {
        use ryujinx_graphics_gal::Rectangle;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("render target");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);

        // Draw left half, then right half, without clearing in between.
        pipeline.set_scissors(&[Rectangle::new(0, 0, 4, 8)]);
        pipeline.draw(3, 1, 0, 0);
        pipeline.set_scissors(&[Rectangle::new(4, 0, 4, 8)]);
        pipeline.draw(3, 1, 0, 0);

        let (pixels, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
            .expect("readback");
        for texel in pixels.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "both halves survived in the same render pass"
            );
        }
    }

    #[test]
    fn guest_depth_persists_across_consecutive_draws() {
        use crate::shaders::{DEPTH_COLOR_VERT_SPV, VERTEX_COLOR_FRAG_SPV};
        use ryujinx_graphics_gal::{CompareOp, DepthTestDescriptor};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let verts: [[f32; 6]; 6] = [
            [-1.0, -1.0, 0.2, 0.0, 1.0, 0.0],
            [3.0, -1.0, 0.2, 0.0, 1.0, 0.0],
            [-1.0, 3.0, 0.2, 0.0, 1.0, 0.0],
            [-1.0, -1.0, 0.8, 1.0, 0.0, 0.0],
            [3.0, -1.0, 0.8, 1.0, 0.0, 0.0],
            [-1.0, 3.0, 0.8, 1.0, 0.0, 0.0],
        ];
        let vertex_data: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let index_bytes: Vec<u8> = [0u16, 1, 2, 3, 4, 5]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();

        let vb = buffers.create(&device, vertex_data.len()).expect("vb");
        buffers.set_data(vb, 0, &vertex_data);
        let ib = buffers.create(&device, index_bytes.len()).expect("ib");
        buffers.set_data(ib, 0, &index_bytes);

        let shaders = [
            spirv_source(DEPTH_COLOR_VERT_SPV, ShaderStage::Vertex),
            spirv_source(VERTEX_COLOR_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        let ds = VulkanTexture::new_depth(Arc::clone(&device), 8, 8, Format::D32Float).expect("ds");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], Some(&ds));
        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.clear_render_target_depth_stencil(0, 1, 1.0, true, 0, 0);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 12,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange {
                handle: vb,
                offset: 0,
                size: i32::try_from(vertex_data.len()).unwrap(),
                write: false,
            },
            stride: 24,
            divisor: 0,
        }]);
        pipeline.set_index_buffer(
            BufferRange {
                handle: ib,
                offset: 0,
                size: i32::try_from(index_bytes.len()).unwrap(),
                write: false,
            },
            IndexType::UShort,
        );
        pipeline.set_depth_test(DepthTestDescriptor {
            test_enable: true,
            write_enable: true,
            func: CompareOp::Less,
        });

        // Draw 1: near green (indices 0..3). Draw 2: far red (indices 3..6).
        pipeline.draw_indexed(3, 1, 0, 0, 0);
        pipeline.draw_indexed(3, 1, 3, 0, 0);

        let (pixels, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
            .expect("readback");
        for texel in pixels.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "depth persisted across two separate draws"
            );
        }
        buffers.clear(&device);
    }

    #[test]
    fn pipeline_and_render_pass_caches_hit_across_dynamic_state_changes() {
        use ryujinx_graphics_gal::{PolygonModeMask, Rectangle, Viewport, ViewportSwizzle};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_depth_bias(PolygonModeMask::FILL, 0.0, 1.0, 0.0);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.draw(3, 1, 0, 0);

        assert_eq!(device.cached_graphics_pipeline_count(), 1);
        // Canonical compatible pass (for framebuffer/PSO) + coalesced `LOAD_OP_CLEAR` variant.
        assert_eq!(device.cached_render_pass_count(), 2);
        assert_eq!(device.cached_framebuffer_count(), 1);

        // Mutate dynamic-only states: viewport, scissor, depth-bias factors, blend constants.
        pipeline.set_scissors(&[Rectangle::new(1, 1, 6, 6)]);
        pipeline.set_viewports(&[Viewport::new(
            Rectangle::new(0.0, 0.0, 6.0, 6.0),
            ViewportSwizzle::PositiveX,
            ViewportSwizzle::PositiveY,
            ViewportSwizzle::PositiveZ,
            ViewportSwizzle::PositiveW,
            0.0,
            1.0,
        )]);
        pipeline.set_depth_bias(PolygonModeMask::FILL, 1.5, -2.0, 0.0);
        pipeline.set_blend_state(
            0,
            BlendDescriptor {
                enable: false,
                blend_constant: ColorF {
                    red: 0.25,
                    green: 0.5,
                    blue: 0.75,
                    alpha: 1.0,
                },
                color_op: BlendOp::Add,
                color_src_factor: BlendFactor::One,
                color_dst_factor: BlendFactor::Zero,
                alpha_op: BlendOp::Add,
                alpha_src_factor: BlendFactor::One,
                alpha_dst_factor: BlendFactor::Zero,
            },
        );
        pipeline.draw(3, 1, 0, 0);

        assert_eq!(
            device.cached_graphics_pipeline_count(),
            1,
            "dynamic state changes must not recompile the graphics pipeline",
        );
        assert_eq!(device.cached_render_pass_count(), 2);
        assert_eq!(device.cached_framebuffer_count(), 1);
    }

    #[test]
    fn command_buffer_ring_wraps_cleanly_beyond_16_submissions() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);

        // 40 submissions > MAX_COMMAND_BUFFERS (16), dropping a fresh RT on each iteration.
        for _ in 0..40 {
            let rt = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("rt");
            pipeline.set_render_targets(&[Some(&rt)], None);
            pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
            pipeline.draw(3, 1, 0, 0);
            device.flush().expect("flush");
        }
        device.flush_and_wait().expect("drain");
        assert_eq!(
            device.cached_framebuffer_count(),
            0,
            "all temporary RT framebuffers were invalidated on drop",
        );
    }

    #[test]
    fn in_flight_buffer_update_preserves_draw_order_in_same_batch() {
        use ryujinx_graphics_gal::{BufferAssignment, Rectangle};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let green: Vec<u8> = [0.0f32, 1.0, 0.0, 1.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let red: Vec<u8> = [1.0f32, 0.0, 0.0, 1.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let ubo = buffers.create(&device, green.len()).expect("ubo");
        buffers.set_data(ubo, 0, &green);

        let shaders = [
            spirv_source(crate::shaders::TEXTURED_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::UBO_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");

        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
        pipeline.set_uniform_buffers(&[BufferAssignment {
            binding: 0,
            range: BufferRange {
                handle: ubo,
                offset: 0,
                size: 16,
                write: false,
            },
        }]);

        // Draw 1 (left half) reads green, then CPU updates the same UBO to red
        // BEFORE flushing, then Draw 2 (right half) reads red.
        pipeline.set_scissors(&[Rectangle::new(0, 0, 4, 8)]);
        pipeline.draw(3, 1, 0, 0);
        buffers.set_data(ubo, 0, &red);
        pipeline.set_scissors(&[Rectangle::new(4, 0, 4, 8)]);
        pipeline.draw(3, 1, 0, 0);

        let (pixels, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 8, 8)
            .expect("readback");
        for y in 0..8usize {
            for x in 0..8usize {
                let o = (y * 8 + x) * 4;
                let expected = if x < 4 {
                    [0, 255, 0, 255]
                } else {
                    [255, 0, 0, 255]
                };
                assert_eq!(
                    &pixels[o..o + 4],
                    &expected,
                    "pixel ({x},{y}) preserved ordered in-flight UBO update",
                );
            }
        }
        buffers.clear(&device);
    }

    #[test]
    fn buffer_updates_between_passes_reach_later_draws_and_readback() {
        use ryujinx_graphics_gal::BufferAssignment;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());
        let color =
            |rgba: [f32; 4]| -> Vec<u8> { rgba.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let ubo = buffers.create(&device, 16).expect("ubo");

        let shaders = [
            spirv_source(crate::shaders::TEXTURED_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::UBO_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_program(&program);
        pipeline.set_uniform_buffers(&[BufferAssignment {
            binding: 0,
            range: BufferRange {
                handle: ubo,
                offset: 0,
                size: 16,
                write: false,
            },
        }]);

        // Each target gets its own colour from the same UBO, updated right after the
        // clear that opens the pass, with everything in one command buffer.
        let passes = [
            ([1.0f32, 0.0, 0.0, 1.0], [255u8, 0, 0, 255]),
            ([0.0, 1.0, 0.0, 1.0], [0, 255, 0, 255]),
            ([0.0, 0.0, 1.0, 1.0], [0, 0, 255, 255]),
        ];
        let targets: Vec<VulkanTexture> = passes
            .iter()
            .map(|_| VulkanTexture::new(Arc::clone(&device), 4, 4).expect("rt"))
            .collect();
        for (target, (rgba, _)) in targets.iter().zip(&passes) {
            pipeline.set_render_targets(&[Some(target)], None);
            pipeline.clear_render_target_color(0, 0, 1, 0xF, BLACK);
            buffers.set_data(ubo, 0, &color(*rgba));
            pipeline.texture_barrier();
            pipeline.draw(3, 1, 0, 0);
        }

        // The last update must also have reached the buffer itself.
        assert_eq!(buffers.get_data(ubo, 0, 16), color(passes[2].0));
        for (i, (target, (_, expected))) in targets.iter().zip(&passes).enumerate() {
            let (pixels, _) = device
                .download_pixels(target.image(), ash::vk::ImageLayout::GENERAL, 4, 4)
                .expect("readback");
            assert!(
                pixels.chunks_exact(4).all(|t| t == expected),
                "target {i}: expected {expected:?}, got {:?}",
                &pixels[..4]
            );
        }
        buffers.clear(&device);
    }

    #[test]
    fn strict_sync_inside_a_render_pass_completes_when_waited_on() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);

        // Whether each sync is submitted at once or deferred depends on how busy the
        // GPU is; waiting must complete it either way.
        for id in 1..=20u64 {
            pipeline.draw(3, 1, 0, 0);
            device.recorder().create_sync(&device, id, true);
            pipeline.draw(3, 1, 0, 0);
        }
        device.wait_sync(20);
        assert!(!device.strict_flush_pending_fast());
        device.flush_and_wait().expect("drain");
        assert!(device.highest_retired_sync_fast() >= 20);
    }

    #[test]
    fn mrt_binds_two_color_targets_and_clears_each() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let rt0 = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("rt0");
        let rt1 = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("rt1");
        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_render_targets(&[Some(&rt0), Some(&rt1)], None);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        pipeline.clear_render_target_color(1, 0, 1, 0xF, WHITE);

        let (px0, _) = device
            .download_pixels(rt0.image(), ash::vk::ImageLayout::GENERAL, 4, 4)
            .expect("read rt0");
        let (px1, _) = device
            .download_pixels(rt1.image(), ash::vk::ImageLayout::GENERAL, 4, 4)
            .expect("read rt1");
        assert!(
            px0.chunks_exact(4).all(|t| t == [255, 0, 0, 255]),
            "rt0 cleared red"
        );
        assert!(
            px1.chunks_exact(4).all(|t| t == [255, 255, 255, 255]),
            "rt1 cleared white"
        );
    }

    #[test]
    fn quads_topology_expands_direct_and_indexed_quads_to_triangles() {
        use crate::shaders::{VERTEX_COLOR_FRAG_SPV, VERTEX_COLOR_VERT_SPV};
        use ryujinx_graphics_gal::PrimitiveTopology;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());

        let verts: [[f32; 5]; 4] = [
            [-1.0, -1.0, 0.0, 1.0, 0.0],
            [1.0, -1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0, 1.0, 0.0],
        ];
        let vb_bytes: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let vb = buffers.create(&device, vb_bytes.len()).expect("vb");
        buffers.set_data(vb, 0, &vb_bytes);

        let shaders = [
            spirv_source(VERTEX_COLOR_VERT_SPV, ShaderStage::Vertex),
            spirv_source(VERTEX_COLOR_FRAG_SPV, ShaderStage::Fragment),
        ];
        let prog = VulkanProgram::new(Arc::clone(&device), &shaders).expect("quad program");

        let rt = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("rt");
        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        pipeline.set_program(&prog);
        pipeline.set_primitive_topology(PrimitiveTopology::Quads);
        pipeline.set_vertex_buffers(&[VertexBufferDescriptor {
            buffer: BufferRange::new(vb, 0, i32::try_from(vb_bytes.len()).expect("vb len")),
            stride: 20,
            divisor: 0,
        }]);
        pipeline.set_vertex_attribs(&[
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32Float,
            },
            VertexAttribDescriptor {
                buffer_index: 0,
                offset: 8,
                is_zero: false,
                format: Format::R32G32B32Float,
            },
        ]);

        // Direct Quads draw: 4 vertices -> 6 indices -> BOTH triangles must fill all 16 pixels!
        pipeline.draw(4, 1, 0, 0);
        let (px, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 4, 4)
            .expect("read direct quad");
        assert!(
            px.chunks_exact(4).all(|t| t == [0, 255, 0, 255]),
            "direct Quads draw must cover the entire quad (both triangles), got {px:?}"
        );

        // Indexed Quads draw with UShort indices [0, 1, 2, 3].
        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        let idx_bytes: Vec<u8> = [0u16, 1, 2, 3]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        let ib = buffers.create(&device, idx_bytes.len()).expect("ib");
        buffers.set_data(ib, 0, &idx_bytes);
        pipeline.set_index_buffer(
            BufferRange::new(ib, 0, i32::try_from(idx_bytes.len()).expect("ib len")),
            IndexType::UShort,
        );
        pipeline.draw_indexed(4, 1, 0, 0, 0);
        let (px2, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 4, 4)
            .expect("read indexed quad");
        assert!(
            px2.chunks_exact(4).all(|t| t == [0, 255, 0, 255]),
            "indexed Quads draw must cover the entire quad (both triangles), got {px2:?}"
        );

        buffers.clear(&device);
    }

    #[test]
    fn dropped_texture_sampler_and_render_target_fall_back_safely() {
        use crate::VulkanSampler;
        use ryujinx_graphics_gal::Texture as _;
        use ryujinx_graphics_gal::{MagFilter, MinFilter, SamplerCreateInfo};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let src = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("source");
        src.set_data([0u8, 255, 0, 255].repeat(16));
        let sampler = VulkanSampler::new(
            Arc::clone(&device),
            &SamplerCreateInfo::create(MinFilter::Nearest, MagFilter::Nearest),
        )
        .expect("sampler");

        let shaders = [
            spirv_source(crate::shaders::TEXTURED_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TEXTURED_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("program");
        let rt = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("render target");

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_texture_and_sampler(ShaderStage::Fragment, 0, &src, Some(&sampler));
        pipeline.draw(3, 1, 0, 0);
        device.flush_and_wait().expect("first draw");

        // Drop the bound texture and sampler while they remain in `PipelineState`.
        drop(src);
        drop(sampler);

        // Drawing must substitute dummy handles instead of binding destroyed handles.
        pipeline.draw(3, 1, 0, 0);
        let (pixels, _) = device
            .download_pixels(rt.image(), ash::vk::ImageLayout::GENERAL, 4, 4)
            .expect("readback after dropped descriptor handles");
        assert!(
            pixels.chunks_exact(4).all(|t| t == [0, 0, 0, 0]),
            "dropped texture/sampler should sample the cleared dummy texture, got {pixels:?}"
        );

        // Drop the bound render target while it remains bound; clears and draws must no-op.
        drop(rt);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, RED);
        pipeline.draw(3, 1, 0, 0);
        device.flush_and_wait().expect("no-op after dropped RT");
    }

    #[test]
    fn short_upload_depth_copy_and_bounds_guards_stay_valid() {
        use ryujinx_graphics_gal::Texture as _;
        use ryujinx_graphics_gal::{Extents2D, Rectangle};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());
        buffers.attach_device(&device);

        // Short upload on an RGBA8 texture must zero-pad staging rather than reading OOB.
        let tex = VulkanTexture::new(Arc::clone(&device), 8, 8)
            .expect("tex")
            .with_buffer_registry(Arc::clone(&buffers));
        tex.set_data(vec![0xAA; 16]);
        tex.set_data_region(vec![0xBB; 4], 0, 0, Rectangle::new(0, 0, 4, 4));
        device.flush_and_wait().expect("short uploads");

        // Depth-to-depth `copy_to` and `copy_to_region` (clamped to NEAREST) must stay valid.
        let d0 = VulkanTexture::new_depth(Arc::clone(&device), 8, 8, Format::D16Unorm).expect("d0");
        let d1 = VulkanTexture::new_depth(Arc::clone(&device), 8, 8, Format::D16Unorm).expect("d1");
        d0.copy_to(&d1, 0, 0);
        d0.copy_to_region(
            &d1,
            Extents2D::new(0, 0, 8, 8),
            Extents2D::new(0, 0, 8, 8),
            true,
        );
        // Mismatched aspect copy/blit (depth -> color) must no-op safely.
        d0.copy_to(&tex, 0, 0);
        d0.copy_to_region(
            &tex,
            Extents2D::new(0, 0, 8, 8),
            Extents2D::new(0, 0, 8, 8),
            true,
        );
        device.flush_and_wait().expect("depth copy/blit");

        // Undersized destination buffer for `copy_to_buffer` must no-op safely instead of OOB write.
        let tiny_buf = buffers.create(&device, 16).expect("tiny");
        tex.copy_to_buffer(BufferRange::new(tiny_buf, 0, 16), 0, 0, 0);
        device.flush_and_wait().expect("guarded copy_to_buffer");
        buffers.clear(&device);
    }

    #[test]
    fn separate_set_texture_array_binds_extra_descriptor_set() {
        use crate::{VulkanSampler, VulkanTextureArray};
        use ryujinx_graphics_gal::{
            MagFilter, MinFilter, ResourceDescriptor, ResourceDescriptorCollection, ResourceLayout,
            ResourceStages, ResourceType, SamplerCreateInfo, ShaderInfo, Texture as _,
            TextureArray as _,
        };

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        // Multi-set layout with empty set 4 and a 4-element combined image sampler array in set 5.
        let layout = ResourceLayout {
            sets: vec![
                ResourceDescriptorCollection {
                    descriptors: vec![],
                },
                ResourceDescriptorCollection {
                    descriptors: vec![],
                },
                ResourceDescriptorCollection {
                    descriptors: vec![],
                },
                ResourceDescriptorCollection {
                    descriptors: vec![],
                },
                ResourceDescriptorCollection {
                    descriptors: vec![],
                },
                ResourceDescriptorCollection {
                    descriptors: vec![ResourceDescriptor {
                        binding: 0,
                        count: 4,
                        resource_type: ResourceType::TextureAndSampler,
                        stages: ResourceStages::FRAGMENT,
                    }],
                },
            ],
            set_usages: vec![],
        };
        let info = ShaderInfo {
            fragment_output_map: u32::MAX,
            resource_layout: layout,
            pipeline_state: None,
            from_cache: false,
        };
        let shaders = [
            spirv_source(crate::shaders::TRIANGLE_VERT_SPV, ShaderStage::Vertex),
            spirv_source(crate::shaders::TRIANGLE_FRAG_SPV, ShaderStage::Fragment),
        ];
        let program =
            VulkanProgram::new_with_info(Arc::clone(&device), &shaders, Some(&info)).expect("prog");
        let rt = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("rt");
        let tex0 = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("t0");
        tex0.set_data([0u8, 255, 0, 255].repeat(16));
        let sampler = VulkanSampler::new(
            Arc::clone(&device),
            &SamplerCreateInfo::create(MinFilter::Nearest, MagFilter::Nearest),
        )
        .expect("sampler");

        let arr = VulkanTextureArray::new(4, false);
        arr.set_textures(0, &[&tex0]);
        arr.set_samplers(0, &[&sampler]);

        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_program(&program);
        pipeline.set_render_targets(&[Some(&rt)], None);
        pipeline.set_texture_array_separate(ShaderStage::Fragment, 5, &arr);
        pipeline.draw(3, 1, 0, 0);
        device.flush_and_wait().expect("draw with Set 5 array");
    }

    #[test]
    fn masked_color_clear_preserves_unmasked_channels() {
        use ryujinx_graphics_gal::Texture as _;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let rt = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("rt");
        let pipeline =
            VulkanPipeline::new(Arc::clone(&device), Arc::new(BufferRegistry::default()));
        pipeline.set_render_targets(&[Some(&rt)], None);

        // Full clear to (0.0, 0.0, 0.0, 0.0), then alpha-only clear with (1, 1, 1, 1):
        // RGB must stay 0 while A becomes 255.
        pipeline.clear_render_target_color(0, 0, 1, 0xF, ColorF::new(0.0, 0.0, 0.0, 0.0));
        pipeline.clear_render_target_color(0, 0, 1, 0x8, ColorF::new(1.0, 1.0, 1.0, 1.0));
        // Red-only clear with (1, 0.5, 0.5, 0): R becomes 255, G/B stay 0, A stays 255.
        pipeline.clear_render_target_color(0, 0, 1, 0x1, ColorF::new(1.0, 0.5, 0.5, 0.0));
        device.flush_and_wait().expect("flush masked clears");

        let px = rt.get_data();
        assert_eq!(px.len(), 8 * 8 * 4);
        for chunk in px.chunks_exact(4) {
            assert_eq!(
                chunk,
                &[255, 0, 0, 255],
                "masked clear corrupted unmasked channel"
            );
        }
    }

    #[test]
    fn sparse_mrt_3d_rt_nullable_sampler_buffer_storage_and_unbind() {
        use ryujinx_graphics_gal::{
            BufferRange, DepthStencilMode, Format, SwizzleComponent, Target, Texture as _,
            TextureCreateInfo,
        };

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());
        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));

        // 1. Sparse MRT (`[Some(&rt0), None, Some(&rt2)]`) clears both active slots
        //    cleanly without shifting `Location 2` into slot 1.
        let rt0 = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("rt0");
        let rt2 = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("rt2");
        pipeline.set_render_targets(&[Some(&rt0), None, Some(&rt2)], None);
        pipeline.clear_render_target_color(0, 0, 1, 0xF, ColorF::new(1.0, 0.0, 0.0, 1.0));
        pipeline.clear_render_target_color(2, 0, 1, 0xF, ColorF::new(0.0, 0.0, 1.0, 1.0));
        device.flush_and_wait().expect("sparse mrt clear");
        assert_eq!(&rt0.get_data()[0..4], &[255, 0, 0, 255]);
        assert_eq!(&rt2.get_data()[0..4], &[0, 0, 255, 255]);

        // 2. 3D texture creates a distinct `TYPE_2D_ARRAY` attachment view covering all Z slices.
        let info_3d = TextureCreateInfo {
            width: 8,
            height: 8,
            depth: 4,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R8G8B8A8Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture3D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let tex3d = VulkanTexture::from_create_info(Arc::clone(&device), &info_3d).expect("3d");
        assert_eq!(tex3d.attachment_layers(), 4);
        assert_ne!(tex3d.attachment_view(), tex3d.sampled_view());

        // 3. `set_texture_and_sampler` accepts `None` sampler (binds dummy sampler)
        //    and `unbind_texture` removes the binding cleanly.
        pipeline.set_texture_and_sampler(ShaderStage::Fragment, 0, &rt0, None);
        assert!(pipeline.state.lock().gfx.textures.contains_key(&0));
        pipeline.unbind_texture(ShaderStage::Fragment, 0);
        assert!(!pipeline.state.lock().gfx.textures.contains_key(&0));

        // 4. `Target::TextureBuffer` `set_storage` creates and caches a live `VkBufferView`.
        let buf_info = TextureCreateInfo {
            target: Target::TextureBuffer,
            width: 16,
            height: 1,
            depth: 1,
            ..info_3d
        };
        let tex_buf = VulkanTexture::from_create_info(Arc::clone(&device), &buf_info)
            .expect("texbuf")
            .with_buffer_registry(Arc::clone(&buffers));
        let bh = buffers.create(&device, 64).expect("create buffer");
        let range = BufferRange {
            handle: bh,
            offset: 0,
            size: 64,
            write: false,
        };
        tex_buf.set_storage(range);
        let bv1 = tex_buf.buffer_view();
        assert_ne!(bv1, ash::vk::BufferView::null());
        // Calling `set_storage` with identical range reuses the cached view.
        tex_buf.set_storage(range);
        assert_eq!(tex_buf.buffer_view(), bv1);
        pipeline.set_texture_and_sampler(ShaderStage::Vertex, 2, &tex_buf, None);
        assert_eq!(
            pipeline
                .state
                .lock()
                .gfx
                .texel_buffers
                .get(&2)
                .map(|t| (t.view, t.offset, t.len)),
            Some((bv1, 0, 64))
        );
        pipeline.unbind_texture(ShaderStage::Vertex, 2);
        assert!(!pipeline.state.lock().gfx.texel_buffers.contains_key(&2));

        drop(tex_buf);
        buffers.clear(&device);
    }

    #[test]
    fn ssbo_descriptor_exposes_full_backing_buffer_range_past_small_descriptor_size() {
        use ryujinx_graphics_gal::{BufferAssignment, BufferRange};

        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());
        let pipeline = VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers));

        // Create a 16 KiB backing buffer and bind an SSBO at offset 1024 with a
        // small guest descriptor size (0x400 = 1024 bytes, matching The Witcher 3's
        // compute CB0 tiled light-list descriptor). Resolution must expose the full
        // remaining backing buffer (`16 KiB - 1024 = 15360`) capped by
        // `max_storage_buffer_range` so writes/reads past `0x400` succeed under
        // `robustBufferAccess` / `robustBufferAccess2`.
        let handle = buffers.create(&device, 16_384).expect("create ssbo");
        pipeline.set_storage_buffers(&[BufferAssignment::new(
            0,
            BufferRange::with_write(handle, 1024, 0x400, true),
        )]);

        let state = pipeline.state.lock();
        let mut resolved = super::ResolvedBindings::default();
        let _ = pipeline.resolve_buffers_for_draw(
            &state,
            &super::DrawKind::Direct {
                vertex_count: 0,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            },
            false,
            1,
            0,
            device.mirror_epoch_fast(),
            false,
            &mut resolved,
        );
        drop(state);

        let expected_len = (16_384u64 - 1024).min(device.max_storage_buffer_range());
        let &(_, off, len) = resolved
            .ssbos
            .get(&0)
            .expect("binding 0 must resolve in ssbos");
        assert_eq!(off, 1024);
        assert_eq!(len, expected_len);

        buffers.clear(&device);
    }

    #[test]
    fn cond_pred_reduce_compute_shader_reduces_multi_slot_occlusion_queries() {
        type ReducerCase<'a> = (u32, &'a [(u32, u32)], u32);
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let (buf, mut alloc) = device
            .create_host_buffer(
                256 * 4,
                ash::vk::BufferUsageFlags::STORAGE_BUFFER,
                gpu_allocator::MemoryLocation::CpuToGpu,
            )
            .expect("create host SSBO");
        let reducer = super::CondPredReducer::new(&device, buf).expect("create CondPredReducer");

        // Populate test occlusion query counts in slots 0..64.
        let mut init = [0u32; 256];
        init[10] = 0;
        init[11] = 0; // seg (10, 2) => 0
        init[20] = 0;
        init[21] = 42; // seg (20, 2) => 42
        init[30] = 0;
        init[31] = 0;
        init[40] = 7;
        init[41] = 0;
        init[50] = 8; // segs [(30,2),(40,2),(50,1)] => 7 | 8 = 15
        {
            let slice = alloc.mapped_slice_mut().expect("mapped");
            for (i, &v) in init.iter().enumerate() {
                slice[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        let cases: &[ReducerCase<'_>] = &[
            (100, &[(10, 2)], 0),
            (101, &[(20, 2)], 42),
            (102, &[(30, 2), (40, 2), (50, 1)], 15),
        ];

        {
            let mut rec = device.recorder();
            let (_, cmd) = rec.ensure_recording(&device).expect("record");
            let dev = device.device();
            for &(dst_slot, segs, _) in cases {
                let mut pc = [0u32; 9];
                pc[0] = dst_slot;
                for (i, &(first, count)) in segs.iter().enumerate() {
                    pc[1 + i * 2] = first;
                    pc[2 + i * 2] = count;
                }
                let mut pc_bytes = [0u8; 36];
                for (i, &w) in pc.iter().enumerate() {
                    pc_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }
                unsafe {
                    dev.cmd_bind_pipeline(
                        cmd,
                        ash::vk::PipelineBindPoint::COMPUTE,
                        reducer.pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        ash::vk::PipelineBindPoint::COMPUTE,
                        reducer.pipeline_layout,
                        0,
                        &[reducer.desc_set],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cmd,
                        reducer.pipeline_layout,
                        ash::vk::ShaderStageFlags::COMPUTE,
                        0,
                        &pc_bytes,
                    );
                    dev.cmd_dispatch(cmd, 1, 1, 1);
                }
            }
            rec.clear_bound_compute_pipeline();
        }
        device.flush_and_wait().expect("flush");

        let slice = alloc.mapped_slice().expect("mapped");
        for &(dst_slot, _, expected) in cases {
            let off = (dst_slot as usize) * 4;
            let got = u32::from_le_bytes(slice[off..off + 4].try_into().unwrap());
            assert_eq!(got, expected, "reduced slot {dst_slot} mismatch");
        }

        reducer.destroy(&device);
        device.destroy_buffer_alloc(buf, alloc);
    }

    #[test]
    fn clamp_scissor_to_extent_enforces_framebuffer_bounds() {
        use super::clamp_scissor_to_extent;
        use ash::vk;

        let fb = vk::Extent2D {
            width: 8192,
            height: 4096,
        };
        // Maxwell disabled-scissor default (0xffff x 0xffff) must clamp cleanly.
        let unclamped = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 0xffff,
                height: 0xffff,
            },
        };
        assert_eq!(
            clamp_scissor_to_extent(unclamped, fb),
            vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: fb,
            }
        );

        // Partial overlap past right edge clamps width to remaining pixels.
        let partial = vk::Rect2D {
            offset: vk::Offset2D { x: 8000, y: 100 },
            extent: vk::Extent2D {
                width: 1000,
                height: 500,
            },
        };
        assert_eq!(
            clamp_scissor_to_extent(partial, fb),
            vk::Rect2D {
                offset: vk::Offset2D { x: 8000, y: 100 },
                extent: vk::Extent2D {
                    width: 192,
                    height: 500,
                },
            }
        );

        // Completely out-of-bounds scissor collapses to empty extent at edge.
        let oob = vk::Rect2D {
            offset: vk::Offset2D { x: 8200, y: 0 },
            extent: vk::Extent2D {
                width: 512,
                height: 512,
            },
        };
        assert_eq!(
            clamp_scissor_to_extent(oob, fb),
            vk::Rect2D {
                offset: vk::Offset2D { x: 8192, y: 0 },
                extent: vk::Extent2D {
                    width: 0,
                    height: 512,
                },
            }
        );
    }
}
