//! Cached Vulkan `VkDescriptorSetLayout`, `VkPipelineLayout`, and graphics /
//! compute `VkPipeline` objects.
//!
//! Port of C# `Ryujinx.Graphics.Vulkan.PipelineLayoutCache` +
//! `PipelineState` / `PipelineUid` caching: pipelines enable all 7 Vulkan 1.0
//! dynamic states (`VIEWPORT`, `SCISSOR`, `DEPTH_BIAS`, `BLEND_CONSTANTS`,
//! `STENCIL_COMPARE_MASK`, `STENCIL_WRITE_MASK`, `STENCIL_REFERENCE`) so
//! changing dynamic parameters never causes a pipeline-cache miss.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;
use parking_lot::{Mutex, RwLock};
use ryujinx_graphics_gal::{ResourceLayout, ResourceStages, ResourceType, ShaderStage};

use crate::cb_pool::DeferredResource;
use crate::device::{
    BlendState, DepthStencilState, RasterizerState, StepContext, VulkanDevice, VulkanError,
};
use crate::render_pass::{MAX_COLOR_ATTACHMENTS, RenderPassKey};

/// One binding declaration inside a descriptor set layout key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BindingSpec {
    /// Binding index within its descriptor set.
    pub binding: u32,
    /// Raw `VkDescriptorType` discriminant (for `Ord` + `Hash`).
    pub descriptor_type_raw: i32,
    /// Descriptor array count (usually 1).
    pub count: u32,
    /// Raw `VkShaderStageFlags` bitmask.
    pub stage_flags_raw: u32,
}

impl BindingSpec {
    /// Build a binding spec from Vulkan types.
    #[must_use]
    pub const fn new(
        binding: u32,
        ty: vk::DescriptorType,
        count: u32,
        stages: vk::ShaderStageFlags,
    ) -> Self {
        Self {
            binding,
            descriptor_type_raw: ty.as_raw(),
            count,
            stage_flags_raw: stages.as_raw(),
        }
    }

    /// The `vk::DescriptorType` for this binding.
    #[must_use]
    pub const fn descriptor_type(self) -> vk::DescriptorType {
        vk::DescriptorType::from_raw(self.descriptor_type_raw)
    }

    /// The `vk::ShaderStageFlags` for this binding.
    #[must_use]
    pub const fn stage_flags(self) -> vk::ShaderStageFlags {
        vk::ShaderStageFlags::from_raw(self.stage_flags_raw)
    }
}

/// Key uniquely identifying a `VkPipelineLayout` and its `VkDescriptorSetLayout`s.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PipelineLayoutKey {
    /// Per-set sorted binding declarations.
    pub sets: Vec<Vec<BindingSpec>>,
}

impl PipelineLayoutKey {
    /// Build a canonical layout key from a GAL [`ResourceLayout`] emitted by
    /// `ShaderInfoBuilder` (4+ sets: Uniform=0, Storage=1, Texture=2, Image=3).
    #[must_use]
    pub fn from_resource_layout(layout: &ResourceLayout) -> Self {
        let mut sets = Vec::with_capacity(layout.sets.len());
        for set in &layout.sets {
            let mut bindings: Vec<BindingSpec> = Vec::new();
            for desc in &set.descriptors {
                let Ok(binding) = u32::try_from(desc.binding) else {
                    continue;
                };
                let count = u32::try_from(desc.count).unwrap_or(1).max(1);
                let ty = resource_type_to_vk(desc.resource_type);
                let stages = resource_stages_to_vk(desc.stages);
                if let Some(existing) = bindings.iter_mut().find(|b| b.binding == binding) {
                    existing.stage_flags_raw |= stages.as_raw();
                    existing.count = existing.count.max(count);
                } else {
                    bindings.push(BindingSpec::new(binding, ty, count, stages));
                }
            }
            bindings.sort_unstable();
            sets.push(bindings);
        }
        Self { sets }
    }
}

/// Cached pipeline layout entry owning its `VkPipelineLayout` and per-set
/// `VkDescriptorSetLayout` handles.
pub struct PipelineLayoutEntry {
    /// The canonical key that built this entry.
    pub key: PipelineLayoutKey,
    /// Per-set descriptor set layouts (index == set index).
    pub set_layouts: Vec<vk::DescriptorSetLayout>,
    /// Whether each set layout was created with `UPDATE_AFTER_BIND_POOL` (so
    /// descriptor sets for that set must come from an `UPDATE_AFTER_BIND` pool).
    pub set_update_after_bind: Vec<bool>,
    /// The combined Vulkan pipeline layout.
    pub pipeline_layout: vk::PipelineLayout,
}

/// Cache of `VkDescriptorSetLayout` and `VkPipelineLayout` objects.
#[derive(Default)]
pub struct PipelineLayoutCache {
    set_layouts: HashMap<Vec<BindingSpec>, vk::DescriptorSetLayout>,
    pipeline_layouts: HashMap<PipelineLayoutKey, Arc<PipelineLayoutEntry>>,
}

/// Returns `true` if `bindings` exceed conservative non-`UPDATE_AFTER_BIND`
/// per-stage descriptor limits, so the layout must use an `UPDATE_AFTER_BIND`
/// descriptor pool. Small arrays stay in regular pools to preserve the finite
/// device-global `maxUpdateAfterBindDescriptorsInAllPools` heap (1M on Intel).
fn bindings_exceed_non_uab_limits(bindings: &[BindingSpec]) -> bool {
    let mut samplers = 0u32;
    let mut sampled_images = 0u32;
    let mut storage_images = 0u32;
    let mut ubos = 0u32;
    let mut ssbos = 0u32;
    for b in bindings {
        let c = b.count.max(1);
        match b.descriptor_type() {
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
                samplers = samplers.saturating_add(c);
                sampled_images = sampled_images.saturating_add(c);
            }
            vk::DescriptorType::SAMPLER => {
                samplers = samplers.saturating_add(c);
            }
            vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::UNIFORM_TEXEL_BUFFER => {
                sampled_images = sampled_images.saturating_add(c);
            }
            vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                storage_images = storage_images.saturating_add(c);
            }
            vk::DescriptorType::UNIFORM_BUFFER => {
                ubos = ubos.saturating_add(c);
            }
            vk::DescriptorType::STORAGE_BUFFER => {
                ssbos = ssbos.saturating_add(c);
            }
            _ => {}
        }
    }
    samplers > 16 || sampled_images > 16 || storage_images > 8 || ubos > 12 || ssbos > 8
}

impl PipelineLayoutCache {
    /// Get or create a [`PipelineLayoutEntry`] for `key`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if layout creation fails.
    pub fn get_or_create(
        &mut self,
        device: &ash::Device,
        key: PipelineLayoutKey,
        update_after_bind_supported: bool,
        partially_bound_supported: bool,
    ) -> Result<Arc<PipelineLayoutEntry>, VulkanError> {
        if let Some(entry) = self.pipeline_layouts.get(&key) {
            return Ok(Arc::clone(entry));
        }

        let mut set_layouts = Vec::with_capacity(key.sets.len());
        let mut set_update_after_bind = Vec::with_capacity(key.sets.len());
        for bindings in &key.sets {
            let has_array = bindings.iter().any(|b| b.count > 1);
            let use_uab = update_after_bind_supported
                && has_array
                && bindings_exceed_non_uab_limits(bindings);
            set_update_after_bind.push(use_uab);
            let dsl = if let Some(&existing) = self.set_layouts.get(bindings) {
                existing
            } else {
                let vk_bindings: Vec<vk::DescriptorSetLayoutBinding> = bindings
                    .iter()
                    .map(|b| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(b.binding)
                            .descriptor_type(b.descriptor_type())
                            .descriptor_count(b.count)
                            .stage_flags(b.stage_flags())
                    })
                    .collect();
                let need_binding_flags = use_uab || (has_array && partially_bound_supported);
                let binding_flags: Vec<vk::DescriptorBindingFlags> = if need_binding_flags {
                    bindings
                        .iter()
                        .map(|b| {
                            if b.count > 1 {
                                let mut f = if use_uab {
                                    match b.descriptor_type() {
                                        vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                                        | vk::DescriptorType::SAMPLED_IMAGE
                                        | vk::DescriptorType::SAMPLER
                                        | vk::DescriptorType::STORAGE_IMAGE
                                        | vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                                        | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                                            vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                                        }
                                        _ => vk::DescriptorBindingFlags::empty(),
                                    }
                                } else {
                                    vk::DescriptorBindingFlags::empty()
                                };
                                if partially_bound_supported {
                                    f |= vk::DescriptorBindingFlags::PARTIALLY_BOUND;
                                }
                                f
                            } else {
                                vk::DescriptorBindingFlags::empty()
                            }
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default()
                    .binding_flags(&binding_flags);
                let mut dsl_info =
                    vk::DescriptorSetLayoutCreateInfo::default().bindings(&vk_bindings);
                if use_uab {
                    dsl_info =
                        dsl_info.flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL);
                }
                if need_binding_flags {
                    dsl_info = dsl_info.push_next(&mut flags_info);
                }
                // SAFETY: valid create info; destroyed in `PipelineLayoutCache::destroy`.
                let created = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }?;
                self.set_layouts.insert(bindings.clone(), created);
                created
            };
            set_layouts.push(dsl);
        }

        let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        // SAFETY: all `set_layouts` are live; destroyed in `PipelineLayoutCache::destroy`.
        let pipeline_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }?;

        let entry = Arc::new(PipelineLayoutEntry {
            key: key.clone(),
            set_layouts,
            set_update_after_bind,
            pipeline_layout,
        });
        self.pipeline_layouts.insert(key, Arc::clone(&entry));
        Ok(entry)
    }

    /// Number of cached pipeline layouts (diagnostics/tests).
    #[must_use]
    pub fn layout_count(&self) -> usize {
        self.pipeline_layouts.len()
    }

    /// Destroy all cached layouts (device must be idle).
    pub fn destroy(&mut self, device: &VulkanDevice) {
        let dev = device.device();
        for (_, entry) in self.pipeline_layouts.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_pipeline_layout(entry.pipeline_layout, None) };
        }
        for (_, dsl) in self.set_layouts.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_descriptor_set_layout(dsl, None) };
        }
    }
}

/// Hashable vertex input binding description for [`GraphicsPipelineKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexBindingKey {
    /// Binding slot index (`0..=32`).
    pub binding: u32,
    /// Stride in bytes.
    pub stride: u32,
    /// Raw `VkVertexInputRate` (`VERTEX` or `INSTANCE`).
    pub input_rate_raw: i32,
}

/// Hashable vertex attribute description for [`GraphicsPipelineKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexAttribKey {
    /// Shader input location.
    pub location: u32,
    /// Vertex buffer binding index.
    pub binding: u32,
    /// Raw `VkFormat`.
    pub format_raw: i32,
    /// Byte offset within the vertex.
    pub offset: u32,
}

/// Hashable per-attachment blend state (excluding dynamic blend constants).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorBlendAttachmentKey {
    /// Blending enable.
    pub enable: bool,
    /// Raw `VkBlendFactor` / `VkBlendOp` discriminants.
    pub src_color: i32,
    /// Raw dst color blend factor.
    pub dst_color: i32,
    /// Raw color blend op.
    pub color_op: i32,
    /// Raw src alpha blend factor.
    pub src_alpha: i32,
    /// Raw dst alpha blend factor.
    pub dst_alpha: i32,
    /// Raw alpha blend op.
    pub alpha_op: i32,
    /// Raw `VkColorComponentFlags`.
    pub write_mask: u32,
}

impl ColorBlendAttachmentKey {
    /// Convert from [`BlendState`].
    #[must_use]
    pub(crate) const fn from_blend(b: &BlendState) -> Self {
        Self {
            enable: b.enable,
            src_color: b.src_color.as_raw(),
            dst_color: b.dst_color.as_raw(),
            color_op: b.color_op.as_raw(),
            src_alpha: b.src_alpha.as_raw(),
            dst_alpha: b.dst_alpha.as_raw(),
            alpha_op: b.alpha_op.as_raw(),
            write_mask: b.write_mask.as_raw(),
        }
    }

    /// Build the Vulkan blend attachment state struct.
    pub const fn to_vk(self) -> vk::PipelineColorBlendAttachmentState {
        vk::PipelineColorBlendAttachmentState {
            blend_enable: if self.enable { vk::TRUE } else { vk::FALSE },
            src_color_blend_factor: vk::BlendFactor::from_raw(self.src_color),
            dst_color_blend_factor: vk::BlendFactor::from_raw(self.dst_color),
            color_blend_op: vk::BlendOp::from_raw(self.color_op),
            src_alpha_blend_factor: vk::BlendFactor::from_raw(self.src_alpha),
            dst_alpha_blend_factor: vk::BlendFactor::from_raw(self.dst_alpha),
            alpha_blend_op: vk::BlendOp::from_raw(self.alpha_op),
            color_write_mask: vk::ColorComponentFlags::from_raw(self.write_mask),
        }
    }
}

/// Hashable stencil face ops (masks and reference are dynamic states!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(clippy::struct_field_names)]
pub struct StencilOpKey {
    /// Raw `VkStencilOp` fail op.
    pub fail_op: i32,
    /// Raw pass op.
    pub pass_op: i32,
    /// Raw depth-fail op.
    pub depth_fail_op: i32,
    /// Raw `VkCompareOp`.
    pub compare_op: i32,
}

impl StencilOpKey {
    /// Extract the non-dynamic fields of a [`vk::StencilOpState`].
    #[must_use]
    pub const fn from_vk(s: vk::StencilOpState) -> Self {
        Self {
            fail_op: s.fail_op.as_raw(),
            pass_op: s.pass_op.as_raw(),
            depth_fail_op: s.depth_fail_op.as_raw(),
            compare_op: s.compare_op.as_raw(),
        }
    }

    /// Convert back to [`vk::StencilOpState`] (masks/reference supplied dynamically).
    pub const fn to_vk(self) -> vk::StencilOpState {
        vk::StencilOpState {
            fail_op: vk::StencilOp::from_raw(self.fail_op),
            pass_op: vk::StencilOp::from_raw(self.pass_op),
            depth_fail_op: vk::StencilOp::from_raw(self.depth_fail_op),
            compare_op: vk::CompareOp::from_raw(self.compare_op),
            compare_mask: 0xFF,
            write_mask: 0xFF,
            reference: 0,
        }
    }
}

/// Complete hashable key for a cached graphics `VkPipeline`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[allow(clippy::struct_excessive_bools)]
pub struct GraphicsPipelineKey {
    /// Monotonic program id (evicted on `VulkanProgram::drop`).
    pub program_id: u64,
    /// Pipeline layout handle.
    pub pipeline_layout: vk::PipelineLayout,
    /// Compatible render pass key.
    pub render_pass_key: RenderPassKey,
    /// Raw `VkPrimitiveTopology`.
    pub topology_raw: i32,
    /// Primitive restart enable.
    pub primitive_restart: bool,
    /// Tessellation patch control points (0 if unused).
    pub patch_control_points: u32,
    /// Vertex buffer bindings.
    pub vertex_bindings: Vec<VertexBindingKey>,
    /// Vertex attributes.
    pub vertex_attribs: Vec<VertexAttribKey>,
    /// Raw `VkPolygonMode`.
    pub polygon_mode_raw: i32,
    /// Raw `VkCullModeFlags`.
    pub cull_mode_raw: u32,
    /// Raw `VkFrontFace`.
    pub front_face_raw: i32,
    /// Rasterizer discard enable.
    pub rasterizer_discard: bool,
    /// Depth clamp enable.
    pub depth_clamp: bool,
    /// Depth bias enable (factors themselves are dynamic).
    pub depth_bias_enable: bool,
    /// `f32::to_bits()` of line width.
    pub line_width_bits: u32,
    /// `VK_EXT_depth_clip_control` `[-1, 1]` clip depth range.
    pub negative_one_to_one: bool,
    /// Depth test enable.
    pub depth_test: bool,
    /// Depth write enable.
    pub depth_write: bool,
    /// Raw `VkCompareOp` for depth test.
    pub depth_compare_raw: i32,
    /// Stencil test enable.
    pub stencil_test: bool,
    /// Front stencil ops.
    pub stencil_front: StencilOpKey,
    /// Back stencil ops.
    pub stencil_back: StencilOpKey,
    /// Logic op enable.
    pub logic_op_enable: bool,
    /// Raw `VkLogicOp`.
    pub logic_op_raw: i32,
    /// Alpha-to-coverage multisample enable (`set_multisample_state`).
    pub alpha_to_coverage_enable: bool,
    /// Alpha-to-one multisample enable (`set_multisample_state`).
    pub alpha_to_one_enable: bool,
    /// Per-color-attachment blend keys (`0..render_pass_key.color_count`).
    pub color_blends: [ColorBlendAttachmentKey; MAX_COLOR_ATTACHMENTS],
    /// Number of viewports/scissors (typically 1).
    pub viewport_count: u32,
}

/// Static inputs needed on a graphics pipeline cache miss (not part of hash
/// beyond `program_id` + `render_pass_key`).
pub struct GraphicsPipelineCreateInputs<'a> {
    /// Shader modules of the program.
    pub stages: &'a [(ShaderStage, vk::ShaderModule)],
    /// Compatible render pass handle.
    pub render_pass: vk::RenderPass,
}

/// Complete hashable key for a cached compute `VkPipeline`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ComputePipelineKey {
    /// Monotonic program id.
    pub program_id: u64,
    /// Pipeline layout handle.
    pub pipeline_layout: vk::PipelineLayout,
}

/// Cache key for a `VK_EXT_graphics_pipeline_library` vertex-input interface library.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct GplVertexInputKey {
    topology_raw: i32,
    primitive_restart: bool,
    vertex_bindings: Vec<VertexBindingKey>,
    vertex_attribs: Vec<VertexAttribKey>,
}

/// Cache key for a `VK_EXT_graphics_pipeline_library` pre-rasterization shaders library.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct GplPreRastKey {
    program_id: u64,
    pipeline_layout: vk::PipelineLayout,
    render_pass_key: RenderPassKey,
    patch_control_points: u32,
    is_patch_list: bool,
    viewport_count: u32,
    negative_one_to_one: bool,
    polygon_mode_raw: i32,
    cull_mode_raw: u32,
    front_face_raw: i32,
    depth_clamp: bool,
    depth_bias_enable: bool,
    line_width_bits: u32,
}

/// Cache key for a `VK_EXT_graphics_pipeline_library` fragment shader library.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct GplFragShaderKey {
    program_id: u64,
    pipeline_layout: vk::PipelineLayout,
    render_pass_key: RenderPassKey,
    depth_test: bool,
    depth_write: bool,
    depth_compare_raw: i32,
    stencil_test: bool,
    stencil_front: StencilOpKey,
    stencil_back: StencilOpKey,
    alpha_to_coverage_enable: bool,
    alpha_to_one_enable: bool,
}

/// Cache key for a `VK_EXT_graphics_pipeline_library` fragment-output interface library.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct GplFragOutputKey {
    render_pass_key: RenderPassKey,
    logic_op_enable: bool,
    logic_op_raw: i32,
    alpha_to_coverage_enable: bool,
    alpha_to_one_enable: bool,
    color_blends: [ColorBlendAttachmentKey; MAX_COLOR_ATTACHMENTS],
}

/// Application-level cache of compiled graphics and compute `VkPipeline`s,
/// backed by the device's `VkPipelineCache` and optional
/// `VK_EXT_graphics_pipeline_library` fast-link + async LTO pipeline libraries.
pub struct PipelineCacheStore {
    graphics: HashMap<GraphicsPipelineKey, vk::Pipeline>,
    compute: HashMap<ComputePipelineKey, vk::Pipeline>,
    gpl_vertex_input: HashMap<GplVertexInputKey, vk::Pipeline>,
    gpl_pre_rast: HashMap<GplPreRastKey, vk::Pipeline>,
    gpl_frag_shader: HashMap<GplFragShaderKey, vk::Pipeline>,
    gpl_frag_output: HashMap<GplFragOutputKey, vk::Pipeline>,
    /// Background-optimized LTO pipelines ready to swap into `graphics`.
    ready_lto: Arc<Mutex<Vec<(GraphicsPipelineKey, vk::Pipeline)>>>,
    /// Keys that already have an async background LTO job submitted.
    lto_submitted: HashSet<GraphicsPipelineKey>,
    /// Fast-link pipelines superseded by background LTO pipelines, queued for
    /// deferred destruction once the GPU command buffer finishes.
    retired_replaced: Vec<DeferredResource>,
    /// Shared RW lock: background LTO workers hold read lock; `evict_program` /
    /// `destroy` take write lock before retiring any GPL library handle.
    lto_guard: Arc<RwLock<()>>,
    /// Evicted `program_id`s checked by queued LTO workers before touching handles.
    evicted_programs: Arc<Mutex<HashSet<u64>>>,
    /// Set during `destroy` so any still-queued LTO workers exit immediately.
    destroyed: Arc<AtomicBool>,
}

impl Default for PipelineCacheStore {
    fn default() -> Self {
        Self {
            graphics: HashMap::new(),
            compute: HashMap::new(),
            gpl_vertex_input: HashMap::new(),
            gpl_pre_rast: HashMap::new(),
            gpl_frag_shader: HashMap::new(),
            gpl_frag_output: HashMap::new(),
            ready_lto: Arc::new(Mutex::new(Vec::new())),
            lto_submitted: HashSet::new(),
            retired_replaced: Vec::new(),
            lto_guard: Arc::new(RwLock::new(())),
            evicted_programs: Arc::new(Mutex::new(HashSet::new())),
            destroyed: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl PipelineCacheStore {
    /// Swaps any background-completed LTO pipelines into the live graphics cache,
    /// queuing superseded fast-link pipelines into `retired_replaced`.
    fn absorb_ready_lto(&mut self) {
        let mut ready = self.ready_lto.lock();
        if ready.is_empty() {
            return;
        }
        for (key, lto_pipe) in ready.drain(..) {
            if let Some(old) = self.graphics.insert(key, lto_pipe) {
                self.retired_replaced.push(DeferredResource::Pipeline(old));
            }
        }
    }

    /// Drains fast-link pipelines superseded by background LTO optimization so
    /// the caller can submit them to the command recorder's deferred-drop list.
    pub fn drain_retired(&mut self) -> Vec<DeferredResource> {
        std::mem::take(&mut self.retired_replaced)
    }

    /// Number of cached GPL pre-rasterization + fragment shader libraries (diagnostics/tests).
    #[must_use]
    pub fn gpl_shader_library_counts(&self) -> (usize, usize, usize, usize) {
        (
            self.gpl_vertex_input.len(),
            self.gpl_pre_rast.len(),
            self.gpl_frag_shader.len(),
            self.gpl_frag_output.len(),
        )
    }

    /// Get or compile a graphics `VkPipeline` matching `key`.
    ///
    /// When `VK_EXT_graphics_pipeline_library` and async pipeline compilation are
    /// enabled, compiles/reuses the 4 independent GPL sub-libraries, fast-links
    /// an executable pipeline immediately with zero shader stutter, and queues a
    /// background `LINK_TIME_OPTIMIZATION` pipeline swap off the GPU thread.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if `vkCreateGraphicsPipelines` fails.
    #[allow(clippy::too_many_lines)]
    pub fn get_or_create_graphics(
        &mut self,
        device: &VulkanDevice,
        key: GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
    ) -> Result<vk::Pipeline, VulkanError> {
        self.absorb_ready_lto();
        if let Some(&pipe) = self.graphics.get(&key) {
            return Ok(pipe);
        }

        // Try the zero-stutter `VK_EXT_graphics_pipeline_library` fast-link path
        // for standard rasterizing pipelines (VS + FS, no rasterizer_discard).
        let has_vertex = inputs.stages.iter().any(|&(s, _)| s == ShaderStage::Vertex);
        let has_fragment = inputs
            .stages
            .iter()
            .any(|&(s, _)| s == ShaderStage::Fragment);
        if device.graphics_pipeline_library_supported()
            && device.async_pipeline_compile()
            && !key.rasterizer_discard
            && has_vertex
            && has_fragment
        {
            if let Ok(pipe) = self.try_create_graphics_gpl(device, &key, inputs) {
                self.graphics.insert(key, pipe);
                return Ok(pipe);
            }
        }

        let stages: Vec<vk::PipelineShaderStageCreateInfo> = inputs
            .stages
            .iter()
            .filter_map(|&(stage, module)| {
                let flag = shader_stage_to_vk(stage);
                if flag == vk::ShaderStageFlags::COMPUTE {
                    return None;
                }
                // Vulkan VUID-VkGraphicsPipelineCreateInfo-pStages-06894:
                // when `rasterizerDiscardEnable == VK_TRUE`, fragment shader
                // state is absent so `pStages` must not include FRAGMENT.
                if key.rasterizer_discard && flag == vk::ShaderStageFlags::FRAGMENT {
                    return None;
                }
                Some(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(flag)
                        .module(module)
                        .name(c"main"),
                )
            })
            .collect();

        let bindings: Vec<vk::VertexInputBindingDescription> = key
            .vertex_bindings
            .iter()
            .map(|b| {
                vk::VertexInputBindingDescription::default()
                    .binding(b.binding)
                    .stride(b.stride)
                    .input_rate(vk::VertexInputRate::from_raw(b.input_rate_raw))
            })
            .collect();
        let attribs: Vec<vk::VertexInputAttributeDescription> = key
            .vertex_attribs
            .iter()
            .map(|a| {
                vk::VertexInputAttributeDescription::default()
                    .location(a.location)
                    .binding(a.binding)
                    .format(vk::Format::from_raw(a.format_raw))
                    .offset(a.offset)
            })
            .collect();
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attribs);

        let topology = vk::PrimitiveTopology::from_raw(key.topology_raw);
        let topology_supports_restart = if device.primitive_topology_list_restart_supported() {
            device.primitive_topology_patch_list_restart_supported()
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
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(topology)
            .primitive_restart_enable(key.primitive_restart && topology_supports_restart);

        let tess_state = vk::PipelineTessellationStateCreateInfo::default()
            .patch_control_points(key.patch_control_points.max(1));

        let vp_count = key.viewport_count.max(1);
        let mut depth_clip = vk::PipelineViewportDepthClipControlCreateInfoEXT::default()
            .negative_one_to_one(key.negative_one_to_one);
        let mut viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(vp_count)
            .scissor_count(vp_count);
        if device.depth_clip_control_supported() {
            viewport_state = viewport_state.push_next(&mut depth_clip);
        }

        let line_width = f32::from_bits(key.line_width_bits);
        let polygon_mode = if device.fill_mode_non_solid_supported() {
            vk::PolygonMode::from_raw(key.polygon_mode_raw)
        } else {
            vk::PolygonMode::FILL
        };
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(polygon_mode)
            .cull_mode(vk::CullModeFlags::from_raw(key.cull_mode_raw))
            .front_face(vk::FrontFace::from_raw(key.front_face_raw))
            .rasterizer_discard_enable(key.rasterizer_discard)
            .depth_clamp_enable(key.depth_clamp && device.depth_clamp_supported())
            .depth_bias_enable(key.depth_bias_enable)
            .line_width(if device.wide_lines_supported() || line_width <= 1.0 {
                line_width
            } else {
                1.0
            });

        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(key.render_pass_key.samples)
            .alpha_to_coverage_enable(key.alpha_to_coverage_enable)
            .alpha_to_one_enable(key.alpha_to_one_enable && device.alpha_to_one_supported());

        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(key.depth_test && key.render_pass_key.has_depth_stencil())
            .depth_write_enable(key.depth_write && key.render_pass_key.has_depth_stencil())
            .depth_compare_op(vk::CompareOp::from_raw(key.depth_compare_raw))
            .stencil_test_enable(key.stencil_test && key.render_pass_key.has_depth_stencil())
            .front(key.stencil_front.to_vk())
            .back(key.stencil_back.to_vk());

        let color_count = usize::from(key.render_pass_key.color_count).min(MAX_COLOR_ATTACHMENTS);
        let mut blend_attachments = Vec::with_capacity(color_count);
        for i in 0..color_count {
            let att = if !device.independent_blend_supported() && i > 0 {
                key.color_blends[0].to_vk()
            } else {
                key.color_blends[i].to_vk()
            };
            blend_attachments.push(att);
        }
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(key.logic_op_enable && device.logic_op_supported())
            .logic_op(vk::LogicOp::from_raw(key.logic_op_raw))
            .attachments(&blend_attachments);

        let full_dynamic_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::DEPTH_BIAS,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        let discard_dynamic_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::DEPTH_BIAS,
        ];
        let dynamic_states: &[vk::DynamicState] = if key.rasterizer_discard {
            &discard_dynamic_states
        } else {
            &full_dynamic_states
        };
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dynamic_states);

        let mut gp_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic_state)
            .layout(key.pipeline_layout)
            .render_pass(inputs.render_pass)
            .subpass(0);
        if topology == vk::PrimitiveTopology::PATCH_LIST {
            gp_info = gp_info.tessellation_state(&tess_state);
        }

        let infos = [gp_info];
        // SAFETY: all referenced handles (`stages`, `layout`, `render_pass`) are live.
        let pipeline = unsafe {
            device
                .device()
                .create_graphics_pipelines(device.pipeline_cache_handle(), &infos, None)
        }
        .map_err(|(_, e)| VulkanError::Vk(e))
        .step_ctx(|| {
            format!(
                "create cached graphics pipeline (program_id={}, stages={}, topology={topology:?}, \
                 color_count={}, has_ds={}, vbindings={}, vattribs={})",
                key.program_id,
                stages.len(),
                key.render_pass_key.color_count,
                key.render_pass_key.has_depth_stencil(),
                key.vertex_bindings.len(),
                key.vertex_attribs.len(),
            )
        })?[0];

        self.graphics.insert(key, pipeline);
        device.record_pipeline_compiled();
        Ok(pipeline)
    }

    /// Builds or reuses the 4 `VK_EXT_graphics_pipeline_library` parts, fast-links
    /// an executable pipeline immediately, and dispatches a background LTO link job.
    #[allow(clippy::too_many_lines)]
    fn try_create_graphics_gpl(
        &mut self,
        device: &VulkanDevice,
        key: &GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
    ) -> Result<vk::Pipeline, VulkanError> {
        let dev = device.device();
        let cache = device.pipeline_cache_handle();
        let lib_flags = vk::PipelineCreateFlags::LIBRARY_KHR
            | vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT;

        // 1. Vertex Input Interface library.
        let vi_key = GplVertexInputKey {
            topology_raw: key.topology_raw,
            primitive_restart: key.primitive_restart,
            vertex_bindings: key.vertex_bindings.clone(),
            vertex_attribs: key.vertex_attribs.clone(),
        };
        let vi_lib = if let Some(&lib) = self.gpl_vertex_input.get(&vi_key) {
            lib
        } else {
            let bindings: Vec<vk::VertexInputBindingDescription> = key
                .vertex_bindings
                .iter()
                .map(|b| {
                    vk::VertexInputBindingDescription::default()
                        .binding(b.binding)
                        .stride(b.stride)
                        .input_rate(vk::VertexInputRate::from_raw(b.input_rate_raw))
                })
                .collect();
            let attribs: Vec<vk::VertexInputAttributeDescription> = key
                .vertex_attribs
                .iter()
                .map(|a| {
                    vk::VertexInputAttributeDescription::default()
                        .location(a.location)
                        .binding(a.binding)
                        .format(vk::Format::from_raw(a.format_raw))
                        .offset(a.offset)
                })
                .collect();
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&bindings)
                .vertex_attribute_descriptions(&attribs);
            let topology = vk::PrimitiveTopology::from_raw(key.topology_raw);
            let topology_supports_restart = if device.primitive_topology_list_restart_supported() {
                device.primitive_topology_patch_list_restart_supported()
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
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(topology)
                .primitive_restart_enable(key.primitive_restart && topology_supports_restart);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
            let gp_info = vk::GraphicsPipelineCreateInfo::default()
                .flags(lib_flags)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .push_next(&mut gpl_info);
            // SAFETY: valid GPL vertex-input library create info.
            let lib = unsafe { dev.create_graphics_pipelines(cache, &[gp_info], None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];
            self.gpl_vertex_input.insert(vi_key, lib);
            lib
        };

        // 2. Pre-Rasterization Shaders library.
        let topology = vk::PrimitiveTopology::from_raw(key.topology_raw);
        let is_patch_list = topology == vk::PrimitiveTopology::PATCH_LIST;
        let pre_key = GplPreRastKey {
            program_id: key.program_id,
            pipeline_layout: key.pipeline_layout,
            render_pass_key: key.render_pass_key,
            patch_control_points: key.patch_control_points,
            is_patch_list,
            viewport_count: key.viewport_count,
            negative_one_to_one: key.negative_one_to_one,
            polygon_mode_raw: key.polygon_mode_raw,
            cull_mode_raw: key.cull_mode_raw,
            front_face_raw: key.front_face_raw,
            depth_clamp: key.depth_clamp,
            depth_bias_enable: key.depth_bias_enable,
            line_width_bits: key.line_width_bits,
        };
        let pre_lib = if let Some(&lib) = self.gpl_pre_rast.get(&pre_key) {
            lib
        } else {
            let stages: Vec<vk::PipelineShaderStageCreateInfo> = inputs
                .stages
                .iter()
                .filter_map(|&(stage, module)| {
                    let flag = shader_stage_to_vk(stage);
                    if flag == vk::ShaderStageFlags::COMPUTE
                        || flag == vk::ShaderStageFlags::FRAGMENT
                    {
                        return None;
                    }
                    Some(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(flag)
                            .module(module)
                            .name(c"main"),
                    )
                })
                .collect();
            let tess_state = vk::PipelineTessellationStateCreateInfo::default()
                .patch_control_points(key.patch_control_points.max(1));
            let vp_count = key.viewport_count.max(1);
            let mut depth_clip = vk::PipelineViewportDepthClipControlCreateInfoEXT::default()
                .negative_one_to_one(key.negative_one_to_one);
            let mut viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(vp_count)
                .scissor_count(vp_count);
            if device.depth_clip_control_supported() {
                viewport_state = viewport_state.push_next(&mut depth_clip);
            }
            let line_width = f32::from_bits(key.line_width_bits);
            let polygon_mode = if device.fill_mode_non_solid_supported() {
                vk::PolygonMode::from_raw(key.polygon_mode_raw)
            } else {
                vk::PolygonMode::FILL
            };
            let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(polygon_mode)
                .cull_mode(vk::CullModeFlags::from_raw(key.cull_mode_raw))
                .front_face(vk::FrontFace::from_raw(key.front_face_raw))
                .rasterizer_discard_enable(false)
                .depth_clamp_enable(key.depth_clamp && device.depth_clamp_supported())
                .depth_bias_enable(key.depth_bias_enable)
                .line_width(if device.wide_lines_supported() || line_width <= 1.0 {
                    line_width
                } else {
                    1.0
                });
            let pre_dyn = [
                vk::DynamicState::VIEWPORT,
                vk::DynamicState::SCISSOR,
                vk::DynamicState::DEPTH_BIAS,
            ];
            let dynamic_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&pre_dyn);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
            let mut gp_info = vk::GraphicsPipelineCreateInfo::default()
                .flags(lib_flags)
                .stages(&stages)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterization)
                .dynamic_state(&dynamic_state)
                .layout(key.pipeline_layout)
                .render_pass(inputs.render_pass)
                .subpass(0)
                .push_next(&mut gpl_info);
            if is_patch_list {
                gp_info = gp_info.tessellation_state(&tess_state);
            }
            // SAFETY: valid GPL pre-rasterization library create info referencing live handles.
            let lib = unsafe { dev.create_graphics_pipelines(cache, &[gp_info], None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];
            self.gpl_pre_rast.insert(pre_key, lib);
            lib
        };

        // 3. Fragment Shader library.
        let fs_key = GplFragShaderKey {
            program_id: key.program_id,
            pipeline_layout: key.pipeline_layout,
            render_pass_key: key.render_pass_key,
            depth_test: key.depth_test,
            depth_write: key.depth_write,
            depth_compare_raw: key.depth_compare_raw,
            stencil_test: key.stencil_test,
            stencil_front: key.stencil_front,
            stencil_back: key.stencil_back,
            alpha_to_coverage_enable: key.alpha_to_coverage_enable,
            alpha_to_one_enable: key.alpha_to_one_enable,
        };
        let fs_lib = if let Some(&lib) = self.gpl_frag_shader.get(&fs_key) {
            lib
        } else {
            let stages: Vec<vk::PipelineShaderStageCreateInfo> = inputs
                .stages
                .iter()
                .filter_map(|&(stage, module)| {
                    if stage != ShaderStage::Fragment {
                        return None;
                    }
                    Some(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::FRAGMENT)
                            .module(module)
                            .name(c"main"),
                    )
                })
                .collect();
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(key.render_pass_key.samples)
                .alpha_to_coverage_enable(key.alpha_to_coverage_enable)
                .alpha_to_one_enable(key.alpha_to_one_enable && device.alpha_to_one_supported());
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(key.depth_test && key.render_pass_key.has_depth_stencil())
                .depth_write_enable(key.depth_write && key.render_pass_key.has_depth_stencil())
                .depth_compare_op(vk::CompareOp::from_raw(key.depth_compare_raw))
                .stencil_test_enable(key.stencil_test && key.render_pass_key.has_depth_stencil())
                .front(key.stencil_front.to_vk())
                .back(key.stencil_back.to_vk());
            let fs_dyn = [
                vk::DynamicState::STENCIL_COMPARE_MASK,
                vk::DynamicState::STENCIL_WRITE_MASK,
                vk::DynamicState::STENCIL_REFERENCE,
            ];
            let dynamic_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&fs_dyn);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
            let gp_info = vk::GraphicsPipelineCreateInfo::default()
                .flags(lib_flags)
                .stages(&stages)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .dynamic_state(&dynamic_state)
                .layout(key.pipeline_layout)
                .render_pass(inputs.render_pass)
                .subpass(0)
                .push_next(&mut gpl_info);
            // SAFETY: valid GPL fragment-shader library create info referencing live handles.
            let lib = unsafe { dev.create_graphics_pipelines(cache, &[gp_info], None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];
            self.gpl_frag_shader.insert(fs_key, lib);
            lib
        };

        // 4. Fragment Output Interface library.
        let fo_key = GplFragOutputKey {
            render_pass_key: key.render_pass_key,
            logic_op_enable: key.logic_op_enable,
            logic_op_raw: key.logic_op_raw,
            alpha_to_coverage_enable: key.alpha_to_coverage_enable,
            alpha_to_one_enable: key.alpha_to_one_enable,
            color_blends: key.color_blends,
        };
        let fo_lib = if let Some(&lib) = self.gpl_frag_output.get(&fo_key) {
            lib
        } else {
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(key.render_pass_key.samples)
                .alpha_to_coverage_enable(key.alpha_to_coverage_enable)
                .alpha_to_one_enable(key.alpha_to_one_enable && device.alpha_to_one_supported());
            let color_count =
                usize::from(key.render_pass_key.color_count).min(MAX_COLOR_ATTACHMENTS);
            let mut blend_attachments = Vec::with_capacity(color_count);
            for i in 0..color_count {
                let att = if !device.independent_blend_supported() && i > 0 {
                    key.color_blends[0].to_vk()
                } else {
                    key.color_blends[i].to_vk()
                };
                blend_attachments.push(att);
            }
            let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
                .logic_op_enable(key.logic_op_enable && device.logic_op_supported())
                .logic_op(vk::LogicOp::from_raw(key.logic_op_raw))
                .attachments(&blend_attachments);
            let fo_dyn = [vk::DynamicState::BLEND_CONSTANTS];
            let dynamic_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&fo_dyn);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
            let gp_info = vk::GraphicsPipelineCreateInfo::default()
                .flags(lib_flags)
                .multisample_state(&multisample)
                .color_blend_state(&color_blend)
                .dynamic_state(&dynamic_state)
                .render_pass(inputs.render_pass)
                .subpass(0)
                .push_next(&mut gpl_info);
            // SAFETY: valid GPL fragment-output library create info referencing live render pass.
            let lib = unsafe { dev.create_graphics_pipelines(cache, &[gp_info], None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];
            self.gpl_frag_output.insert(fo_key, lib);
            lib
        };

        // 5. Instant fast-link combining the 4 cached GPL libraries into a live pipeline.
        let libs = [vi_lib, pre_lib, fs_lib, fo_lib];
        let mut link_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libs);
        let fast_gp = vk::GraphicsPipelineCreateInfo::default()
            .layout(key.pipeline_layout)
            .push_next(&mut link_info);
        // SAFETY: all 4 libraries and `pipeline_layout` are live.
        let fast_pipe = unsafe { dev.create_graphics_pipelines(cache, &[fast_gp], None) }
            .map_err(|(_, e)| VulkanError::Vk(e))?[0];
        device.record_gpl_fast_link();
        device.record_pipeline_compiled();

        // 6. Queue background `LINK_TIME_OPTIMIZATION` pipeline swap off the GPU thread.
        if self.lto_submitted.insert(key.clone()) {
            let bg_dev = dev.clone();
            let bg_key = key.clone();
            let bg_layout = key.pipeline_layout;
            let bg_ready = Arc::clone(&self.ready_lto);
            let bg_guard = Arc::clone(&self.lto_guard);
            let bg_evicted = Arc::clone(&self.evicted_programs);
            let bg_destroyed = Arc::clone(&self.destroyed);
            let bg_prog_id = key.program_id;
            device.inc_compiling_pipelines();
            // Pointer-safe atomic decrement via raw flag reference? We pass a
            // completion closure without holding `&VulkanDevice`; instead use a
            // shared Arc or simply track compiling count on `device`? Let's pass
            // nothing borrowing `device` — capture an Arc<AtomicU64> via helper!
            let compiling_counter = device.compiling_counter_arc();
            device.spawn_background(Box::new(move || {
                struct DecGuard(Arc<std::sync::atomic::AtomicU64>);
                impl Drop for DecGuard {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, Ordering::Relaxed);
                    }
                }
                let _dec = DecGuard(compiling_counter);
                let _read = bg_guard.read();
                if bg_destroyed.load(Ordering::Acquire) || bg_evicted.lock().contains(&bg_prog_id) {
                    return;
                }
                let mut lto_link = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libs);
                let lto_gp = vk::GraphicsPipelineCreateInfo::default()
                    .flags(vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT)
                    .layout(bg_layout)
                    .push_next(&mut lto_link);
                // SAFETY: `bg_guard.read()` keeps all 4 GPL libraries and layout live;
                // `VulkanDevice::drop` joins the worker pool before destroying device.
                if let Ok(pipes) =
                    unsafe { bg_dev.create_graphics_pipelines(cache, &[lto_gp], None) }
                {
                    if let Some(&lto_pipe) = pipes.first() {
                        bg_ready.lock().push((bg_key, lto_pipe));
                    }
                }
            }));
        }

        Ok(fast_pipe)
    }

    /// Get or compile a compute `VkPipeline` matching `key`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if `vkCreateComputePipelines` fails.
    pub fn get_or_create_compute(
        &mut self,
        device: &VulkanDevice,
        key: ComputePipelineKey,
        module: vk::ShaderModule,
    ) -> Result<vk::Pipeline, VulkanError> {
        if let Some(&pipe) = self.compute.get(&key) {
            return Ok(pipe);
        }

        let mut subgroup_size_info = device.compute_required_subgroup_size().map(|sz| {
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(sz)
        });
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if let Some(ref mut sg_info) = subgroup_size_info {
            stage = stage.push_next(sg_info);
        }
        let info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(key.pipeline_layout)];
        // SAFETY: `module` and `key.pipeline_layout` are live.
        let pipeline = unsafe {
            device
                .device()
                .create_compute_pipelines(device.pipeline_cache_handle(), &info, None)
        }
        .map_err(|(_, e)| VulkanError::Vk(e))
        .step_ctx(|| {
            format!(
                "create cached compute pipeline (program_id={})",
                key.program_id
            )
        })?[0];

        self.compute.insert(key, pipeline);
        device.record_pipeline_compiled();
        Ok(pipeline)
    }

    /// Evict all cached graphics and compute pipelines referencing `program_id`
    /// (called from `VulkanProgram::drop`), returning them for deferred destruction.
    pub fn evict_program(&mut self, program_id: u64) -> Vec<DeferredResource> {
        let _write = self.lto_guard.write();
        self.evicted_programs.lock().insert(program_id);
        let mut retired = std::mem::take(&mut self.retired_replaced);
        {
            let mut ready = self.ready_lto.lock();
            ready.retain(|(k, pipe)| {
                if k.program_id == program_id {
                    retired.push(DeferredResource::Pipeline(*pipe));
                    false
                } else {
                    true
                }
            });
        }
        self.lto_submitted.retain(|k| k.program_id != program_id);
        self.graphics.retain(|k, &mut pipe| {
            if k.program_id == program_id {
                retired.push(DeferredResource::Pipeline(pipe));
                false
            } else {
                true
            }
        });
        self.gpl_pre_rast.retain(|k, &mut pipe| {
            if k.program_id == program_id {
                retired.push(DeferredResource::Pipeline(pipe));
                false
            } else {
                true
            }
        });
        self.gpl_frag_shader.retain(|k, &mut pipe| {
            if k.program_id == program_id {
                retired.push(DeferredResource::Pipeline(pipe));
                false
            } else {
                true
            }
        });
        self.compute.retain(|k, &mut pipe| {
            if k.program_id == program_id {
                retired.push(DeferredResource::Pipeline(pipe));
                false
            } else {
                true
            }
        });
        retired
    }

    /// Number of cached graphics pipelines (diagnostics/tests).
    #[must_use]
    pub fn graphics_count(&self) -> usize {
        self.graphics.len()
    }

    /// Number of cached compute pipelines (diagnostics/tests).
    #[must_use]
    pub fn compute_count(&self) -> usize {
        self.compute.len()
    }

    /// Destroy all cached pipelines (device must be idle).
    pub fn destroy(&mut self, device: &VulkanDevice) {
        self.destroyed.store(true, Ordering::Release);
        let _write = self.lto_guard.write();
        let dev = device.device();
        for (_, pipe) in self.ready_lto.lock().drain(..) {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_pipeline(pipe, None) };
        }
        for res in self.retired_replaced.drain(..) {
            if let DeferredResource::Pipeline(pipe) = res {
                // SAFETY: device is idle during teardown.
                unsafe { dev.destroy_pipeline(pipe, None) };
            }
        }
        for (_, pipe) in self.graphics.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_pipeline(pipe, None) };
        }
        for (_, pipe) in self.compute.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_pipeline(pipe, None) };
        }
        for (_, pipe) in self.gpl_vertex_input.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_pipeline(pipe, None) };
        }
        for (_, pipe) in self.gpl_pre_rast.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_pipeline(pipe, None) };
        }
        for (_, pipe) in self.gpl_frag_shader.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_pipeline(pipe, None) };
        }
        for (_, pipe) in self.gpl_frag_output.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_pipeline(pipe, None) };
        }
    }
}

/// Convert a GAL [`ShaderStage`] to its Vulkan stage flag.
#[must_use]
pub const fn shader_stage_to_vk(stage: ShaderStage) -> vk::ShaderStageFlags {
    match stage {
        ShaderStage::Compute => vk::ShaderStageFlags::COMPUTE,
        ShaderStage::Vertex => vk::ShaderStageFlags::VERTEX,
        ShaderStage::TessellationControl => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        ShaderStage::TessellationEvaluation => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        ShaderStage::Geometry => vk::ShaderStageFlags::GEOMETRY,
        ShaderStage::Fragment => vk::ShaderStageFlags::FRAGMENT,
    }
}

/// Convert a GAL [`ResourceType`] to its Vulkan [`vk::DescriptorType`].
#[must_use]
pub const fn resource_type_to_vk(ty: ResourceType) -> vk::DescriptorType {
    match ty {
        ResourceType::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
        ResourceType::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        ResourceType::Texture => vk::DescriptorType::SAMPLED_IMAGE,
        ResourceType::Sampler => vk::DescriptorType::SAMPLER,
        ResourceType::TextureAndSampler => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        ResourceType::Image => vk::DescriptorType::STORAGE_IMAGE,
        ResourceType::BufferTexture => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        ResourceType::BufferImage => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    }
}

/// Convert GAL [`ResourceStages`] bitflags to Vulkan [`vk::ShaderStageFlags`].
#[must_use]
pub const fn resource_stages_to_vk(stages: ResourceStages) -> vk::ShaderStageFlags {
    let mut out = 0u32;
    if stages.contains(ResourceStages::COMPUTE) {
        out |= vk::ShaderStageFlags::COMPUTE.as_raw();
    }
    if stages.contains(ResourceStages::VERTEX) {
        out |= vk::ShaderStageFlags::VERTEX.as_raw();
    }
    if stages.contains(ResourceStages::TESSELLATION_CONTROL) {
        out |= vk::ShaderStageFlags::TESSELLATION_CONTROL.as_raw();
    }
    if stages.contains(ResourceStages::TESSELLATION_EVALUATION) {
        out |= vk::ShaderStageFlags::TESSELLATION_EVALUATION.as_raw();
    }
    if stages.contains(ResourceStages::GEOMETRY) {
        out |= vk::ShaderStageFlags::GEOMETRY.as_raw();
    }
    if stages.contains(ResourceStages::FRAGMENT) {
        out |= vk::ShaderStageFlags::FRAGMENT.as_raw();
    }
    if out == 0 {
        out = vk::ShaderStageFlags::ALL.as_raw();
    }
    vk::ShaderStageFlags::from_raw(out)
}

/// Build the rasterizer & depth-stencil portion of a [`GraphicsPipelineKey`].
#[must_use]
#[allow(clippy::too_many_arguments)]
pub(crate) const fn make_graphics_pipeline_key(
    program_id: u64,
    pipeline_layout: vk::PipelineLayout,
    render_pass_key: RenderPassKey,
    topology: vk::PrimitiveTopology,
    primitive_restart: bool,
    patch_control_points: u32,
    vertex_bindings: Vec<VertexBindingKey>,
    vertex_attribs: Vec<VertexAttribKey>,
    rasterizer: &RasterizerState,
    depth_stencil: &DepthStencilState,
    logic_op_enable: bool,
    logic_op: vk::LogicOp,
    alpha_to_coverage_enable: bool,
    alpha_to_one_enable: bool,
    color_blends: [ColorBlendAttachmentKey; MAX_COLOR_ATTACHMENTS],
    viewport_count: u32,
) -> GraphicsPipelineKey {
    GraphicsPipelineKey {
        program_id,
        pipeline_layout,
        render_pass_key,
        topology_raw: topology.as_raw(),
        primitive_restart,
        patch_control_points,
        vertex_bindings,
        vertex_attribs,
        polygon_mode_raw: rasterizer.polygon_mode.as_raw(),
        cull_mode_raw: rasterizer.cull_mode.as_raw(),
        front_face_raw: rasterizer.front_face.as_raw(),
        rasterizer_discard: rasterizer.discard,
        depth_clamp: rasterizer.depth_clamp,
        depth_bias_enable: rasterizer.depth_bias.is_some(),
        line_width_bits: rasterizer.line_width.to_bits(),
        negative_one_to_one: rasterizer.negative_one_to_one,
        depth_test: depth_stencil.depth_test,
        depth_write: depth_stencil.depth_write,
        depth_compare_raw: depth_stencil.depth_compare.as_raw(),
        stencil_test: depth_stencil.stencil_test,
        stencil_front: StencilOpKey::from_vk(depth_stencil.stencil_front),
        stencil_back: StencilOpKey::from_vk(depth_stencil.stencil_back),
        logic_op_enable,
        logic_op_raw: logic_op.as_raw(),
        alpha_to_coverage_enable,
        alpha_to_one_enable,
        color_blends,
        viewport_count,
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use ash::vk;
    use ryujinx_graphics_gal::ShaderStage;

    use super::{
        ColorBlendAttachmentKey, GraphicsPipelineCreateInputs, PipelineLayoutKey,
        make_graphics_pipeline_key,
    };
    use crate::device::{BlendState, DepthStencilState, RasterizerState, VulkanDevice};
    use crate::render_pass::{MAX_COLOR_ATTACHMENTS, RenderPassKey};
    use crate::shaders::{FXAA_VERT_SPV, PRESENT_BLIT_FRAG_SPV};

    #[test]
    fn gpl_fast_link_reuses_shader_libraries_and_swaps_async_lto() {
        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        let vert = device.create_shader_module(FXAA_VERT_SPV).unwrap();
        let frag = device.create_shader_module(PRESENT_BLIT_FRAG_SPV).unwrap();
        let layout_entry = device
            .layout_cache()
            .get_or_create(
                device.device(),
                PipelineLayoutKey { sets: vec![vec![]] },
                false,
                false,
            )
            .unwrap();
        let mut color_formats = [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS];
        color_formats[0] = vk::Format::R8G8B8A8_UNORM;
        let rp_key = RenderPassKey {
            color_formats,
            color_count: 1,
            depth_stencil_format: vk::Format::UNDEFINED,
            samples: vk::SampleCountFlags::TYPE_1,
        };
        let rp = device
            .rp_cache()
            .get_or_create_render_pass(device.device(), rp_key)
            .unwrap();

        let blend_off =
            [ColorBlendAttachmentKey::from_blend(&BlendState::default()); MAX_COLOR_ATTACHMENTS];
        let mut blend_on = blend_off;
        blend_on[0].enable = true;
        let stages = [(ShaderStage::Vertex, vert), (ShaderStage::Fragment, frag)];
        let inputs = GraphicsPipelineCreateInputs {
            stages: &stages,
            render_pass: rp,
        };

        let key1 = make_graphics_pipeline_key(
            42,
            layout_entry.pipeline_layout,
            rp_key,
            vk::PrimitiveTopology::TRIANGLE_LIST,
            false,
            1,
            Vec::new(),
            Vec::new(),
            &RasterizerState::default(),
            &DepthStencilState::default(),
            false,
            vk::LogicOp::COPY,
            false,
            false,
            blend_off,
            1,
        );
        let key2 = make_graphics_pipeline_key(
            42,
            layout_entry.pipeline_layout,
            rp_key,
            vk::PrimitiveTopology::TRIANGLE_LIST,
            false,
            1,
            Vec::new(),
            Vec::new(),
            &RasterizerState::default(),
            &DepthStencilState::default(),
            false,
            vk::LogicOp::COPY,
            false,
            false,
            blend_on,
            1,
        );

        let p1 = device
            .pso_cache()
            .get_or_create_graphics(&device, key1.clone(), &inputs)
            .expect("pipeline 1");
        let p2 = device
            .pso_cache()
            .get_or_create_graphics(&device, key2, &inputs)
            .expect("pipeline 2");
        assert_ne!(p1, vk::Pipeline::null());
        assert_ne!(p2, vk::Pipeline::null());
        assert_ne!(p1, p2);

        if device.graphics_pipeline_library_supported() {
            let (vi, pre, fs, fo) = device.pso_cache().gpl_shader_library_counts();
            assert_eq!(vi, 1, "vertex input GPL library must be reused");
            assert_eq!(
                pre, 1,
                "pre-rasterization shader GPL library must be reused"
            );
            assert_eq!(fs, 1, "fragment shader GPL library must be reused");
            assert_eq!(
                fo, 2,
                "two blend states produce two fragment-output libraries"
            );
            let (compiled, _, gpl_links) = device.pipeline_stats();
            assert_eq!(compiled, 2);
            assert_eq!(gpl_links, 2);

            // Wait briefly for background LTO linking to finish and swap cleanly.
            let deadline = Instant::now() + Duration::from_secs(3);
            while device.pipeline_stats().1 > 0 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            let p1_after = device
                .pso_cache()
                .get_or_create_graphics(&device, key1, &inputs)
                .expect("pipeline 1 after LTO");
            assert_ne!(p1_after, vk::Pipeline::null());
        }

        let retired = device.pso_cache().evict_program(42);
        assert!(!retired.is_empty());
        for res in retired {
            device.recorder().defer_drop(&device, res, 0);
        }
        device.destroy_shader_module(vert);
        device.destroy_shader_module(frag);
    }
}
