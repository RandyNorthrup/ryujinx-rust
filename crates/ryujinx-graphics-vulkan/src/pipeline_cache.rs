//! Cached Vulkan `VkDescriptorSetLayout`, `VkPipelineLayout`, and graphics /
//! compute `VkPipeline` objects.
//!
//! Port of C# `Ryujinx.Graphics.Vulkan.PipelineLayoutCache` +
//! `PipelineState` / `PipelineUid` caching: pipelines enable all 7 Vulkan 1.0
//! dynamic states (`VIEWPORT`, `SCISSOR`, `DEPTH_BIAS`, `BLEND_CONSTANTS`,
//! `STENCIL_COMPARE_MASK`, `STENCIL_WRITE_MASK`, `STENCIL_REFERENCE`) so
//! changing dynamic parameters never causes a pipeline-cache miss.

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;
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

/// Application-level cache of compiled graphics and compute `VkPipeline`s,
/// backed by the device's `VkPipelineCache`.
#[derive(Default)]
pub struct PipelineCacheStore {
    graphics: HashMap<GraphicsPipelineKey, vk::Pipeline>,
    compute: HashMap<ComputePipelineKey, vk::Pipeline>,
}

impl PipelineCacheStore {
    /// Get or compile a graphics `VkPipeline` matching `key`.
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
        if let Some(&pipe) = self.graphics.get(&key) {
            return Ok(pipe);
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
        Ok(pipeline)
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
        Ok(pipeline)
    }

    /// Evict all cached graphics and compute pipelines referencing `program_id`
    /// (called from `VulkanProgram::drop`), returning them for deferred destruction.
    pub fn evict_program(&mut self, program_id: u64) -> Vec<DeferredResource> {
        let mut retired = Vec::new();
        self.graphics.retain(|k, &mut pipe| {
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
        let dev = device.device();
        for (_, pipe) in self.graphics.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_pipeline(pipe, None) };
        }
        for (_, pipe) in self.compute.drain() {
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
