// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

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
    /// Raw `VkImageViewType` declared in SPIR-V for image/sampler descriptors
    /// (defaults to `TYPE_2D`), used to pick the matching dummy view type for
    /// unbound slots (`VUID-vkCmdDraw-viewType-07752`).
    pub image_view_type_raw: i32,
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
            image_view_type_raw: vk::ImageViewType::TYPE_2D.as_raw(),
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

    /// The `vk::ImageViewType` declared in SPIR-V for this image descriptor.
    #[must_use]
    pub const fn image_view_type(self) -> vk::ImageViewType {
        vk::ImageViewType::from_raw(self.image_view_type_raw)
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
    ///
    /// Prefers `layout.set_usages` (the exact bindings statically referenced by
    /// the SPIR-V stages) over the full universal `layout.sets` superset so
    /// Set 0 stays within `maxPushDescriptors` (`VK_KHR_push_descriptor`) and
    /// unused descriptor slots/sets are never hashed, allocated, or written.
    #[must_use]
    pub fn from_resource_layout(layout: &ResourceLayout) -> Self {
        if !layout.set_usages.is_empty() {
            let mut sets = Vec::with_capacity(layout.set_usages.len());
            for (set_idx, set) in layout.set_usages.iter().enumerate() {
                let mut bindings: Vec<BindingSpec> = Vec::new();
                for usage in &set.usages {
                    let Ok(binding) = u32::try_from(usage.binding) else {
                        continue;
                    };
                    let count = u32::try_from(usage.array_length).unwrap_or(1).max(1);
                    let ty = resource_type_to_vk(usage.resource_type);
                    // Normalize Set 4+ bindless array stage masks to `ALL` so
                    // Vertex+Fragment, Fragment-only, and Compute shaders share
                    // identical `VkDescriptorSetLayout` handles and persistent sets.
                    let stages = if set_idx >= 4 {
                        vk::ShaderStageFlags::ALL
                    } else {
                        resource_stages_to_vk(usage.stages)
                    };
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
            return Self { sets };
        }
        let mut sets = Vec::with_capacity(layout.sets.len());
        for (set_idx, set) in layout.sets.iter().enumerate() {
            let mut bindings: Vec<BindingSpec> = Vec::new();
            for desc in &set.descriptors {
                let Ok(binding) = u32::try_from(desc.binding) else {
                    continue;
                };
                let count = u32::try_from(desc.count).unwrap_or(1).max(1);
                let ty = resource_type_to_vk(desc.resource_type);
                let stages = if set_idx >= 4 {
                    vk::ShaderStageFlags::ALL
                } else {
                    resource_stages_to_vk(desc.stages)
                };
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

/// Bindings a program can access, as bitmasks over binding indices.
///
/// The frontend leaves bindings from earlier programs in place, so consulting
/// these keeps stale buffers out of per-draw resolution, hazard marking, and
/// mirror-conflict checks. Bindings past the mask width count as used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutUsage {
    /// Uniform-buffer bindings.
    pub uniform_buffers: u128,
    /// Storage-buffer bindings.
    pub storage_buffers: u128,
    /// Uniform and storage texel-buffer bindings.
    pub texel_buffers: u128,
    /// Non-empty descriptor sets, by set index.
    pub sets: u64,
    /// Whether any storage image or storage texel buffer is declared.
    pub storage_images: bool,
}

impl LayoutUsage {
    /// Usage of a program without layout information: anything may be accessed.
    pub const ANY: Self = Self {
        uniform_buffers: u128::MAX,
        storage_buffers: u128::MAX,
        texel_buffers: u128::MAX,
        sets: u64::MAX,
        storage_images: true,
    };

    /// Whether `binding` is set in `mask`.
    #[inline]
    #[must_use]
    pub const fn has_binding(mask: u128, binding: u32) -> bool {
        binding >= u128::BITS || mask & (1u128 << binding) != 0
    }

    /// Whether descriptor set `set` is declared.
    #[inline]
    #[must_use]
    pub const fn has_set(&self, set: u32) -> bool {
        set >= u64::BITS || self.sets & (1u64 << set) != 0
    }

    /// Collect the usage declared by `key`.
    fn from_key(key: &PipelineLayoutKey) -> Self {
        let mut usage = Self {
            uniform_buffers: 0,
            storage_buffers: 0,
            texel_buffers: 0,
            sets: 0,
            storage_images: false,
        };
        for (set, specs) in key.sets.iter().enumerate() {
            if !specs.is_empty() && set < 64 {
                usage.sets |= 1u64 << set;
            }
            for spec in specs {
                let ty = spec.descriptor_type();
                usage.storage_images |= matches!(
                    ty,
                    vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::STORAGE_TEXEL_BUFFER
                );
                let mask = match ty {
                    vk::DescriptorType::UNIFORM_BUFFER => &mut usage.uniform_buffers,
                    vk::DescriptorType::STORAGE_BUFFER => &mut usage.storage_buffers,
                    vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                    | vk::DescriptorType::STORAGE_TEXEL_BUFFER => &mut usage.texel_buffers,
                    _ => continue,
                };
                let end = spec
                    .binding
                    .saturating_add(spec.count.max(1))
                    .min(u128::BITS);
                for binding in spec.binding..end {
                    *mask |= 1u128 << binding;
                }
            }
        }
        usage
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
    /// Whether each set layout uses `VARIABLE_DESCRIPTOR_COUNT` on its single
    /// large bindless array binding (so allocation chains
    /// `VkDescriptorSetVariableDescriptorCountAllocateInfo` with the active
    /// high-water slot count rather than reserving the full upper bound).
    pub set_variable_count: Vec<bool>,
    /// Whether set 0 was created with `VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR`
    /// so `vkCmdPushDescriptorSetKHR` replaces per-draw pool allocations.
    pub set0_is_push_descriptor: bool,
    /// Which bindings the shaders behind this layout can actually access.
    pub usage: LayoutUsage,
    /// The combined Vulkan pipeline layout.
    pub pipeline_layout: vk::PipelineLayout,
}

/// Per-stage/per-set non-`UPDATE_AFTER_BIND` descriptor ceilings.
///
/// Derived from `VkPhysicalDeviceLimits` and capped to standard pool friendly
/// bounds for inline sets `0..=3` so inline descriptor arrays stay eligible for
/// persistent pools.
#[derive(Clone, Copy, Debug)]
pub struct NonUabDescriptorLimits {
    /// Max non-UAB samplers per set/stage.
    pub samplers: u32,
    /// Max non-UAB sampled images / texel buffers per set/stage.
    pub sampled_images: u32,
    /// Max non-UAB storage images / storage texel buffers per set/stage.
    pub storage_images: u32,
    /// Max non-UAB uniform buffers per set/stage.
    pub ubos: u32,
    /// Max non-UAB storage buffers per set/stage.
    pub ssbos: u32,
}

impl NonUabDescriptorLimits {
    /// Conservative Vulkan 1.0 baseline limits (used for Set 4+ bindless arrays
    /// so large arrays still receive `UPDATE_AFTER_BIND` + `VARIABLE_DESCRIPTOR_COUNT`).
    pub const CONSERVATIVE: Self = Self {
        samplers: 16,
        sampled_images: 16,
        storage_images: 8,
        ubos: 12,
        ssbos: 8,
    };

    /// Derive inline non-UAB limits from `VkPhysicalDeviceLimits`, bounded to
    /// `256` descriptors per type so standard descriptor pools stay compact.
    #[must_use]
    pub fn from_vk_limits(limits: &vk::PhysicalDeviceLimits) -> Self {
        const INLINE_CAP: u32 = 256;
        Self {
            samplers: limits
                .max_per_stage_descriptor_samplers
                .min(limits.max_descriptor_set_samplers)
                .clamp(16, INLINE_CAP),
            sampled_images: limits
                .max_per_stage_descriptor_sampled_images
                .min(limits.max_descriptor_set_sampled_images)
                .clamp(16, INLINE_CAP),
            storage_images: limits
                .max_per_stage_descriptor_storage_images
                .min(limits.max_descriptor_set_storage_images)
                .clamp(8, INLINE_CAP),
            ubos: limits
                .max_per_stage_descriptor_uniform_buffers
                .min(limits.max_descriptor_set_uniform_buffers)
                .clamp(12, INLINE_CAP),
            ssbos: limits
                .max_per_stage_descriptor_storage_buffers
                .min(limits.max_descriptor_set_storage_buffers)
                .clamp(8, INLINE_CAP),
        }
    }
}

/// Cache of `VkDescriptorSetLayout` and `VkPipelineLayout` objects.
#[derive(Default)]
pub struct PipelineLayoutCache {
    set_layouts: HashMap<(bool, bool, bool, Vec<BindingSpec>), vk::DescriptorSetLayout>,
    pipeline_layouts: HashMap<PipelineLayoutKey, Arc<PipelineLayoutEntry>>,
}

/// Returns `true` if `bindings` exceed `limits`, so the layout must use an
/// `UPDATE_AFTER_BIND` descriptor pool. Small arrays stay in regular pools to
/// preserve the finite device-global `maxUpdateAfterBindDescriptorsInAllPools`
/// heap (1M on Intel) and keep inline sets eligible for cross-frame caching.
fn bindings_exceed_non_uab_limits(
    bindings: &[BindingSpec],
    limits: NonUabDescriptorLimits,
) -> bool {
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
    samplers > limits.samplers
        || sampled_images > limits.sampled_images
        || storage_images > limits.storage_images
        || ubos > limits.ubos
        || ssbos > limits.ssbos
}

impl PipelineLayoutCache {
    /// Get or create a [`PipelineLayoutEntry`] for `key`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if layout creation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_create(
        &mut self,
        device: &ash::Device,
        key: PipelineLayoutKey,
        update_after_bind_supported: bool,
        partially_bound_supported: bool,
        variable_count_supported: bool,
        max_push_descriptors: u32,
        inline_non_uab_limits: NonUabDescriptorLimits,
    ) -> Result<Arc<PipelineLayoutEntry>, VulkanError> {
        if let Some(entry) = self.pipeline_layouts.get(&key) {
            return Ok(Arc::clone(entry));
        }

        let mut set_layouts = Vec::with_capacity(key.sets.len());
        let mut set_update_after_bind = Vec::with_capacity(key.sets.len());
        let mut set_variable_count = Vec::with_capacity(key.sets.len());
        let mut set0_is_push_descriptor = false;
        for (set_idx, bindings) in key.sets.iter().enumerate() {
            let has_array = bindings.iter().any(|b| b.count > 1);
            let non_uab_limits = if set_idx < 4 {
                inline_non_uab_limits
            } else {
                NonUabDescriptorLimits::CONSERVATIVE
            };
            let use_uab = update_after_bind_supported
                && has_array
                && bindings_exceed_non_uab_limits(bindings, non_uab_limits);
            let use_var = set_idx >= 4
                && use_uab
                && variable_count_supported
                && bindings.len() == 1
                && bindings[0].count > 8192
                && matches!(
                    bindings[0].descriptor_type(),
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                        | vk::DescriptorType::SAMPLED_IMAGE
                        | vk::DescriptorType::SAMPLER
                        | vk::DescriptorType::STORAGE_IMAGE
                        | vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                        | vk::DescriptorType::STORAGE_TEXEL_BUFFER
                );
            let total_descs: u32 = bindings
                .iter()
                .map(|b| b.count.max(1))
                .fold(0u32, u32::saturating_add);
            let use_push = set_idx == 0
                && max_push_descriptors > 0
                && !bindings.is_empty()
                && !has_array
                && !use_uab
                && total_descs <= max_push_descriptors;
            if use_push {
                set0_is_push_descriptor = true;
            }
            set_update_after_bind.push(use_uab);
            set_variable_count.push(use_var);
            let cache_key = (use_push, use_uab, use_var, bindings.clone());
            let dsl = if let Some(&existing) = self.set_layouts.get(&cache_key) {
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
                let need_binding_flags =
                    !use_push && (use_uab || use_var || (has_array && partially_bound_supported));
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
                                if use_var {
                                    f |= vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT;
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
                if use_push {
                    dsl_info =
                        dsl_info.flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR);
                } else if use_uab {
                    dsl_info =
                        dsl_info.flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL);
                }
                if need_binding_flags {
                    dsl_info = dsl_info.push_next(&mut flags_info);
                }
                // SAFETY: valid create info; destroyed in `PipelineLayoutCache::destroy`.
                let created = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }?;
                self.set_layouts.insert(cache_key, created);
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
            set_variable_count,
            set0_is_push_descriptor,
            usage: LayoutUsage::from_key(&key),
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
    /// Instance divisor (`1` for standard per-instance / per-vertex; `>= 2` via `VK_EXT_vertex_attribute_divisor`).
    pub divisor: u32,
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
    /// The state of an attachment that blending cannot affect: blending off with
    /// default factors, keeping only `write_mask`.
    #[must_use]
    const fn without_blending(write_mask: u32) -> Self {
        Self {
            enable: false,
            src_color: vk::BlendFactor::ONE.as_raw(),
            dst_color: vk::BlendFactor::ZERO.as_raw(),
            color_op: vk::BlendOp::ADD.as_raw(),
            src_alpha: vk::BlendFactor::ONE.as_raw(),
            dst_alpha: vk::BlendFactor::ZERO.as_raw(),
            alpha_op: vk::BlendOp::ADD.as_raw(),
            write_mask,
        }
    }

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

/// Collapses a Vulkan topology to its canonical topology class for
/// `VK_EXT_extended_dynamic_state` (`VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY`).
/// Adjacency topologies stay in their own class so geometry shaders stay VUID-clean.
#[must_use]
const fn canonical_topology_class_raw(topology_raw: i32) -> i32 {
    match vk::PrimitiveTopology::from_raw(topology_raw) {
        vk::PrimitiveTopology::POINT_LIST => vk::PrimitiveTopology::POINT_LIST.as_raw(),
        vk::PrimitiveTopology::LINE_LIST | vk::PrimitiveTopology::LINE_STRIP => {
            vk::PrimitiveTopology::LINE_LIST.as_raw()
        }
        vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY
        | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY => {
            vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY.as_raw()
        }
        vk::PrimitiveTopology::TRIANGLE_LIST
        | vk::PrimitiveTopology::TRIANGLE_STRIP
        | vk::PrimitiveTopology::TRIANGLE_FAN => vk::PrimitiveTopology::TRIANGLE_LIST.as_raw(),
        vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY
        | vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY => {
            vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY.as_raw()
        }
        vk::PrimitiveTopology::PATCH_LIST => vk::PrimitiveTopology::PATCH_LIST.as_raw(),
        other => other.as_raw(),
    }
}

impl GraphicsPipelineKey {
    /// Normalizes pipeline key fields that are supplied dynamically via
    /// `VK_EXT_extended_dynamic_state` (EDS1) and `VK_EXT_extended_dynamic_state2`
    /// (EDS2), eliminating 5x-10x redundant PSO & GPL shader library compilations.
    pub const fn canonicalize_for_eds(&mut self, eds1: bool, eds2: bool) {
        if eds1 {
            self.topology_raw = canonical_topology_class_raw(self.topology_raw);
            self.cull_mode_raw = vk::CullModeFlags::NONE.as_raw();
            self.front_face_raw = vk::FrontFace::COUNTER_CLOCKWISE.as_raw();
            self.depth_test = false;
            self.depth_write = false;
            self.depth_compare_raw = vk::CompareOp::ALWAYS.as_raw();
            self.stencil_test = false;
            let zero_stencil = StencilOpKey {
                fail_op: vk::StencilOp::KEEP.as_raw(),
                pass_op: vk::StencilOp::KEEP.as_raw(),
                depth_fail_op: vk::StencilOp::KEEP.as_raw(),
                compare_op: vk::CompareOp::ALWAYS.as_raw(),
            };
            self.stencil_front = zero_stencil;
            self.stencil_back = zero_stencil;
        }
        if eds2 {
            self.primitive_restart = false;
            self.depth_bias_enable = false;
        }
    }

    /// Resets state that the compiled pipeline cannot observe to fixed values.
    ///
    /// The guest leaves stale blend factors, logic ops, patch sizes, and line
    /// widths behind while the feature using them is off. Keying on them compiles
    /// (and fast-links) identical pipelines over and over.
    fn canonicalize_inert_state(
        &mut self,
        stages: &[(ShaderStage, vk::ShaderModule)],
        independent_blend: bool,
    ) {
        let topology = vk::PrimitiveTopology::from_raw(self.topology_raw);
        if topology != vk::PrimitiveTopology::PATCH_LIST {
            self.patch_control_points = 0;
        }
        if !self.logic_op_enable {
            self.logic_op_raw = vk::LogicOp::COPY.as_raw();
        }
        let color_count = usize::from(self.render_pass_key.color_count);
        for (i, blend) in self.color_blends.iter_mut().enumerate() {
            let bound = i < color_count
                && self.render_pass_key.color_formats.get(i).copied()
                    != Some(vk::Format::UNDEFINED);
            if !bound {
                // Without `independentBlend` slot 0 supplies every attachment's
                // state, so it stays meaningful even when nothing is bound there.
                if independent_blend || i > 0 {
                    *blend = ColorBlendAttachmentKey::without_blending(0);
                }
            } else if !blend.enable || blend.write_mask == 0 {
                *blend = ColorBlendAttachmentKey::without_blending(blend.write_mask);
            }
        }
        // Filled triangles and points ignore line width; a geometry or
        // tessellation stage could still turn them into lines.
        let may_emit_lines = stages.iter().any(|&(stage, _)| {
            matches!(
                stage,
                ShaderStage::Geometry
                    | ShaderStage::TessellationControl
                    | ShaderStage::TessellationEvaluation
            )
        });
        let filled_class = matches!(
            topology,
            vk::PrimitiveTopology::POINT_LIST
                | vk::PrimitiveTopology::TRIANGLE_LIST
                | vk::PrimitiveTopology::TRIANGLE_STRIP
                | vk::PrimitiveTopology::TRIANGLE_FAN
        );
        if filled_class
            && !may_emit_lines
            && self.polygon_mode_raw == vk::PolygonMode::FILL.as_raw()
        {
            self.line_width_bits = 1.0f32.to_bits();
        }
    }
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
#[allow(clippy::struct_excessive_bools)]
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
#[allow(clippy::struct_excessive_bools)]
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
    /// Graphics pipeline keys that failed compilation on the host driver, cached
    /// so subsequent draws skip immediately instead of triggering repeated
    /// driver compilation stalls.
    failed_graphics: HashSet<GraphicsPipelineKey>,
    compute: HashMap<ComputePipelineKey, vk::Pipeline>,
    gpl_vertex_input: HashMap<GplVertexInputKey, vk::Pipeline>,
    gpl_pre_rast: HashMap<GplPreRastKey, vk::Pipeline>,
    gpl_frag_shader: HashMap<GplFragShaderKey, vk::Pipeline>,
    gpl_frag_output: HashMap<GplFragOutputKey, vk::Pipeline>,
    /// Set after a background worker queued into any of the `ready_*` lists, so
    /// lookups only lock those while something is waiting in them.
    async_ready: Arc<AtomicBool>,
    /// Background-optimized LTO pipelines ready to swap into `graphics`.
    ready_lto: Arc<Mutex<Vec<(GraphicsPipelineKey, vk::Pipeline)>>>,
    /// Keys that already have an async background LTO job submitted.
    lto_submitted: HashSet<GraphicsPipelineKey>,
    /// Background-compiled GPL pre-rasterization shader libraries (used when
    /// `skip_draw_while_compiling` is enabled).
    ready_pre_rast: Arc<Mutex<Vec<(GplPreRastKey, vk::Pipeline)>>>,
    pre_rast_submitted: HashSet<GplPreRastKey>,
    failed_pre_rast: Arc<Mutex<HashSet<GplPreRastKey>>>,
    /// Background-compiled GPL fragment shader libraries (used when
    /// `skip_draw_while_compiling` is enabled).
    ready_frag_shader: Arc<Mutex<Vec<(GplFragShaderKey, vk::Pipeline)>>>,
    frag_shader_submitted: HashSet<GplFragShaderKey>,
    failed_frag_shader: Arc<Mutex<HashSet<GplFragShaderKey>>>,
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
            failed_graphics: HashSet::new(),
            compute: HashMap::new(),
            gpl_vertex_input: HashMap::new(),
            gpl_pre_rast: HashMap::new(),
            gpl_frag_shader: HashMap::new(),
            gpl_frag_output: HashMap::new(),
            async_ready: Arc::new(AtomicBool::new(false)),
            ready_lto: Arc::new(Mutex::new(Vec::new())),
            lto_submitted: HashSet::new(),
            ready_pre_rast: Arc::new(Mutex::new(Vec::new())),
            pre_rast_submitted: HashSet::new(),
            failed_pre_rast: Arc::new(Mutex::new(HashSet::new())),
            ready_frag_shader: Arc::new(Mutex::new(Vec::new())),
            frag_shader_submitted: HashSet::new(),
            failed_frag_shader: Arc::new(Mutex::new(HashSet::new())),
            retired_replaced: Vec::new(),
            lto_guard: Arc::new(RwLock::new(())),
            evicted_programs: Arc::new(Mutex::new(HashSet::new())),
            destroyed: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl PipelineCacheStore {
    /// Swaps any background-completed LTO pipelines and async GPL shader
    /// libraries into the live caches, queuing superseded pipelines for drop.
    fn absorb_ready_lto(&mut self) {
        // Cleared before draining: a worker queueing during the drain sets the flag
        // again and is picked up by the next lookup.
        if !self.async_ready.load(Ordering::Acquire)
            || !self.async_ready.swap(false, Ordering::AcqRel)
        {
            return;
        }
        {
            let mut ready_pre = self.ready_pre_rast.lock();
            for (key, lib) in ready_pre.drain(..) {
                self.pre_rast_submitted.remove(&key);
                if let Some(old) = self.gpl_pre_rast.insert(key, lib) {
                    self.retired_replaced.push(DeferredResource::Pipeline(old));
                }
            }
        }
        {
            let mut ready_fs = self.ready_frag_shader.lock();
            for (key, lib) in ready_fs.drain(..) {
                self.frag_shader_submitted.remove(&key);
                if let Some(old) = self.gpl_frag_shader.insert(key, lib) {
                    self.retired_replaced.push(DeferredResource::Pipeline(old));
                }
            }
        }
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

    /// Get or compile a graphics `VkPipeline` matching `key`, returning
    /// `Ok(None)` when `device.skip_draw_while_compiling()` is enabled and a
    /// brand-new GPL shader library was queued onto the background worker pool.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if `vkCreateGraphicsPipelines` fails.
    pub fn get_or_create_graphics_optional(
        &mut self,
        device: &VulkanDevice,
        mut key: GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
    ) -> Result<Option<vk::Pipeline>, VulkanError> {
        let eds1 = device.extended_dynamic_state_supported();
        let eds2 = device.extended_dynamic_state2_supported();
        key.canonicalize_for_eds(eds1, eds2);
        key.canonicalize_inert_state(inputs.stages, device.independent_blend_supported());
        self.absorb_ready_lto();
        if let Some(&pipe) = self.graphics.get(&key) {
            return Ok(Some(pipe));
        }
        if self.failed_graphics.contains(&key) {
            return Ok(None);
        }

        let prof_t0 =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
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
            match self.try_create_graphics_gpl(device, &key, inputs, eds1, eds2) {
                Ok(Some(pipe)) => {
                    if let Some(t0) = prof_t0 {
                        ryujinx_common::performance_counter::perf_prof::record_vk_pso_compile(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                        );
                    }
                    self.graphics.insert(key, pipe);
                    return Ok(Some(pipe));
                }
                Ok(None) => return Ok(None),
                Err(e) => {
                    tracing::debug!(
                        "GPL graphics pipeline creation failed (program_id={}): {e}; falling back to monolithic",
                        key.program_id
                    );
                }
            }
        }

        let res = self
            .create_graphics_monolithic(device, key.clone(), inputs, eds1, eds2)
            .map(Some);
        if res.is_err() {
            self.failed_graphics.insert(key);
        }
        if let Some(t0) = prof_t0 {
            ryujinx_common::performance_counter::perf_prof::record_vk_pso_compile(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        res
    }

    /// Get or compile a graphics `VkPipeline` matching `key` synchronously
    /// (ignoring `skip_draw_while_compiling`; used by tests and fallback paths).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if `vkCreateGraphicsPipelines` fails.
    pub fn get_or_create_graphics(
        &mut self,
        device: &VulkanDevice,
        mut key: GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
    ) -> Result<vk::Pipeline, VulkanError> {
        let eds1 = device.extended_dynamic_state_supported();
        let eds2 = device.extended_dynamic_state2_supported();
        key.canonicalize_for_eds(eds1, eds2);
        key.canonicalize_inert_state(inputs.stages, device.independent_blend_supported());
        self.absorb_ready_lto();
        if let Some(&pipe) = self.graphics.get(&key) {
            return Ok(pipe);
        }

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
            if let Ok(Some(pipe)) =
                self.try_create_graphics_gpl_sync(device, &key, inputs, eds1, eds2)
            {
                self.graphics.insert(key, pipe);
                return Ok(pipe);
            }
        }

        self.create_graphics_monolithic(device, key, inputs, eds1, eds2)
    }

    #[allow(clippy::too_many_lines)]
    fn create_graphics_monolithic(
        &mut self,
        device: &VulkanDevice,
        key: GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
        eds1: bool,
        eds2: bool,
    ) -> Result<vk::Pipeline, VulkanError> {
        let topology = vk::PrimitiveTopology::from_raw(key.topology_raw);
        let is_patch_list = topology == vk::PrimitiveTopology::PATCH_LIST;
        let has_tcs = inputs
            .stages
            .iter()
            .any(|&(s, _)| s == ShaderStage::TessellationControl);
        let has_eval_stage = inputs
            .stages
            .iter()
            .any(|&(s, _)| s == ShaderStage::TessellationEvaluation);
        if has_eval_stage && (!is_patch_list || !has_tcs) {
            tracing::warn!(
                "stripping inactive/incomplete tessellation stages in monolithic PSO (program_id={}, topology={topology:?}, has_tcs={has_tcs}, pcp={})",
                key.program_id,
                key.patch_control_points,
            );
        }
        let allow_tess = is_patch_list && has_tcs;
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
                // NVIDIA Maxwell/Ampere bypasses tessellation stages on non-patch
                // topologies, and Vulkan requires both TCS+TES with PATCH_LIST.
                if !allow_tess
                    && matches!(
                        flag,
                        vk::ShaderStageFlags::TESSELLATION_CONTROL
                            | vk::ShaderStageFlags::TESSELLATION_EVALUATION
                    )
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
        let max_div = device.max_vertex_attrib_divisor().max(1);
        let divisors: Vec<vk::VertexInputBindingDivisorDescriptionEXT> =
            if device.vertex_attribute_divisor_supported() {
                key.vertex_bindings
                    .iter()
                    .filter(|b| {
                        b.input_rate_raw == vk::VertexInputRate::INSTANCE.as_raw()
                            && b.divisor != 1
                            && (b.divisor != 0 || device.vertex_attribute_zero_divisor_supported())
                    })
                    .map(|b| {
                        vk::VertexInputBindingDivisorDescriptionEXT::default()
                            .binding(b.binding)
                            .divisor(b.divisor.min(max_div))
                    })
                    .collect()
            } else {
                Vec::new()
            };
        let mut divisor_state = vk::PipelineVertexInputDivisorStateCreateInfoEXT::default()
            .vertex_binding_divisors(&divisors);
        let mut vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attribs);
        if !divisors.is_empty() {
            vertex_input = vertex_input.push_next(&mut divisor_state);
        }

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
        let dual_src_ok = device.dual_src_blend_supported();
        let mut blend_attachments = Vec::with_capacity(color_count);
        for i in 0..color_count {
            let mut att = if !device.independent_blend_supported() && i > 0 {
                key.color_blends[0].to_vk()
            } else {
                key.color_blends[i].to_vk()
            };
            // Prevent `VUID-VkPipelineColorBlendStateCreateInfo-pAttachments-00605`:
            // dual-source blend factors (`SRC1_*`) are illegal on attachment indices
            // `>= maxFragmentDualSrcAttachments` (1 on virtually all GPUs) or when
            // `dualSrcBlend` is unavailable, which previously caused subpixel font/UI
            // pipelines to fail compilation and permanently drop draws.
            if !dual_src_ok || i >= 1 {
                sanitize_dual_src_attachment(&mut att);
            }
            blend_attachments.push(att);
        }
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(key.logic_op_enable && device.logic_op_supported())
            .logic_op(vk::LogicOp::from_raw(key.logic_op_raw))
            .attachments(&blend_attachments);

        let mut dynamic_states = Vec::with_capacity(20);
        dynamic_states.extend_from_slice(&[
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::DEPTH_BIAS,
        ]);
        if eds1 {
            dynamic_states.extend_from_slice(&[
                vk::DynamicState::CULL_MODE,
                vk::DynamicState::FRONT_FACE,
                vk::DynamicState::PRIMITIVE_TOPOLOGY,
            ]);
        }
        if eds2 {
            dynamic_states.extend_from_slice(&[
                vk::DynamicState::DEPTH_BIAS_ENABLE,
                vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
            ]);
        }
        if !key.rasterizer_discard {
            dynamic_states.extend_from_slice(&[
                vk::DynamicState::BLEND_CONSTANTS,
                vk::DynamicState::STENCIL_COMPARE_MASK,
                vk::DynamicState::STENCIL_WRITE_MASK,
                vk::DynamicState::STENCIL_REFERENCE,
            ]);
            if eds1 {
                dynamic_states.extend_from_slice(&[
                    vk::DynamicState::DEPTH_TEST_ENABLE,
                    vk::DynamicState::DEPTH_WRITE_ENABLE,
                    vk::DynamicState::DEPTH_COMPARE_OP,
                    vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
                    vk::DynamicState::STENCIL_TEST_ENABLE,
                    vk::DynamicState::STENCIL_OP,
                ]);
            }
        }
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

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
        let has_tess = allow_tess
            && inputs.stages.iter().any(|&(s, _)| {
                matches!(
                    s,
                    ShaderStage::TessellationControl | ShaderStage::TessellationEvaluation
                )
            });
        if topology == vk::PrimitiveTopology::PATCH_LIST || has_tess {
            gp_info = gp_info.tessellation_state(&tess_state);
        }

        let infos = [gp_info];
        let _fg_pso = device.begin_foreground_pso_compile();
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
        if pipeline == vk::Pipeline::null() {
            return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
        }

        self.graphics.insert(key, pipeline);
        device.record_pipeline_compiled();
        Ok(pipeline)
    }

    /// Builds or reuses the 4 `VK_EXT_graphics_pipeline_library` parts, fast-links
    /// an executable pipeline immediately, and dispatches a background LTO link job
    /// on the device's `lto_pipeline_cache`. When `allow_skip_draw` is true
    /// and a shader library is not yet compiled, dispatches its compilation off the
    /// GPU thread and returns `Ok(None)`.
    fn try_create_graphics_gpl_sync(
        &mut self,
        device: &VulkanDevice,
        key: &GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
        eds1: bool,
        eds2: bool,
    ) -> Result<Option<vk::Pipeline>, VulkanError> {
        self.try_create_graphics_gpl_impl(device, key, inputs, eds1, eds2, false)
    }

    fn try_create_graphics_gpl(
        &mut self,
        device: &VulkanDevice,
        key: &GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
        eds1: bool,
        eds2: bool,
    ) -> Result<Option<vk::Pipeline>, VulkanError> {
        self.try_create_graphics_gpl_impl(
            device,
            key,
            inputs,
            eds1,
            eds2,
            device.skip_draw_while_compiling(),
        )
    }

    #[allow(clippy::too_many_lines)]
    fn try_create_graphics_gpl_impl(
        &mut self,
        device: &VulkanDevice,
        key: &GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
        eds1: bool,
        eds2: bool,
        allow_skip_draw: bool,
    ) -> Result<Option<vk::Pipeline>, VulkanError> {
        let dev = device.device();
        let cache = device.pipeline_cache_handle();
        // Pre-rasterization libraries always go here, whichever thread compiles them, so
        // a later miss finds everything the driver has compiled before.
        let lto_cache = device.lto_pipeline_cache_handle();
        // Pure GPL fast-link (`LIBRARY_KHR`) without `RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT`:
        // avoids retaining driver-internal LLVM/IGC IR across every shader library
        // and prevents multi-second background LTO CPU/lock stalls on scene transitions.
        let lib_flags = vk::PipelineCreateFlags::LIBRARY_KHR;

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
            let max_div = device.max_vertex_attrib_divisor().max(1);
            let divisors: Vec<vk::VertexInputBindingDivisorDescriptionEXT> = if device
                .vertex_attribute_divisor_supported()
            {
                key.vertex_bindings
                    .iter()
                    .filter(|b| {
                        b.input_rate_raw == vk::VertexInputRate::INSTANCE.as_raw()
                            && b.divisor != 1
                            && (b.divisor != 0 || device.vertex_attribute_zero_divisor_supported())
                    })
                    .map(|b| {
                        vk::VertexInputBindingDivisorDescriptionEXT::default()
                            .binding(b.binding)
                            .divisor(b.divisor.min(max_div))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut divisor_state = vk::PipelineVertexInputDivisorStateCreateInfoEXT::default()
                .vertex_binding_divisors(&divisors);
            let mut vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&bindings)
                .vertex_attribute_descriptions(&attribs);
            if !divisors.is_empty() {
                vertex_input = vertex_input.push_next(&mut divisor_state);
            }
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
            let mut vi_dyn = Vec::with_capacity(2);
            if eds1 {
                vi_dyn.push(vk::DynamicState::PRIMITIVE_TOPOLOGY);
            }
            if eds2 {
                vi_dyn.push(vk::DynamicState::PRIMITIVE_RESTART_ENABLE);
            }
            let vi_dynamic_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&vi_dyn);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
            let mut pipe_info = vk::GraphicsPipelineCreateInfo::default()
                .flags(lib_flags)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .push_next(&mut gpl_info);
            if !vi_dyn.is_empty() {
                pipe_info = pipe_info.dynamic_state(&vi_dynamic_state);
            }
            // SAFETY: valid GPL vertex-input library create info.
            let lib = unsafe { dev.create_graphics_pipelines(cache, &[pipe_info], None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];
            if lib == vk::Pipeline::null() {
                tracing::warn!(
                    "GPL vertex-input library returned VK_NULL_HANDLE (program_id={}); falling back to monolithic",
                    key.program_id
                );
                return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
            }
            self.gpl_vertex_input.insert(vi_key, lib);
            lib
        };

        // 2 & 3. Pre-Rasterization Shaders and Fragment Shader libraries.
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
        let mut pre_lib_opt = self.gpl_pre_rast.get(&pre_key).copied();
        let mut fs_lib_opt = self.gpl_frag_shader.get(&fs_key).copied();

        let has_tcs = inputs
            .stages
            .iter()
            .any(|&(s, _)| s == ShaderStage::TessellationControl);
        let has_eval_stage = inputs
            .stages
            .iter()
            .any(|&(s, _)| s == ShaderStage::TessellationEvaluation);
        if has_eval_stage && (!is_patch_list || !has_tcs) {
            tracing::warn!(
                "stripping inactive/incomplete tessellation stages in GPL PSO (program_id={}, topology={topology:?}, has_tcs={has_tcs}, pcp={})",
                key.program_id,
                key.patch_control_points,
            );
        }
        let allow_tess = is_patch_list && has_tcs;
        // Skip repeated synchronous GPL driver retries for libraries that already
        // failed non-OOM compilation; caller falls back cleanly to monolithic.
        if !allow_skip_draw
            && (self.failed_pre_rast.lock().contains(&pre_key)
                || self.failed_frag_shader.lock().contains(&fs_key))
        {
            return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
        }
        let is_oom = |err: &VulkanError| {
            matches!(
                err,
                VulkanError::Vk(
                    vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                )
            )
        };
        // Fast dual-stage parallel compile: when BOTH shader libraries miss in
        // synchronous mode, compile pre-rasterization on the dedicated normal-priority
        // sync worker (into `lto_cache`) while compiling fragment simultaneously
        // on `GPU.MainThread` (`cache`). Cuts cold/scene-transition PSO spikes ~2x.
        if !allow_skip_draw && pre_lib_opt.is_none() && fs_lib_opt.is_none() {
            let _fg_pso = device.begin_foreground_pso_compile();
            let pre_stages_owned: Vec<(vk::ShaderStageFlags, vk::ShaderModule)> = inputs
                .stages
                .iter()
                .filter_map(|&(stage, module)| {
                    let flag = shader_stage_to_vk(stage);
                    if flag == vk::ShaderStageFlags::COMPUTE
                        || flag == vk::ShaderStageFlags::FRAGMENT
                    {
                        return None;
                    }
                    if !allow_tess
                        && matches!(
                            flag,
                            vk::ShaderStageFlags::TESSELLATION_CONTROL
                                | vk::ShaderStageFlags::TESSELLATION_EVALUATION
                        )
                    {
                        return None;
                    }
                    Some((flag, module))
                })
                .collect();
            let fs_stages_owned: Vec<vk::ShaderModule> = inputs
                .stages
                .iter()
                .filter_map(|&(stage, module)| (stage == ShaderStage::Fragment).then_some(module))
                .collect();
            let depth_clip_ctrl = device.depth_clip_control_supported();
            let fill_non_solid = device.fill_mode_non_solid_supported();
            let depth_clamp_sup = device.depth_clamp_supported();
            let wide_lines_sup = device.wide_lines_supported();
            let alpha_to_one_sup = device.alpha_to_one_supported();
            let render_pass = inputs.render_pass;
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<vk::Pipeline, VulkanError>>(1);
            let bg_dev = dev.clone();
            let bg_pre_key = pre_key.clone();
            device.spawn_sync_gpl(Box::new(move || {
                let res = build_gpl_pre_rast_library(
                    &bg_dev,
                    lto_cache,
                    lib_flags,
                    &bg_pre_key,
                    &pre_stages_owned,
                    render_pass,
                    depth_clip_ctrl,
                    fill_non_solid,
                    depth_clamp_sup,
                    wide_lines_sup,
                    eds1,
                    eds2,
                );
                let _ = tx.send(res);
            }));
            let fs_res = build_gpl_frag_shader_library(
                dev,
                cache,
                lib_flags,
                &fs_key,
                &fs_stages_owned,
                render_pass,
                alpha_to_one_sup,
                eds1,
            );
            let pre_res = rx
                .recv()
                .unwrap_or(Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN)));
            match (pre_res, fs_res) {
                (Ok(pre_lib), Ok(fs_lib)) => {
                    self.gpl_pre_rast.insert(pre_key, pre_lib);
                    self.gpl_frag_shader.insert(fs_key, fs_lib);
                    pre_lib_opt = Some(pre_lib);
                    fs_lib_opt = Some(fs_lib);
                }
                (Ok(pre_lib), Err(e)) => {
                    self.gpl_pre_rast.insert(pre_key, pre_lib);
                    if !is_oom(&e) {
                        self.failed_frag_shader.lock().insert(fs_key);
                    }
                    return Err(e);
                }
                (Err(e), Ok(fs_lib)) => {
                    self.gpl_frag_shader.insert(fs_key, fs_lib);
                    if !is_oom(&e) {
                        self.failed_pre_rast.lock().insert(pre_key);
                    }
                    return Err(e);
                }
                (Err(e), Err(fe)) => {
                    if !is_oom(&e) {
                        self.failed_pre_rast.lock().insert(pre_key);
                    }
                    if !is_oom(&fe) {
                        self.failed_frag_shader.lock().insert(fs_key);
                    }
                    return Err(e);
                }
            }
        } else {
            if pre_lib_opt.is_none() {
                let pre_stages_owned: Vec<(vk::ShaderStageFlags, vk::ShaderModule)> = inputs
                    .stages
                    .iter()
                    .filter_map(|&(stage, module)| {
                        let flag = shader_stage_to_vk(stage);
                        if flag == vk::ShaderStageFlags::COMPUTE
                            || flag == vk::ShaderStageFlags::FRAGMENT
                        {
                            return None;
                        }
                        if !allow_tess
                            && matches!(
                                flag,
                                vk::ShaderStageFlags::TESSELLATION_CONTROL
                                    | vk::ShaderStageFlags::TESSELLATION_EVALUATION
                            )
                        {
                            return None;
                        }
                        Some((flag, module))
                    })
                    .collect();
                let depth_clip_ctrl = device.depth_clip_control_supported();
                let fill_non_solid = device.fill_mode_non_solid_supported();
                let depth_clamp_sup = device.depth_clamp_supported();
                let wide_lines_sup = device.wide_lines_supported();
                let render_pass = inputs.render_pass;
                if allow_skip_draw {
                    if self.failed_pre_rast.lock().contains(&pre_key) {
                        self.pre_rast_submitted.remove(&pre_key);
                        return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
                    }
                    if self.pre_rast_submitted.insert(pre_key.clone()) {
                        let bg_dev = dev.clone();
                        let bg_key = pre_key.clone();
                        let bg_ready = Arc::clone(&self.ready_pre_rast);
                        let bg_signal = Arc::clone(&self.async_ready);
                        let bg_failed = Arc::clone(&self.failed_pre_rast);
                        let bg_guard = Arc::clone(&self.lto_guard);
                        let bg_evicted = Arc::clone(&self.evicted_programs);
                        let bg_destroyed = Arc::clone(&self.destroyed);
                        let bg_prog_id = pre_key.program_id;
                        device.inc_compiling_pipelines();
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
                            if bg_destroyed.load(Ordering::Acquire)
                                || bg_evicted.lock().contains(&bg_prog_id)
                            {
                                return;
                            }
                            match build_gpl_pre_rast_library(
                                &bg_dev,
                                lto_cache,
                                lib_flags,
                                &bg_key,
                                &pre_stages_owned,
                                render_pass,
                                depth_clip_ctrl,
                                fill_non_solid,
                                depth_clamp_sup,
                                wide_lines_sup,
                                eds1,
                                eds2,
                            ) {
                                Ok(lib) => {
                                    bg_ready.lock().push((bg_key, lib));
                                    bg_signal.store(true, Ordering::Release);
                                }
                                Err(e) => {
                                    tracing::warn!(
                                        "background GPL pre-raster library failed (program_id={bg_prog_id}): {e}"
                                    );
                                    bg_failed.lock().insert(bg_key);
                                }
                            }
                        }));
                    }
                } else {
                    let _fg_pso = device.begin_foreground_pso_compile();
                    let lib = match build_gpl_pre_rast_library(
                        dev,
                        lto_cache,
                        lib_flags,
                        &pre_key,
                        &pre_stages_owned,
                        render_pass,
                        depth_clip_ctrl,
                        fill_non_solid,
                        depth_clamp_sup,
                        wide_lines_sup,
                        eds1,
                        eds2,
                    ) {
                        Ok(lib) => lib,
                        Err(e) => {
                            if !is_oom(&e) {
                                self.failed_pre_rast.lock().insert(pre_key);
                            }
                            return Err(e);
                        }
                    };
                    self.gpl_pre_rast.insert(pre_key, lib);
                    pre_lib_opt = Some(lib);
                }
            }

            if fs_lib_opt.is_none() {
                let fs_stages_owned: Vec<vk::ShaderModule> = inputs
                    .stages
                    .iter()
                    .filter_map(|&(stage, module)| {
                        (stage == ShaderStage::Fragment).then_some(module)
                    })
                    .collect();
                let alpha_to_one_sup = device.alpha_to_one_supported();
                let render_pass = inputs.render_pass;
                if allow_skip_draw {
                    if self.failed_frag_shader.lock().contains(&fs_key) {
                        self.frag_shader_submitted.remove(&fs_key);
                        return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
                    }
                    if self.frag_shader_submitted.insert(fs_key.clone()) {
                        let bg_dev = dev.clone();
                        let bg_key = fs_key.clone();
                        let bg_ready = Arc::clone(&self.ready_frag_shader);
                        let bg_signal = Arc::clone(&self.async_ready);
                        let bg_failed = Arc::clone(&self.failed_frag_shader);
                        let bg_guard = Arc::clone(&self.lto_guard);
                        let bg_evicted = Arc::clone(&self.evicted_programs);
                        let bg_destroyed = Arc::clone(&self.destroyed);
                        let bg_prog_id = fs_key.program_id;
                        device.inc_compiling_pipelines();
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
                            if bg_destroyed.load(Ordering::Acquire)
                                || bg_evicted.lock().contains(&bg_prog_id)
                            {
                                return;
                            }
                            match build_gpl_frag_shader_library(
                                &bg_dev,
                                lto_cache,
                                lib_flags,
                                &bg_key,
                                &fs_stages_owned,
                                render_pass,
                                alpha_to_one_sup,
                                eds1,
                            ) {
                                Ok(lib) => {
                                    bg_ready.lock().push((bg_key, lib));
                                    bg_signal.store(true, Ordering::Release);
                                }
                                Err(e) => {
                                    tracing::warn!(
                                        "background GPL fragment library failed (program_id={bg_prog_id}): {e}"
                                    );
                                    bg_failed.lock().insert(bg_key);
                                }
                            }
                        }));
                    }
                } else {
                    let _fg_pso = device.begin_foreground_pso_compile();
                    let lib = match build_gpl_frag_shader_library(
                        dev,
                        cache,
                        lib_flags,
                        &fs_key,
                        &fs_stages_owned,
                        render_pass,
                        alpha_to_one_sup,
                        eds1,
                    ) {
                        Ok(lib) => lib,
                        Err(e) => {
                            if !is_oom(&e) {
                                self.failed_frag_shader.lock().insert(fs_key);
                            }
                            return Err(e);
                        }
                    };
                    self.gpl_frag_shader.insert(fs_key, lib);
                    fs_lib_opt = Some(lib);
                }
            }
        }

        // If `allow_skip_draw` queued either shader library off-thread, skip this draw cleanly.
        let (Some(pre_lib), Some(fs_lib)) = (pre_lib_opt, fs_lib_opt) else {
            return Ok(None);
        };

        // 4. Fragment Output Interface library.
        let frag_out_key = GplFragOutputKey {
            render_pass_key: key.render_pass_key,
            logic_op_enable: key.logic_op_enable,
            logic_op_raw: key.logic_op_raw,
            alpha_to_coverage_enable: key.alpha_to_coverage_enable,
            alpha_to_one_enable: key.alpha_to_one_enable,
            color_blends: key.color_blends,
        };
        let frag_out_lib = if let Some(&lib) = self.gpl_frag_output.get(&frag_out_key) {
            lib
        } else {
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(key.render_pass_key.samples)
                .alpha_to_coverage_enable(key.alpha_to_coverage_enable)
                .alpha_to_one_enable(key.alpha_to_one_enable && device.alpha_to_one_supported());
            let color_count =
                usize::from(key.render_pass_key.color_count).min(MAX_COLOR_ATTACHMENTS);
            let dual_src_ok = device.dual_src_blend_supported();
            let mut blend_attachments = Vec::with_capacity(color_count);
            for i in 0..color_count {
                let mut att = if !device.independent_blend_supported() && i > 0 {
                    key.color_blends[0].to_vk()
                } else {
                    key.color_blends[i].to_vk()
                };
                if !dual_src_ok || i >= 1 {
                    sanitize_dual_src_attachment(&mut att);
                }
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
            let pipe_info = vk::GraphicsPipelineCreateInfo::default()
                .flags(lib_flags)
                .multisample_state(&multisample)
                .color_blend_state(&color_blend)
                .dynamic_state(&dynamic_state)
                .render_pass(inputs.render_pass)
                .subpass(0)
                .push_next(&mut gpl_info);
            // SAFETY: valid GPL fragment-output library create info referencing live render pass.
            let lib = unsafe { dev.create_graphics_pipelines(cache, &[pipe_info], None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];
            if lib == vk::Pipeline::null() {
                tracing::warn!(
                    "GPL fragment-output library returned VK_NULL_HANDLE (program_id={}); falling back to monolithic",
                    key.program_id
                );
                return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
            }
            self.gpl_frag_output.insert(frag_out_key, lib);
            lib
        };

        if vi_lib == vk::Pipeline::null()
            || pre_lib == vk::Pipeline::null()
            || fs_lib == vk::Pipeline::null()
            || frag_out_lib == vk::Pipeline::null()
        {
            tracing::warn!(
                "GPL fast-link aborted due to null library handle (program_id={}, vi={}, pre={}, fs={}, fo={})",
                key.program_id,
                vi_lib != vk::Pipeline::null(),
                pre_lib != vk::Pipeline::null(),
                fs_lib != vk::Pipeline::null(),
                frag_out_lib != vk::Pipeline::null(),
            );
            return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
        }

        // 5. Instant fast-link combining the 4 cached GPL libraries into a live pipeline.
        let libs = [vi_lib, pre_lib, fs_lib, frag_out_lib];
        let mut link_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libs);
        let fast_gp = vk::GraphicsPipelineCreateInfo::default()
            .layout(key.pipeline_layout)
            .push_next(&mut link_info);
        // SAFETY: all 4 libraries and `pipeline_layout` are live.
        let fast_pipe = unsafe { dev.create_graphics_pipelines(cache, &[fast_gp], None) }
            .map_err(|(_, e)| VulkanError::Vk(e))?[0];
        if fast_pipe == vk::Pipeline::null() {
            tracing::warn!(
                "GPL fast-link returned VK_NULL_HANDLE (program_id={}); falling back to monolithic",
                key.program_id
            );
            return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
        }
        device.record_gpl_fast_link();
        device.record_pipeline_compiled();

        Ok(Some(fast_pipe))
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
        uses_subgroups: bool,
    ) -> Result<vk::Pipeline, VulkanError> {
        if let Some(&pipe) = self.compute.get(&key) {
            return Ok(pipe);
        }

        let subgroup_size = device
            .compute_required_subgroup_size()
            .filter(|_| uses_subgroups);
        let perf_on = ryujinx_common::performance_counter::perf_prof::enabled();
        let diag_on = {
            static DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *DIAG.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
        };
        let t0 = (perf_on || diag_on).then(std::time::Instant::now);
        let _fg_pso = device.begin_foreground_pso_compile();
        let pipeline = create_compute_pipeline(
            device.device(),
            device.lto_pipeline_cache_handle(),
            module,
            key.pipeline_layout,
            subgroup_size,
        )
        .step_ctx(|| {
            format!(
                "create cached compute pipeline (program_id={})",
                key.program_id
            )
        })?;
        if let Some(t0) = t0 {
            let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            if perf_on {
                ryujinx_common::performance_counter::perf_prof::record_vk_pso_compile(elapsed_ns);
            }
            if diag_on && elapsed_ns >= 50_000_000 {
                #[allow(clippy::cast_precision_loss)]
                let duration_ms = elapsed_ns as f64 / 1e6;
                eprintln!(
                    "[diag-comp-pso] prog_id={} ms={duration_ms:.1}",
                    key.program_id
                );
            }
        }

        self.compute.insert(key, pipeline);
        device.record_pipeline_compiled();
        Ok(pipeline)
    }

    /// Returns whether a compute `VkPipeline` for `key` is already cached.
    #[must_use]
    pub fn contains_compute(&self, key: ComputePipelineKey) -> bool {
        self.compute.contains_key(&key)
    }

    /// The cached compute `VkPipeline` for `key`.
    #[must_use]
    pub fn get_compute(&self, key: ComputePipelineKey) -> Option<vk::Pipeline> {
        self.compute.get(&key).copied()
    }

    /// Make background library compiles that have not started yet return without doing
    /// anything (called before their threads are joined at teardown).
    pub(crate) fn cancel_queued_compiles(&self) {
        self.destroyed.store(true, Ordering::Release);
    }

    /// Inserts a compute `VkPipeline` pre-compiled off-lock during disk shader
    /// cache loading, returning `Some(duplicate)` if another thread already
    /// populated the entry so the caller can destroy the duplicate handle.
    pub fn insert_prewarmed_compute(
        &mut self,
        key: ComputePipelineKey,
        pipeline: vk::Pipeline,
    ) -> Option<vk::Pipeline> {
        match self.compute.entry(key) {
            std::collections::hash_map::Entry::Occupied(_) => Some(pipeline),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(pipeline);
                None
            }
        }
    }

    /// Evict all cached graphics and compute pipelines referencing `program_id`
    /// (called from `VulkanProgram::drop`), returning them for deferred destruction.
    pub fn evict_program(&mut self, program_id: u64) -> Vec<DeferredResource> {
        let _write = self.lto_guard.write();
        self.evicted_programs.lock().insert(program_id);
        self.failed_graphics.retain(|k| k.program_id != program_id);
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
        {
            let mut ready = self.ready_pre_rast.lock();
            ready.retain(|(k, pipe)| {
                if k.program_id == program_id {
                    retired.push(DeferredResource::Pipeline(*pipe));
                    false
                } else {
                    true
                }
            });
        }
        self.pre_rast_submitted
            .retain(|k| k.program_id != program_id);
        self.failed_pre_rast
            .lock()
            .retain(|k| k.program_id != program_id);
        {
            let mut ready = self.ready_frag_shader.lock();
            ready.retain(|(k, pipe)| {
                if k.program_id == program_id {
                    retired.push(DeferredResource::Pipeline(*pipe));
                    false
                } else {
                    true
                }
            });
        }
        self.frag_shader_submitted
            .retain(|k| k.program_id != program_id);
        self.failed_frag_shader
            .lock()
            .retain(|k| k.program_id != program_id);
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
        for (_, pipe) in self.ready_pre_rast.lock().drain(..) {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_pipeline(pipe, None) };
        }
        for (_, pipe) in self.ready_frag_shader.lock().drain(..) {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_pipeline(pipe, None) };
        }
        self.failed_pre_rast.lock().clear();
        self.failed_frag_shader.lock().clear();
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

/// Compile a compute pipeline running the `main` function of `module`.
///
/// `module` and `layout` must belong to `dev`, as must `cache` unless it is null.
pub(crate) fn create_compute_pipeline(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    subgroup_size: Option<u32>,
) -> Result<vk::Pipeline, vk::Result> {
    let mut subgroup_info = subgroup_size.map(|size| {
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(size)
    });
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    if let Some(info) = subgroup_info.as_mut() {
        stage = stage.push_next(info);
    }
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    // SAFETY: the caller passes live handles; pipeline caches synchronize internally.
    let pipelines =
        unsafe { dev.create_compute_pipelines(cache, &[info], None) }.map_err(|(_, e)| e)?;
    pipelines
        .first()
        .copied()
        .filter(|&pipeline| pipeline != vk::Pipeline::null())
        .ok_or(vk::Result::ERROR_UNKNOWN)
}

/// Replace dual-source blend factors (`SRC1_*`) with single-source equivalents
/// when dual-source blending is unsupported or disallowed for attachment `i >= 1`.
#[inline]
const fn sanitize_dual_src_factor(factor: vk::BlendFactor) -> vk::BlendFactor {
    match factor {
        vk::BlendFactor::SRC1_COLOR => vk::BlendFactor::SRC_COLOR,
        vk::BlendFactor::ONE_MINUS_SRC1_COLOR => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        vk::BlendFactor::SRC1_ALPHA => vk::BlendFactor::SRC_ALPHA,
        vk::BlendFactor::ONE_MINUS_SRC1_ALPHA => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        other => other,
    }
}

/// Sanitize a color blend attachment so it never references `SRC1_*` factors
/// when dual-source blending is unavailable or disallowed for that attachment.
#[inline]
const fn sanitize_dual_src_attachment(att: &mut vk::PipelineColorBlendAttachmentState) {
    att.src_color_blend_factor = sanitize_dual_src_factor(att.src_color_blend_factor);
    att.dst_color_blend_factor = sanitize_dual_src_factor(att.dst_color_blend_factor);
    att.src_alpha_blend_factor = sanitize_dual_src_factor(att.src_alpha_blend_factor);
    att.dst_alpha_blend_factor = sanitize_dual_src_factor(att.dst_alpha_blend_factor);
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
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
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
        render_pass_key: render_pass_key.compatible_key(),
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

/// Builds a `PRE_RASTERIZATION_SHADERS` GPL library (shared between synchronous
/// foreground compilation and optional async skip-draw background compilation).
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
fn build_gpl_pre_rast_library(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    lib_flags: vk::PipelineCreateFlags,
    pre_key: &GplPreRastKey,
    pre_stages: &[(vk::ShaderStageFlags, vk::ShaderModule)],
    render_pass: vk::RenderPass,
    depth_clip_ctrl: bool,
    fill_non_solid: bool,
    depth_clamp_sup: bool,
    wide_lines_sup: bool,
    eds1: bool,
    eds2: bool,
) -> Result<vk::Pipeline, VulkanError> {
    let stages: Vec<vk::PipelineShaderStageCreateInfo> = pre_stages
        .iter()
        .map(|&(flag, module)| {
            vk::PipelineShaderStageCreateInfo::default()
                .stage(flag)
                .module(module)
                .name(c"main")
        })
        .collect();
    let tess_state = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(pre_key.patch_control_points.max(1));
    let vp_count = pre_key.viewport_count.max(1);
    let mut depth_clip = vk::PipelineViewportDepthClipControlCreateInfoEXT::default()
        .negative_one_to_one(pre_key.negative_one_to_one);
    let mut viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(vp_count)
        .scissor_count(vp_count);
    if depth_clip_ctrl {
        viewport_state = viewport_state.push_next(&mut depth_clip);
    }
    let line_width = f32::from_bits(pre_key.line_width_bits);
    let polygon_mode = if fill_non_solid {
        vk::PolygonMode::from_raw(pre_key.polygon_mode_raw)
    } else {
        vk::PolygonMode::FILL
    };
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(polygon_mode)
        .cull_mode(vk::CullModeFlags::from_raw(pre_key.cull_mode_raw))
        .front_face(vk::FrontFace::from_raw(pre_key.front_face_raw))
        .rasterizer_discard_enable(false)
        .depth_clamp_enable(pre_key.depth_clamp && depth_clamp_sup)
        .depth_bias_enable(pre_key.depth_bias_enable)
        .line_width(if wide_lines_sup || line_width <= 1.0 {
            line_width
        } else {
            1.0
        });
    let mut pre_dyn = Vec::with_capacity(6);
    pre_dyn.extend_from_slice(&[
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::DEPTH_BIAS,
    ]);
    if eds1 {
        pre_dyn.extend_from_slice(&[vk::DynamicState::CULL_MODE, vk::DynamicState::FRONT_FACE]);
    }
    if eds2 {
        pre_dyn.push(vk::DynamicState::DEPTH_BIAS_ENABLE);
    }
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&pre_dyn);
    let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
    let mut pipe_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(lib_flags)
        .stages(&stages)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .dynamic_state(&dynamic_state)
        .layout(pre_key.pipeline_layout)
        .render_pass(render_pass)
        .subpass(0)
        .push_next(&mut gpl_info);
    let has_tess = pre_stages.iter().any(|&(f, _)| {
        f == vk::ShaderStageFlags::TESSELLATION_CONTROL
            || f == vk::ShaderStageFlags::TESSELLATION_EVALUATION
    });
    if pre_key.is_patch_list || has_tess {
        pipe_info = pipe_info.tessellation_state(&tess_state);
    }
    // SAFETY: valid GPL pre-rasterization library create info referencing live handles.
    let lib = unsafe { dev.create_graphics_pipelines(cache, &[pipe_info], None) }
        .map_err(|(_, e)| VulkanError::Vk(e))?[0];
    if lib == vk::Pipeline::null() {
        tracing::warn!(
            "GPL pre-rast library returned VK_NULL_HANDLE (program_id={}, stages={:?}, patch_list={}, pcp={}); falling back to monolithic",
            pre_key.program_id,
            pre_stages.iter().map(|(f, _)| *f).collect::<Vec<_>>(),
            pre_key.is_patch_list,
            pre_key.patch_control_points,
        );
        return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
    }
    Ok(lib)
}

/// Builds a `FRAGMENT_SHADER` GPL library (shared between synchronous foreground
/// compilation and optional async skip-draw background compilation).
#[allow(clippy::too_many_arguments)]
fn build_gpl_frag_shader_library(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    lib_flags: vk::PipelineCreateFlags,
    fs_key: &GplFragShaderKey,
    fs_modules: &[vk::ShaderModule],
    render_pass: vk::RenderPass,
    alpha_to_one_sup: bool,
    eds1: bool,
) -> Result<vk::Pipeline, VulkanError> {
    let stages: Vec<vk::PipelineShaderStageCreateInfo> = fs_modules
        .iter()
        .map(|&module| {
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(c"main")
        })
        .collect();
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(fs_key.render_pass_key.samples)
        .alpha_to_coverage_enable(fs_key.alpha_to_coverage_enable)
        .alpha_to_one_enable(fs_key.alpha_to_one_enable && alpha_to_one_sup);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(fs_key.depth_test && fs_key.render_pass_key.has_depth_stencil())
        .depth_write_enable(fs_key.depth_write && fs_key.render_pass_key.has_depth_stencil())
        .depth_compare_op(vk::CompareOp::from_raw(fs_key.depth_compare_raw))
        .stencil_test_enable(fs_key.stencil_test && fs_key.render_pass_key.has_depth_stencil())
        .front(fs_key.stencil_front.to_vk())
        .back(fs_key.stencil_back.to_vk());
    let mut fs_dyn = Vec::with_capacity(9);
    fs_dyn.extend_from_slice(&[
        vk::DynamicState::STENCIL_COMPARE_MASK,
        vk::DynamicState::STENCIL_WRITE_MASK,
        vk::DynamicState::STENCIL_REFERENCE,
    ]);
    if eds1 {
        fs_dyn.extend_from_slice(&[
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
        ]);
    }
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&fs_dyn);
    let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
    let pipe_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(lib_flags)
        .stages(&stages)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .dynamic_state(&dynamic_state)
        .layout(fs_key.pipeline_layout)
        .render_pass(render_pass)
        .subpass(0)
        .push_next(&mut gpl_info);
    // SAFETY: valid GPL fragment-shader library create info referencing live handles.
    let lib = unsafe { dev.create_graphics_pipelines(cache, &[pipe_info], None) }
        .map_err(|(_, e)| VulkanError::Vk(e))?[0];
    if lib == vk::Pipeline::null() {
        tracing::warn!(
            "GPL fragment-shader library returned VK_NULL_HANDLE (program_id={}); falling back to monolithic",
            fs_key.program_id,
        );
        return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
    }
    Ok(lib)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use ash::vk;
    use ryujinx_graphics_gal::ShaderStage;

    use super::{
        BindingSpec, ColorBlendAttachmentKey, GraphicsPipelineCreateInputs, LayoutUsage,
        PipelineLayoutKey, make_graphics_pipeline_key,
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
                false,
                0,
                crate::pipeline_cache::NonUabDescriptorLimits::CONSERVATIVE,
            )
            .unwrap();
        let mut color_formats = [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS];
        color_formats[0] = vk::Format::R8G8B8A8_UNORM;
        let rp_key = RenderPassKey {
            color_formats,
            color_count: 1,
            depth_stencil_format: vk::Format::UNDEFINED,
            samples: vk::SampleCountFlags::TYPE_1,
            clear_mask: 0,
            general_subpass_mask: 0,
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

    #[test]
    fn layout_usage_lists_only_declared_bindings() {
        let spec = |binding, ty, count| {
            BindingSpec::new(binding, ty, count, vk::ShaderStageFlags::ALL_GRAPHICS)
        };
        let key = PipelineLayoutKey {
            sets: vec![
                vec![spec(0, vk::DescriptorType::UNIFORM_BUFFER, 1)],
                vec![spec(3, vk::DescriptorType::STORAGE_BUFFER, 2)],
                vec![],
                vec![spec(1, vk::DescriptorType::STORAGE_IMAGE, 1)],
            ],
        };
        let usage = LayoutUsage::from_key(&key);
        assert_eq!(usage.uniform_buffers, 0b1);
        assert_eq!(usage.storage_buffers, 0b1_1000);
        assert_eq!(usage.texel_buffers, 0);
        assert!(usage.storage_images);
        assert!(usage.has_set(1) && !usage.has_set(2) && !usage.has_set(4));
        assert!(!LayoutUsage::has_binding(usage.storage_buffers, 2));
        // Bindings the masks cannot represent are always treated as used.
        assert!(LayoutUsage::has_binding(0, 128));
    }

    #[test]
    fn inert_state_does_not_split_pipeline_keys() {
        let mut color_formats = [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS];
        color_formats[0] = vk::Format::R8G8B8A8_UNORM;
        let rp_key = RenderPassKey {
            color_count: 1,
            color_formats,
            depth_stencil_format: vk::Format::UNDEFINED,
            samples: vk::SampleCountFlags::TYPE_1,
            clear_mask: 0,
            general_subpass_mask: 0,
        };
        let stages = [(ShaderStage::Vertex, vk::ShaderModule::null())];
        let make = |enable: bool, stale: bool| {
            let mut blends = [ColorBlendAttachmentKey::from_blend(&BlendState::default());
                MAX_COLOR_ATTACHMENTS];
            blends[0].enable = enable;
            if stale {
                blends[0].src_color = vk::BlendFactor::DST_COLOR.as_raw();
                blends[5].write_mask = 0x3;
            }
            let raster = RasterizerState {
                line_width: if stale { 4.0 } else { 1.0 },
                ..RasterizerState::default()
            };
            let mut key = make_graphics_pipeline_key(
                7,
                vk::PipelineLayout::null(),
                rp_key,
                vk::PrimitiveTopology::TRIANGLE_LIST,
                false,
                if stale { 3 } else { 1 },
                Vec::new(),
                Vec::new(),
                &raster,
                &DepthStencilState::default(),
                false,
                if stale {
                    vk::LogicOp::XOR
                } else {
                    vk::LogicOp::COPY
                },
                false,
                false,
                blends,
                1,
            );
            key.canonicalize_inert_state(&stages, true);
            key
        };
        assert_eq!(make(false, false), make(false, true));
        // The same stale factor matters once blending is on.
        assert_ne!(make(true, false), make(true, true));
    }

    #[test]
    fn eds_deduplicates_cull_depth_stencil_and_topology_pipelines() {
        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        if !device.extended_dynamic_state_supported() {
            return;
        }
        let vert = device
            .create_shader_module(FXAA_VERT_SPV)
            .expect("vert module");
        let frag = device
            .create_shader_module(PRESENT_BLIT_FRAG_SPV)
            .expect("frag module");
        let layout_entry = device
            .layout_cache()
            .get_or_create(
                device.device(),
                PipelineLayoutKey { sets: vec![vec![]] },
                false,
                false,
                false,
                0,
                crate::pipeline_cache::NonUabDescriptorLimits::CONSERVATIVE,
            )
            .expect("empty layout");
        let mut color_formats = [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS];
        color_formats[0] = vk::Format::R8G8B8A8_UNORM;
        let rp_key = RenderPassKey {
            color_count: 1,
            color_formats,
            depth_stencil_format: vk::Format::D32_SFLOAT,
            samples: vk::SampleCountFlags::TYPE_1,
            clear_mask: 0,
            general_subpass_mask: 0,
        };
        let rp = device
            .rp_cache()
            .get_or_create_render_pass(device.device(), rp_key)
            .expect("render pass");
        let blends =
            [ColorBlendAttachmentKey::from_blend(&BlendState::default()); MAX_COLOR_ATTACHMENTS];
        let stages = [(ShaderStage::Vertex, vert), (ShaderStage::Fragment, frag)];
        let inputs = GraphicsPipelineCreateInputs {
            stages: &stages,
            render_pass: rp,
        };

        let rast_b = RasterizerState {
            cull_mode: vk::CullModeFlags::BACK,
            front_face: vk::FrontFace::CLOCKWISE,
            ..RasterizerState::default()
        };
        let ds_b = DepthStencilState {
            depth_test: true,
            depth_write: true,
            depth_compare: vk::CompareOp::LESS_OR_EQUAL,
            stencil_test: true,
            ..DepthStencilState::default()
        };

        let key_a = make_graphics_pipeline_key(
            99,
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
            blends,
            1,
        );
        let key_b = make_graphics_pipeline_key(
            99,
            layout_entry.pipeline_layout,
            rp_key,
            vk::PrimitiveTopology::TRIANGLE_STRIP,
            device.extended_dynamic_state2_supported(),
            1,
            Vec::new(),
            Vec::new(),
            &rast_b,
            &ds_b,
            false,
            vk::LogicOp::COPY,
            false,
            false,
            blends,
            1,
        );

        let p_a = device
            .pso_cache()
            .get_or_create_graphics(&device, key_a, &inputs)
            .expect("pipeline A");
        let p_b = device
            .pso_cache()
            .get_or_create_graphics(&device, key_b, &inputs)
            .expect("pipeline B");
        assert_eq!(
            p_a, p_b,
            "EDS1/EDS2 must share a single VkPipeline across cull/front/topology/depth/stencil changes"
        );
        assert_eq!(device.pso_cache().graphics_count(), 1);

        let retired = device.pso_cache().evict_program(99);
        for res in retired {
            device.recorder().defer_drop(&device, res, 0);
        }
        device.destroy_shader_module(vert);
        device.destroy_shader_module(frag);
    }

    #[test]
    fn gpl_fast_link_handles_depth_only_without_fragment_shader() {
        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        let vert = device.create_shader_module(FXAA_VERT_SPV).unwrap();
        let layout_entry = device
            .layout_cache()
            .get_or_create(
                device.device(),
                PipelineLayoutKey { sets: vec![vec![]] },
                false,
                false,
                false,
                0,
                crate::pipeline_cache::NonUabDescriptorLimits::CONSERVATIVE,
            )
            .expect("empty layout");
        let rp_key = RenderPassKey {
            color_count: 0,
            color_formats: [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS],
            depth_stencil_format: vk::Format::D32_SFLOAT,
            samples: vk::SampleCountFlags::TYPE_1,
            clear_mask: 0,
            general_subpass_mask: 0,
        };
        let rp = device
            .rp_cache()
            .get_or_create_render_pass(device.device(), rp_key)
            .expect("depth-only render pass");
        let blends =
            [ColorBlendAttachmentKey::from_blend(&BlendState::default()); MAX_COLOR_ATTACHMENTS];
        let stages = [(ShaderStage::Vertex, vert)];
        let inputs = GraphicsPipelineCreateInputs {
            stages: &stages,
            render_pass: rp,
        };
        let key = make_graphics_pipeline_key(
            101,
            layout_entry.pipeline_layout,
            rp_key,
            vk::PrimitiveTopology::TRIANGLE_LIST,
            false,
            1,
            Vec::new(),
            Vec::new(),
            &RasterizerState::default(),
            &DepthStencilState {
                depth_test: true,
                depth_write: true,
                depth_compare: vk::CompareOp::LESS,
                ..DepthStencilState::default()
            },
            false,
            vk::LogicOp::COPY,
            false,
            false,
            blends,
            1,
        );
        let pipe = device
            .pso_cache()
            .get_or_create_graphics(&device, key, &inputs)
            .expect("depth-only GPL or fallback pipeline");
        assert_ne!(pipe, vk::Pipeline::null());
        let retired = device.pso_cache().evict_program(101);
        for res in retired {
            device.recorder().defer_drop(&device, res, 0);
        }
        device.destroy_shader_module(vert);
    }
}
