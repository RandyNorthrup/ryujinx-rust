// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! MSAA <-> Non-MSAA sample pack/unpack helper pipelines.
//!
//! Port of C# `Ryujinx.Graphics.Vulkan.HelperShader` (`CopyMSToNonMS` /
//! `CopyNonMSToMS`): on Tegra X1, a multisampled surface (e.g. `672x378 @ 4x`)
//! aliases the exact same block-linear GPU memory as a higher-resolution
//! single-sampled surface (`1344x756 @ 1x`), with each `2x2` texel quad in the
//! non-MSAA image corresponding to the 4 MSAA samples of one pixel.
//!
//! Vulkan forbids `vkCmdCopyImage` across mismatched sample counts and
//! `vkCmdResolveImage` averages samples into `min(src, dst)` rather than
//! packing/unpacking individual samples. This helper executes bit-exact
//! sample pack/unpack passes directly on the active batched command buffer:
//! - Color MS -> Non-MS: compute shader over raw matching-BPP `UINT` views
//!   (`R8_UINT`/`R16_UINT`/`R32_UINT`/`R32G32_UINT`/`R32G32B32A32_UINT`).
//! - Color Non-MS -> MS: fullscreen triangle-strip fragment pass with
//!   `sampleShadingEnable = true` (`gl_SampleID`) over matching-BPP `UINT` views.
//! - Depth/Stencil MS <-> Non-MS: fullscreen triangle-strip fragment passes
//!   writing `gl_FragDepth` and (when `VK_EXT_shader_stencil_export` is
//!   enabled) `gl_FragStencilRefARB`.

use std::collections::HashMap;
use std::ffi::CStr;

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;

use crate::cb_pool::DeferredResource;
use crate::device::{VulkanDevice, VulkanError};
use crate::render_pass::{MAX_COLOR_ATTACHMENTS, RenderPassKey};
use crate::shaders::{
    MSAA_COLOR_COPY_TO_NON_MS_COMP_SPV, MSAA_COLOR_DRAW_TO_MS_FRAG_SPV,
    MSAA_DEPTH_DRAW_TO_MS_FRAG_SPV, MSAA_DEPTH_DRAW_TO_NON_MS_FRAG_SPV, MSAA_DRAW_VERT_SPV,
    MSAA_STENCIL_DRAW_TO_MS_FRAG_SPV, MSAA_STENCIL_DRAW_TO_NON_MS_FRAG_SPV,
    SRGB_TO_LINEAR_BLIT_COMP_SPV,
};

/// Stride in bytes between pre-populated `sample_counts_log2` UBO slots.
///
/// 256 bytes satisfies Vulkan's worst-case `minUniformBufferOffsetAlignment`
/// guarantee on every conforming GPU.
const UBO_SLOT_STRIDE: usize = 256;

/// Number of pre-populated UBO slots (`1x`, `2x`, `4x`, `8x`, `16x`, `32x`, `64x`).
const UBO_SLOT_COUNT: usize = 7;

/// Single 2D image slice descriptor passed to [`copy_ms_to_non_ms`] and
/// [`copy_non_ms_to_ms`].
#[derive(Clone, Copy)]
pub struct MsaaCopySlice {
    /// Backing Vulkan image handle.
    pub image: vk::Image,
    /// Current Vulkan image layout (`UNDEFINED` or `GENERAL`).
    pub layout: vk::ImageLayout,
    /// Full aspect mask of the backing image (`COLOR`, `DEPTH`, `STENCIL`, or `DEPTH | STENCIL`).
    pub aspect: vk::ImageAspectFlags,
    /// Native Vulkan format of the backing image.
    pub vk_format: vk::Format,
    /// Bytes per pixel/texel for color formats (1, 2, 4, 8, or 16).
    pub bytes_per_pixel: u32,
    /// Requested guest sample count (`1`, `2`, `4`, `8`, `16`, ...).
    pub requested_samples: u32,
    /// Actual Vulkan sample count of the image.
    pub samples: vk::SampleCountFlags,
    /// Target mip level.
    pub level: u32,
    /// Target array layer (or Z slice index for 3D images).
    pub layer: u32,
    /// Slice width at `level`.
    pub width: u32,
    /// Slice height at `level`.
    pub height: u32,
    /// Whether the backing image has `VK_IMAGE_TYPE_3D`.
    pub is_3d: bool,
}

#[allow(clippy::enum_variant_names)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MsaaDrawKind {
    ColorToMs,
    DepthToMs,
    DepthToNonMs,
    StencilToMs,
    StencilToNonMs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct MsaaGraphicsPipeKey {
    kind: MsaaDrawKind,
    render_pass: vk::RenderPass,
    samples: vk::SampleCountFlags,
}

struct SrgbBlitResources {
    sampler_linear: vk::Sampler,
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    shader: vk::ShaderModule,
    pipe: vk::Pipeline,
}

/// Cached Vulkan objects for MSAA <-> Non-MSAA sample pack/unpack passes and
/// auxiliary compute blit helpers.
pub struct MsaaCopyCache {
    params_buf: vk::Buffer,
    params_alloc: Option<Allocation>,
    sampler_nearest: vk::Sampler,
    set0_ubo: vk::DescriptorSetLayout,
    set1_empty: vk::DescriptorSetLayout,
    set2_sampler: vk::DescriptorSetLayout,
    set3_image: vk::DescriptorSetLayout,
    compute_layout: vk::PipelineLayout,
    graphics_layout: vk::PipelineLayout,
    comp_color_to_non_ms: vk::ShaderModule,
    vert_draw: vk::ShaderModule,
    frag_color_to_ms: vk::ShaderModule,
    frag_depth_to_ms: vk::ShaderModule,
    frag_depth_to_non_ms: vk::ShaderModule,
    frag_stencil_to_ms: Option<vk::ShaderModule>,
    frag_stencil_to_non_ms: Option<vk::ShaderModule>,
    pipe_color_to_non_ms: vk::Pipeline,
    graphics_pipelines: HashMap<MsaaGraphicsPipeKey, vk::Pipeline>,
    srgb_blit: Option<SrgbBlitResources>,
}

/// Map a guest sample count to `(samples_in_x_log2, samples_in_y_log2)` matching
/// Tegra X1's MSAA sample grid and C# `HelperShader.GetSampleCountXYLog2`.
#[must_use]
pub const fn sample_count_xy_log2(samples: u32) -> (i32, i32) {
    match samples {
        2 => (1, 0),  // 2x1
        4 => (1, 1),  // 2x2
        8 => (2, 1),  // 4x2
        16 => (2, 2), // 4x4
        32 => (3, 2), // 8x4
        64 => (3, 3), // 8x8
        _ => (0, 0),  // 1x1
    }
}

/// Map an uncompressed color format's bytes-per-pixel to a format-compatible
/// raw unsigned-integer `VkFormat` for bit-exact copy views.
#[must_use]
pub const fn raw_uint_format_for_bpp(bpp: u32) -> Option<vk::Format> {
    match bpp {
        1 => Some(vk::Format::R8_UINT),
        2 => Some(vk::Format::R16_UINT),
        4 => Some(vk::Format::R32_UINT),
        8 => Some(vk::Format::R32G32_UINT),
        16 => Some(vk::Format::R32G32B32A32_UINT),
        _ => None,
    }
}

/// Compute the byte offset inside the pre-populated params UBO for a requested
/// sample count (`1`, `2`, `4`, `8`, `16`, `32`, `64`).
const fn ubo_offset_for_samples(requested_samples: u32) -> vk::DeviceSize {
    let slot = if requested_samples <= 1 {
        0usize
    } else {
        let pow2 = requested_samples.next_power_of_two();
        let shift = pow2.trailing_zeros() as usize;
        if shift < UBO_SLOT_COUNT {
            shift
        } else {
            UBO_SLOT_COUNT - 1
        }
    };
    (slot * UBO_SLOT_STRIDE) as vk::DeviceSize
}

impl MsaaCopyCache {
    /// Create all shared MSAA copy layouts, shaders, compute pipeline, and the
    /// static pre-populated `sample_counts_log2` UBO buffer.
    fn new(device: &VulkanDevice) -> Result<Self, VulkanError> {
        let dev = device.device();

        let (params_buf, params_alloc) = device.create_host_buffer(
            UBO_SLOT_COUNT * UBO_SLOT_STRIDE,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryLocation::CpuToGpu,
        )?;
        let ptr = params_alloc
            .mapped_ptr()
            .expect("CpuToGpu MSAA params UBO is mapped");
        // SAFETY: `params_alloc` is host-mapped for `UBO_SLOT_COUNT * UBO_SLOT_STRIDE` bytes.
        let slice = unsafe {
            std::slice::from_raw_parts_mut(
                ptr.as_ptr().cast::<u8>(),
                UBO_SLOT_COUNT * UBO_SLOT_STRIDE,
            )
        };
        slice.fill(0);
        for slot in 0..UBO_SLOT_COUNT {
            let req = 1u32 << slot;
            let actual_vk = device.clamp_sample_count(req);
            let actual = actual_vk.as_raw().max(1);
            let (rx, ry) = sample_count_xy_log2(req);
            let (ax, ay) = sample_count_xy_log2(actual);
            let off = slot * UBO_SLOT_STRIDE;
            slice[off..off + 4].copy_from_slice(&rx.to_le_bytes());
            slice[off + 4..off + 8].copy_from_slice(&ry.to_le_bytes());
            slice[off + 8..off + 12].copy_from_slice(&ax.to_le_bytes());
            slice[off + 12..off + 16].copy_from_slice(&ay.to_le_bytes());
        }

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: valid create info; destroyed in `Self::destroy`.
        let sampler_nearest = unsafe { dev.create_sampler(&sampler_info, None) }?;

        let ubo_binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT)];
        let sampler_binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT)];
        let image_binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];

        // SAFETY: valid descriptor set layout create infos; destroyed in `Self::destroy`.
        let set0_ubo = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&ubo_binding),
                None,
            )
        }?;
        // SAFETY: empty descriptor set layout for unused set 1; destroyed in `Self::destroy`.
        let set1_empty = unsafe {
            dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None)
        }?;
        // SAFETY: valid descriptor set layout create info; destroyed in `Self::destroy`.
        let set2_sampler = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&sampler_binding),
                None,
            )
        }?;
        // SAFETY: valid descriptor set layout create info; destroyed in `Self::destroy`.
        let set3_image = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&image_binding),
                None,
            )
        }?;

        let compute_sets = [set0_ubo, set1_empty, set2_sampler, set3_image];
        let graphics_sets = [set0_ubo, set1_empty, set2_sampler];
        // SAFETY: set layouts are live; pipeline layouts destroyed in `Self::destroy`.
        let compute_layout = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&compute_sets),
                None,
            )
        }?;
        // SAFETY: set layouts are live; pipeline layouts destroyed in `Self::destroy`.
        let graphics_layout = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&graphics_sets),
                None,
            )
        }?;

        let comp_color_to_non_ms =
            device.create_shader_module(MSAA_COLOR_COPY_TO_NON_MS_COMP_SPV)?;
        let vert_draw = device.create_shader_module(MSAA_DRAW_VERT_SPV)?;
        let frag_color_to_ms = device.create_shader_module(MSAA_COLOR_DRAW_TO_MS_FRAG_SPV)?;
        let frag_depth_to_ms = device.create_shader_module(MSAA_DEPTH_DRAW_TO_MS_FRAG_SPV)?;
        let frag_depth_to_non_ms =
            device.create_shader_module(MSAA_DEPTH_DRAW_TO_NON_MS_FRAG_SPV)?;
        let (frag_stencil_to_ms, frag_stencil_to_non_ms) =
            if device.shader_stencil_export_supported() {
                (
                    Some(device.create_shader_module(MSAA_STENCIL_DRAW_TO_MS_FRAG_SPV)?),
                    Some(device.create_shader_module(MSAA_STENCIL_DRAW_TO_NON_MS_FRAG_SPV)?),
                )
            } else {
                (None, None)
            };

        let entry = c"main";
        let cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(comp_color_to_non_ms)
                    .name(entry),
            )
            .layout(compute_layout)];
        // SAFETY: shader module and pipeline layout are live; pipeline destroyed in `Self::destroy`.
        let pipe_color_to_non_ms =
            unsafe { dev.create_compute_pipelines(device.pipeline_cache_handle(), &cp_info, None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];

        Ok(Self {
            params_buf,
            params_alloc: Some(params_alloc),
            sampler_nearest,
            set0_ubo,
            set1_empty,
            set2_sampler,
            set3_image,
            compute_layout,
            graphics_layout,
            comp_color_to_non_ms,
            vert_draw,
            frag_color_to_ms,
            frag_depth_to_ms,
            frag_depth_to_non_ms,
            frag_stencil_to_ms,
            frag_stencil_to_non_ms,
            pipe_color_to_non_ms,
            graphics_pipelines: HashMap::new(),
            srgb_blit: None,
        })
    }

    fn get_or_create_srgb_blit(
        &mut self,
        device: &VulkanDevice,
    ) -> Result<
        (
            vk::Sampler,
            vk::DescriptorSetLayout,
            vk::PipelineLayout,
            vk::Pipeline,
        ),
        VulkanError,
    > {
        if let Some(ref res) = self.srgb_blit {
            return Ok((res.sampler_linear, res.dsl, res.layout, res.pipe));
        }
        let dev = device.device();
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(0.0);
        // SAFETY: valid create info; destroyed in `Self::destroy`.
        let sampler_linear = unsafe { dev.create_sampler(&sampler_info, None) }?;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        // SAFETY: valid bindings; destroyed in `Self::destroy`.
        let dsl = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }?;
        let set_layouts = [dsl];
        let pc_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(8)];
        // SAFETY: `dsl` is live; destroyed in `Self::destroy`.
        let layout = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&pc_ranges),
                None,
            )
        }?;
        let shader = device.create_shader_module(SRGB_TO_LINEAR_BLIT_COMP_SPV)?;
        let cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(shader)
                    .name(c"main"),
            )
            .layout(layout)];
        // SAFETY: shader module and pipeline layout are live; destroyed in `Self::destroy`.
        let pipe =
            unsafe { dev.create_compute_pipelines(device.pipeline_cache_handle(), &cp_info, None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];
        self.srgb_blit = Some(SrgbBlitResources {
            sampler_linear,
            dsl,
            layout,
            shader,
            pipe,
        });
        Ok((sampler_linear, dsl, layout, pipe))
    }

    /// Look up or compile the graphics pipeline for `(kind, render_pass, samples)`.
    fn get_or_create_graphics_pipeline(
        &mut self,
        device: &VulkanDevice,
        key: MsaaGraphicsPipeKey,
    ) -> Result<vk::Pipeline, VulkanError> {
        if let Some(&pipe) = self.graphics_pipelines.get(&key) {
            return Ok(pipe);
        }

        let frag_module = match key.kind {
            MsaaDrawKind::ColorToMs => self.frag_color_to_ms,
            MsaaDrawKind::DepthToMs => self.frag_depth_to_ms,
            MsaaDrawKind::DepthToNonMs => self.frag_depth_to_non_ms,
            MsaaDrawKind::StencilToMs => self
                .frag_stencil_to_ms
                .ok_or(VulkanError::Vk(vk::Result::ERROR_EXTENSION_NOT_PRESENT))?,
            MsaaDrawKind::StencilToNonMs => self
                .frag_stencil_to_non_ms
                .ok_or(VulkanError::Vk(vk::Result::ERROR_EXTENSION_NOT_PRESENT))?,
        };

        let entry: &CStr = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.vert_draw)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_module)
                .name(entry),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let sample_shading = key.samples != vk::SampleCountFlags::TYPE_1;
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(key.samples)
            .sample_shading_enable(sample_shading)
            .min_sample_shading(if sample_shading { 1.0 } else { 0.0 });

        let stencil_replace = vk::StencilOpState::default()
            .fail_op(vk::StencilOp::REPLACE)
            .pass_op(vk::StencilOp::REPLACE)
            .depth_fail_op(vk::StencilOp::REPLACE)
            .compare_op(vk::CompareOp::ALWAYS)
            .compare_mask(0xff)
            .write_mask(0xff)
            .reference(0);
        let depth_stencil = match key.kind {
            MsaaDrawKind::ColorToMs => vk::PipelineDepthStencilStateCreateInfo::default(),
            MsaaDrawKind::DepthToMs | MsaaDrawKind::DepthToNonMs => {
                vk::PipelineDepthStencilStateCreateInfo::default()
                    .depth_test_enable(true)
                    .depth_write_enable(true)
                    .depth_compare_op(vk::CompareOp::ALWAYS)
            }
            MsaaDrawKind::StencilToMs | MsaaDrawKind::StencilToNonMs => {
                vk::PipelineDepthStencilStateCreateInfo::default()
                    .stencil_test_enable(true)
                    .front(stencil_replace)
                    .back(stencil_replace)
            }
        };

        let color_att = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let color_blend = if key.kind == MsaaDrawKind::ColorToMs {
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_att)
        } else {
            vk::PipelineColorBlendStateCreateInfo::default()
        };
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
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic_state)
            .layout(self.graphics_layout)
            .render_pass(key.render_pass)
            .subpass(0)];
        // SAFETY: shader modules, layout, and render pass are live; pipeline destroyed in `destroy`.
        let pipe = unsafe {
            device
                .device()
                .create_graphics_pipelines(device.pipeline_cache_handle(), &info, None)
        }
        .map_err(|(_, e)| VulkanError::Vk(e))?[0];

        self.graphics_pipelines.insert(key, pipe);
        Ok(pipe)
    }

    /// Destroy all Vulkan resources owned by this cache (called during
    /// [`VulkanDevice::drop`] after GPU idle and before allocator teardown).
    pub(crate) fn destroy(&mut self, device: &VulkanDevice) {
        let dev = device.device();
        // SAFETY: GPU is idle; every handle belongs to `dev` and is destroyed once.
        unsafe {
            if let Some(sb) = self.srgb_blit.take() {
                dev.destroy_pipeline(sb.pipe, None);
                dev.destroy_shader_module(sb.shader, None);
                dev.destroy_pipeline_layout(sb.layout, None);
                dev.destroy_descriptor_set_layout(sb.dsl, None);
                dev.destroy_sampler(sb.sampler_linear, None);
            }
            for (_, pipe) in self.graphics_pipelines.drain() {
                dev.destroy_pipeline(pipe, None);
            }
            dev.destroy_pipeline(self.pipe_color_to_non_ms, None);
            if let Some(m) = self.frag_stencil_to_non_ms.take() {
                dev.destroy_shader_module(m, None);
            }
            if let Some(m) = self.frag_stencil_to_ms.take() {
                dev.destroy_shader_module(m, None);
            }
            dev.destroy_shader_module(self.frag_depth_to_non_ms, None);
            dev.destroy_shader_module(self.frag_depth_to_ms, None);
            dev.destroy_shader_module(self.frag_color_to_ms, None);
            dev.destroy_shader_module(self.vert_draw, None);
            dev.destroy_shader_module(self.comp_color_to_non_ms, None);
            dev.destroy_pipeline_layout(self.graphics_layout, None);
            dev.destroy_pipeline_layout(self.compute_layout, None);
            dev.destroy_descriptor_set_layout(self.set3_image, None);
            dev.destroy_descriptor_set_layout(self.set2_sampler, None);
            dev.destroy_descriptor_set_layout(self.set1_empty, None);
            dev.destroy_descriptor_set_layout(self.set0_ubo, None);
            dev.destroy_sampler(self.sampler_nearest, None);
        }
        if let Some(alloc) = self.params_alloc.take() {
            device.destroy_buffer_alloc(self.params_buf, alloc);
        }
    }
}

/// Ensure `device`'s [`MsaaCopyCache`] is initialized and run `f` on it.
fn with_cache<T>(
    device: &VulkanDevice,
    f: impl FnOnce(&mut MsaaCopyCache) -> Result<T, VulkanError>,
) -> Result<T, VulkanError> {
    let mut guard = device.msaa_copy_cache();
    if guard.is_none() {
        *guard = Some(MsaaCopyCache::new(device)?);
    }
    f(guard.as_mut().expect("MsaaCopyCache initialized"))
}

/// Create a private ephemeral single-slice 2D image view (not registered in
/// `live_handles`; retired via `CommandRecorder::defer_drop`).
fn create_ephemeral_2d_view(
    dev: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    level: u32,
    layer: u32,
    usage: vk::ImageUsageFlags,
) -> Result<vk::ImageView, VulkanError> {
    let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(usage);
    let mut info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(level)
                .level_count(1)
                .base_array_layer(layer)
                .layer_count(1),
        );
    if !usage.is_empty() {
        info = info.push_next(&mut usage_info);
    }
    // SAFETY: `image` is live and compatible with `format`/`aspect`; view is deferred-dropped.
    unsafe { dev.create_image_view(&info, None) }.map_err(VulkanError::Vk)
}

/// Build an image barrier targeting one slice (using `layer = 0` for 3D images).
fn slice_barrier(
    slice: &MsaaCopySlice,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(slice.image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(slice.aspect)
                .base_mip_level(slice.level)
                .level_count(1)
                .base_array_layer(if slice.is_3d { 0 } else { slice.layer })
                .layer_count(1),
        )
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
}

/// Unpack a multisampled image slice into a single-sampled image slice
/// (`CopyMSToNonMS`).
///
/// # Errors
///
/// Returns [`VulkanError`] if view, pipeline, descriptor, or command recording fails.
pub fn copy_ms_to_non_ms(
    device: &VulkanDevice,
    src: &MsaaCopySlice,
    dst: &MsaaCopySlice,
) -> Result<(), VulkanError> {
    let is_color = src.aspect.contains(vk::ImageAspectFlags::COLOR);
    if is_color != dst.aspect.contains(vk::ImageAspectFlags::COLOR) {
        return Ok(());
    }
    if is_color {
        copy_color_ms_to_non_ms(device, src, dst)
    } else {
        copy_depth_stencil_ms(device, src, dst, true)
    }
}

/// Pack a single-sampled image slice into a multisampled image slice
/// (`CopyNonMSToMS`).
///
/// # Errors
///
/// Returns [`VulkanError`] if view, pipeline, descriptor, or command recording fails.
pub fn copy_non_ms_to_ms(
    device: &VulkanDevice,
    src: &MsaaCopySlice,
    dst: &MsaaCopySlice,
) -> Result<(), VulkanError> {
    let is_color = src.aspect.contains(vk::ImageAspectFlags::COLOR);
    if is_color != dst.aspect.contains(vk::ImageAspectFlags::COLOR) {
        return Ok(());
    }
    if is_color {
        copy_color_non_ms_to_ms(device, src, dst)
    } else {
        copy_depth_stencil_ms(device, src, dst, false)
    }
}

/// Compute-shader unpack for color `MS -> Non-MS`.
#[allow(clippy::too_many_lines)]
fn copy_color_ms_to_non_ms(
    device: &VulkanDevice,
    src: &MsaaCopySlice,
    dst: &MsaaCopySlice,
) -> Result<(), VulkanError> {
    let Some(raw_fmt) = raw_uint_format_for_bpp(src.bytes_per_pixel) else {
        return Ok(());
    };
    let (params_buf, sampler_nearest, set0, set1, set2, set3, layout, pipe) =
        with_cache(device, |c| {
            Ok((
                c.params_buf,
                c.sampler_nearest,
                c.set0_ubo,
                c.set1_empty,
                c.set2_sampler,
                c.set3_image,
                c.compute_layout,
                c.pipe_color_to_non_ms,
            ))
        })?;

    let dev = device.device();
    let src_view = create_ephemeral_2d_view(
        dev,
        src.image,
        raw_fmt,
        vk::ImageAspectFlags::COLOR,
        src.level,
        src.layer,
        vk::ImageUsageFlags::SAMPLED,
    )?;
    let dst_view = match create_ephemeral_2d_view(
        dev,
        dst.image,
        raw_fmt,
        vk::ImageAspectFlags::COLOR,
        dst.level,
        dst.layer,
        vk::ImageUsageFlags::STORAGE,
    ) {
        Ok(v) => v,
        Err(e) => {
            // SAFETY: `src_view` was just created and never submitted.
            unsafe { dev.destroy_image_view(src_view, None) };
            return Err(e);
        }
    };

    let mut rec = device.recorder();
    rec.end_render_pass(device);
    let (_, cmd) = rec.ensure_recording(device)?;
    rec.defer_drop(device, DeferredResource::ImageView(src_view), 0);
    rec.defer_drop(device, DeferredResource::ImageView(dst_view), 0);

    let ds0 = rec.allocate_descriptor_set(
        device,
        set0,
        1,
        false,
        &[(vk::DescriptorType::UNIFORM_BUFFER, 1)],
        None,
    )?;
    let ds1 = rec.allocate_descriptor_set(device, set1, 1, false, &[], None)?;
    let ds2 = rec.allocate_descriptor_set(
        device,
        set2,
        1,
        false,
        &[(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 1)],
        None,
    )?;
    let ds3 = rec.allocate_descriptor_set(
        device,
        set3,
        1,
        false,
        &[(vk::DescriptorType::STORAGE_IMAGE, 1)],
        None,
    )?;

    let ubo_info = [vk::DescriptorBufferInfo::default()
        .buffer(params_buf)
        .offset(ubo_offset_for_samples(src.requested_samples))
        .range(16)];
    let src_img_info = [vk::DescriptorImageInfo::default()
        .sampler(sampler_nearest)
        .image_view(src_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let dst_img_info = [vk::DescriptorImageInfo::default()
        .image_view(dst_view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(ds0)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&ubo_info),
        vk::WriteDescriptorSet::default()
            .dst_set(ds2)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&src_img_info),
        vk::WriteDescriptorSet::default()
            .dst_set(ds3)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&dst_img_info),
    ];
    // SAFETY: descriptor sets and referenced buffer/views/sampler are live for this submission.
    unsafe { dev.update_descriptor_sets(&writes, &[]) };

    let pre_barriers = [
        slice_barrier(
            src,
            src.layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::SHADER_READ,
        ),
        slice_barrier(
            dst,
            dst.layout,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::SHADER_WRITE,
        ),
    ];
    let post_barrier = [
        slice_barrier(
            src,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        ),
        slice_barrier(
            dst,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        ),
    ];
    let groups_x = dst.width.div_ceil(32).max(1);
    let groups_y = dst.height.div_ceil(32).max(1);
    let sets = [ds0, ds1, ds2, ds3];
    // SAFETY: `cmd` is recording outside a render pass; pipeline and descriptors are live.
    unsafe {
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &pre_barriers,
        );
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &sets, &[]);
        dev.cmd_dispatch(cmd, groups_x, groups_y, 1);
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &post_barrier,
        );
    }
    rec.clear_bound_compute_pipeline();
    rec.note_command(device)
}

/// Fullscreen fragment pass for color `Non-MS -> MS` (`gl_SampleID` pack).
#[allow(clippy::too_many_lines)]
fn copy_color_non_ms_to_ms(
    device: &VulkanDevice,
    src: &MsaaCopySlice,
    dst: &MsaaCopySlice,
) -> Result<(), VulkanError> {
    let Some(raw_fmt) = raw_uint_format_for_bpp(src.bytes_per_pixel) else {
        return Ok(());
    };
    let dev = device.device();
    let rp_key = RenderPassKey::single(raw_fmt, vk::Format::UNDEFINED, dst.samples);
    let render_pass = device.rp_cache().get_or_create_render_pass(dev, rp_key)?;

    let (params_buf, sampler_nearest, set0, set1, set2, layout, pipe) = with_cache(device, |c| {
        let pipe = c.get_or_create_graphics_pipeline(
            device,
            MsaaGraphicsPipeKey {
                kind: MsaaDrawKind::ColorToMs,
                render_pass,
                samples: dst.samples,
            },
        )?;
        Ok((
            c.params_buf,
            c.sampler_nearest,
            c.set0_ubo,
            c.set1_empty,
            c.set2_sampler,
            c.graphics_layout,
            pipe,
        ))
    })?;

    let src_view = create_ephemeral_2d_view(
        dev,
        src.image,
        raw_fmt,
        vk::ImageAspectFlags::COLOR,
        src.level,
        src.layer,
        vk::ImageUsageFlags::SAMPLED,
    )?;
    let dst_view = match create_ephemeral_2d_view(
        dev,
        dst.image,
        raw_fmt,
        vk::ImageAspectFlags::COLOR,
        dst.level,
        dst.layer,
        vk::ImageUsageFlags::COLOR_ATTACHMENT,
    ) {
        Ok(v) => v,
        Err(e) => {
            // SAFETY: `src_view` was just created and never submitted.
            unsafe { dev.destroy_image_view(src_view, None) };
            return Err(e);
        }
    };
    let fb_attachments = [dst_view];
    let fb_info = vk::FramebufferCreateInfo::default()
        .render_pass(render_pass)
        .attachments(&fb_attachments)
        .width(dst.width.max(1))
        .height(dst.height.max(1))
        .layers(1);
    // SAFETY: `render_pass` and `dst_view` are compatible and live; `fb` is deferred-dropped.
    let fb = match unsafe { dev.create_framebuffer(&fb_info, None) } {
        Ok(fb) => fb,
        Err(e) => {
            // SAFETY: views were just created and never submitted.
            unsafe {
                dev.destroy_image_view(dst_view, None);
                dev.destroy_image_view(src_view, None);
            }
            return Err(VulkanError::Vk(e));
        }
    };

    let mut rec = device.recorder();
    rec.end_render_pass(device);
    let (_, cmd) = rec.ensure_recording(device)?;
    rec.defer_drop(device, DeferredResource::Framebuffer(fb), 0);
    rec.defer_drop(device, DeferredResource::ImageView(src_view), 0);
    rec.defer_drop(device, DeferredResource::ImageView(dst_view), 0);

    let ds0 = rec.allocate_descriptor_set(
        device,
        set0,
        1,
        false,
        &[(vk::DescriptorType::UNIFORM_BUFFER, 1)],
        None,
    )?;
    let ds1 = rec.allocate_descriptor_set(device, set1, 1, false, &[], None)?;
    let ds2 = rec.allocate_descriptor_set(
        device,
        set2,
        1,
        false,
        &[(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 1)],
        None,
    )?;

    let ubo_info = [vk::DescriptorBufferInfo::default()
        .buffer(params_buf)
        .offset(ubo_offset_for_samples(dst.requested_samples))
        .range(16)];
    let src_img_info = [vk::DescriptorImageInfo::default()
        .sampler(sampler_nearest)
        .image_view(src_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(ds0)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&ubo_info),
        vk::WriteDescriptorSet::default()
            .dst_set(ds2)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&src_img_info),
    ];
    // SAFETY: descriptor sets and referenced resources are live for this submission.
    unsafe { dev.update_descriptor_sets(&writes, &[]) };

    let pre_barriers = [
        slice_barrier(
            src,
            src.layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::SHADER_READ,
        ),
        slice_barrier(
            dst,
            dst.layout,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        ),
    ];
    let post_barrier = [
        slice_barrier(
            src,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        ),
        slice_barrier(
            dst,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        ),
    ];
    let extent = vk::Extent2D {
        width: dst.width.max(1),
        height: dst.height.max(1),
    };
    let rp_begin = vk::RenderPassBeginInfo::default()
        .render_pass(render_pass)
        .framebuffer(fb)
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        });
    #[allow(clippy::cast_precision_loss)]
    let viewport = [vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: extent.width as f32,
        height: extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let scissor = [vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent,
    }];
    let sets = [ds0, ds1, ds2];
    // SAFETY: `cmd` is recording outside a render pass; all handles are live for this submission.
    unsafe {
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &pre_barriers,
        );
        dev.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
        dev.cmd_set_viewport(cmd, 0, &viewport);
        dev.cmd_set_scissor(cmd, 0, &scissor);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &sets, &[]);
        dev.cmd_draw(cmd, 4, 1, 0, 0);
        dev.cmd_end_render_pass(cmd);
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &post_barrier,
        );
    }
    rec.clear_bound_graphics_pipeline();
    rec.note_command(device)
}

/// Fullscreen fragment pass(es) for depth and/or stencil `MS <-> Non-MS`.
#[allow(clippy::too_many_lines)]
fn copy_depth_stencil_ms(
    device: &VulkanDevice,
    src: &MsaaCopySlice,
    dst: &MsaaCopySlice,
    from_ms: bool,
) -> Result<(), VulkanError> {
    let common_aspect = src.aspect & dst.aspect;
    let copy_depth = common_aspect.contains(vk::ImageAspectFlags::DEPTH);
    let copy_stencil = common_aspect.contains(vk::ImageAspectFlags::STENCIL)
        && device.shader_stencil_export_supported();
    if !copy_depth && !copy_stencil {
        return Ok(());
    }

    let dev = device.device();
    let rp_key = RenderPassKey {
        color_formats: [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS],
        color_count: 0,
        depth_stencil_format: dst.vk_format,
        samples: dst.samples,
        clear_mask: 0,
        general_subpass_mask: 0,
    };
    let render_pass = device.rp_cache().get_or_create_render_pass(dev, rp_key)?;

    let (params_buf, sampler_nearest, set0, set1, set2, layout, depth_pipe, stencil_pipe) =
        with_cache(device, |c| {
            let depth_pipe = if copy_depth {
                Some(c.get_or_create_graphics_pipeline(
                    device,
                    MsaaGraphicsPipeKey {
                        kind: if from_ms {
                            MsaaDrawKind::DepthToNonMs
                        } else {
                            MsaaDrawKind::DepthToMs
                        },
                        render_pass,
                        samples: dst.samples,
                    },
                )?)
            } else {
                None
            };
            let stencil_pipe = if copy_stencil {
                Some(c.get_or_create_graphics_pipeline(
                    device,
                    MsaaGraphicsPipeKey {
                        kind: if from_ms {
                            MsaaDrawKind::StencilToNonMs
                        } else {
                            MsaaDrawKind::StencilToMs
                        },
                        render_pass,
                        samples: dst.samples,
                    },
                )?)
            } else {
                None
            };
            Ok((
                c.params_buf,
                c.sampler_nearest,
                c.set0_ubo,
                c.set1_empty,
                c.set2_sampler,
                c.graphics_layout,
                depth_pipe,
                stencil_pipe,
            ))
        })?;

    let dst_view = create_ephemeral_2d_view(
        dev,
        dst.image,
        dst.vk_format,
        dst.aspect,
        dst.level,
        dst.layer,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    )?;
    let src_depth_view = if copy_depth {
        match create_ephemeral_2d_view(
            dev,
            src.image,
            src.vk_format,
            vk::ImageAspectFlags::DEPTH,
            src.level,
            src.layer,
            vk::ImageUsageFlags::SAMPLED,
        ) {
            Ok(v) => Some(v),
            Err(e) => {
                // SAFETY: `dst_view` was just created and never submitted.
                unsafe { dev.destroy_image_view(dst_view, None) };
                return Err(e);
            }
        }
    } else {
        None
    };
    let src_stencil_view = if copy_stencil {
        match create_ephemeral_2d_view(
            dev,
            src.image,
            src.vk_format,
            vk::ImageAspectFlags::STENCIL,
            src.level,
            src.layer,
            vk::ImageUsageFlags::SAMPLED,
        ) {
            Ok(v) => Some(v),
            Err(e) => {
                // SAFETY: views were just created and never submitted.
                unsafe {
                    if let Some(v) = src_depth_view {
                        dev.destroy_image_view(v, None);
                    }
                    dev.destroy_image_view(dst_view, None);
                }
                return Err(e);
            }
        }
    } else {
        None
    };

    let fb_attachments = [dst_view];
    let fb_info = vk::FramebufferCreateInfo::default()
        .render_pass(render_pass)
        .attachments(&fb_attachments)
        .width(dst.width.max(1))
        .height(dst.height.max(1))
        .layers(1);
    // SAFETY: `render_pass` and `dst_view` are compatible and live; `fb` is deferred-dropped.
    let fb = match unsafe { dev.create_framebuffer(&fb_info, None) } {
        Ok(fb) => fb,
        Err(e) => {
            // SAFETY: views were just created and never submitted.
            unsafe {
                if let Some(v) = src_stencil_view {
                    dev.destroy_image_view(v, None);
                }
                if let Some(v) = src_depth_view {
                    dev.destroy_image_view(v, None);
                }
                dev.destroy_image_view(dst_view, None);
            }
            return Err(VulkanError::Vk(e));
        }
    };

    let mut rec = device.recorder();
    rec.end_render_pass(device);
    let (_, cmd) = rec.ensure_recording(device)?;
    rec.defer_drop(device, DeferredResource::Framebuffer(fb), 0);
    rec.defer_drop(device, DeferredResource::ImageView(dst_view), 0);
    if let Some(v) = src_depth_view {
        rec.defer_drop(device, DeferredResource::ImageView(v), 0);
    }
    if let Some(v) = src_stencil_view {
        rec.defer_drop(device, DeferredResource::ImageView(v), 0);
    }

    let ms_samples = if from_ms {
        src.requested_samples
    } else {
        dst.requested_samples
    };
    let ds0 = rec.allocate_descriptor_set(
        device,
        set0,
        1,
        false,
        &[(vk::DescriptorType::UNIFORM_BUFFER, 1)],
        None,
    )?;
    let ds1 = rec.allocate_descriptor_set(device, set1, 1, false, &[], None)?;
    let ubo_info = [vk::DescriptorBufferInfo::default()
        .buffer(params_buf)
        .offset(ubo_offset_for_samples(ms_samples))
        .range(16)];
    let write_ubo = [vk::WriteDescriptorSet::default()
        .dst_set(ds0)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .buffer_info(&ubo_info)];
    // SAFETY: `ds0` and `params_buf` are live.
    unsafe { dev.update_descriptor_sets(&write_ubo, &[]) };

    let ds2_depth = if let Some(v) = src_depth_view {
        let ds = rec.allocate_descriptor_set(
            device,
            set2,
            1,
            false,
            &[(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 1)],
            None,
        )?;
        let img_info = [vk::DescriptorImageInfo::default()
            .sampler(sampler_nearest)
            .image_view(v)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let w = [vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&img_info)];
        // SAFETY: `ds`, `v`, and `sampler_nearest` are live for this submission.
        unsafe { dev.update_descriptor_sets(&w, &[]) };
        Some(ds)
    } else {
        None
    };

    let ds2_stencil = if let Some(v) = src_stencil_view {
        let ds = rec.allocate_descriptor_set(
            device,
            set2,
            1,
            false,
            &[(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 1)],
            None,
        )?;
        let img_info = [vk::DescriptorImageInfo::default()
            .sampler(sampler_nearest)
            .image_view(v)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let w = [vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&img_info)];
        // SAFETY: `ds`, `v`, and `sampler_nearest` are live for this submission.
        unsafe { dev.update_descriptor_sets(&w, &[]) };
        Some(ds)
    } else {
        None
    };

    let pre_barriers = [
        slice_barrier(
            src,
            src.layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::SHADER_READ,
        ),
        slice_barrier(
            dst,
            dst.layout,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
    ];
    let post_barrier = [
        slice_barrier(
            src,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        ),
        slice_barrier(
            dst,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        ),
    ];
    let extent = vk::Extent2D {
        width: dst.width.max(1),
        height: dst.height.max(1),
    };
    let rp_begin = vk::RenderPassBeginInfo::default()
        .render_pass(render_pass)
        .framebuffer(fb)
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        });
    #[allow(clippy::cast_precision_loss)]
    let viewport = [vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: extent.width as f32,
        height: extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let scissor = [vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent,
    }];
    // SAFETY: `cmd` is recording outside a render pass; all handles are live for this submission.
    unsafe {
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &pre_barriers,
        );
        dev.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
        dev.cmd_set_viewport(cmd, 0, &viewport);
        dev.cmd_set_scissor(cmd, 0, &scissor);
        if let (Some(pipe), Some(ds2)) = (depth_pipe, ds2_depth) {
            let sets = [ds0, ds1, ds2];
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &sets,
                &[],
            );
            dev.cmd_draw(cmd, 4, 1, 0, 0);
        }
        if let (Some(pipe), Some(ds2)) = (stencil_pipe, ds2_stencil) {
            let sets = [ds0, ds1, ds2];
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &sets,
                &[],
            );
            dev.cmd_draw(cmd, 4, 1, 0, 0);
        }
        dev.cmd_end_render_pass(cmd);
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &post_barrier,
        );
    }
    rec.clear_bound_graphics_pipeline();
    rec.note_command(device)
}

/// Bilinearly upscales a 2D sRGB-encoded source image view into a linear 2D
/// storage destination image view while applying the exact IEEE sRGB -> Linear
/// EOTF (`c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)`).
///
/// Both `src_view` and `dst_view` are read/written using their view formats
/// directly, cleanly preserving format-reinterpreted views (such as an
/// `A2B10G10R10_UNORM_PACK32` view over a `B10G11R11_UFLOAT_PACK32` backing
/// image) with full 10-bit+ precision and zero intermediate scratch copies.
///
/// # Errors
///
/// Returns [`VulkanError`] if pipeline initialization, descriptor allocation,
/// or command recording fails.
#[allow(clippy::too_many_arguments)]
pub fn blit_srgb_to_linear(
    device: &VulkanDevice,
    src_img: vk::Image,
    src_layout: vk::ImageLayout,
    src_view: vk::ImageView,
    src_level: u32,
    src_layer: u32,
    src_is_3d: bool,
    dst_img: vk::Image,
    dst_layout: vk::ImageLayout,
    dst_view: vk::ImageView,
    dst_level: u32,
    dst_layer: u32,
    dst_is_3d: bool,
    dst_w: u32,
    dst_h: u32,
) -> Result<(), VulkanError> {
    let (sampler_linear, dsl, layout, pipe) =
        with_cache(device, |c| c.get_or_create_srgb_blit(device))?;

    let dev = device.device();
    let mut rec = device.recorder();
    rec.end_render_pass(device);
    let (_, cmd) = rec.ensure_recording(device)?;

    let ds = rec.allocate_descriptor_set(
        device,
        dsl,
        1,
        false,
        &[
            (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 1),
            (vk::DescriptorType::STORAGE_IMAGE, 1),
        ],
        None,
    )?;

    let same_img = src_img == dst_img;
    let src_read_layout = if same_img {
        vk::ImageLayout::GENERAL
    } else {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    };
    let src_img_info = [vk::DescriptorImageInfo::default()
        .sampler(sampler_linear)
        .image_view(src_view)
        .image_layout(src_read_layout)];
    let dst_img_info = [vk::DescriptorImageInfo::default()
        .image_view(dst_view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&src_img_info),
        vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&dst_img_info),
    ];
    // SAFETY: descriptor set and referenced views/sampler are live for this submission.
    unsafe { dev.update_descriptor_sets(&writes, &[]) };

    let mk_barrier = |image: vk::Image,
                      level: u32,
                      layer: u32,
                      is_3d: bool,
                      old_layout: vk::ImageLayout,
                      new_layout: vk::ImageLayout,
                      src_access: vk::AccessFlags,
                      dst_access: vk::AccessFlags| {
        vk::ImageMemoryBarrier::default()
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(level)
                    .level_count(1)
                    .base_array_layer(if is_3d { 0 } else { layer })
                    .layer_count(1),
            )
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
    };

    let pre_barriers = [
        mk_barrier(
            src_img,
            src_level,
            src_layer,
            src_is_3d,
            src_layout,
            src_read_layout,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::SHADER_READ,
        ),
        mk_barrier(
            dst_img,
            dst_level,
            dst_layer,
            dst_is_3d,
            dst_layout,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::SHADER_WRITE,
        ),
    ];
    let post_barriers = [
        mk_barrier(
            src_img,
            src_level,
            src_layer,
            src_is_3d,
            src_read_layout,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        ),
        mk_barrier(
            dst_img,
            dst_level,
            dst_layer,
            dst_is_3d,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        ),
    ];
    let pc_words = [dst_w, dst_h];
    let pc_bytes: [u8; 8] = [
        pc_words[0].to_le_bytes()[0],
        pc_words[0].to_le_bytes()[1],
        pc_words[0].to_le_bytes()[2],
        pc_words[0].to_le_bytes()[3],
        pc_words[1].to_le_bytes()[0],
        pc_words[1].to_le_bytes()[1],
        pc_words[1].to_le_bytes()[2],
        pc_words[1].to_le_bytes()[3],
    ];
    let groups_x = dst_w.div_ceil(8).max(1);
    let groups_y = dst_h.div_ceil(8).max(1);
    let sets = [ds];
    // SAFETY: `cmd` is recording outside a render pass; pipeline and descriptors are live.
    unsafe {
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &pre_barriers,
        );
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &sets, &[]);
        dev.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc_bytes);
        dev.cmd_dispatch(cmd, groups_x, groups_y, 1);
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &post_barriers,
        );
    }
    rec.clear_bound_compute_pipeline();
    rec.note_command(device)
}
