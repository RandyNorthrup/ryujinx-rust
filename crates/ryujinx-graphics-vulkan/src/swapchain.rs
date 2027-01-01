// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The on-screen present path: a real `VK_KHR_swapchain` over either a native
//! window surface (`winit` / `raw-window-handle`) or a `VK_EXT_headless_surface`.
//!
//! [`VulkanSwapchain`] manages swapchain creation, resizing/recreation, `VSync`
//! present-mode selection, color-space passthrough, and presenting rendered
//! images with full crop, horizontal/vertical flip, aspect-ratio
//! letterboxing/pillarboxing, black border clear, and RGBA/BGRA hardware blit
//! conversion via `vkCmdBlitImage` (plus verbatim `vkCmdCopyImage` when called
//! through [`present`](VulkanSwapchain::present)).
//!
//! Mirrors the swapchain half of C# `Ryujinx.Graphics.Vulkan.Window`.

use std::ffi::CStr;
use std::sync::Arc;

use ash::vk;
use ryujinx_graphics_gal::{ImageCrop, VSyncMode};

use crate::checkpoints::CheckpointKind;
use crate::device::{VulkanDevice, VulkanError};
use crate::hud::{HUD_HEIGHT, HUD_WIDTH};
use crate::loading_splash::{
    PROBE_HEIGHT, PROBE_WIDTH, SPLASH_HEIGHT, SPLASH_WIDTH, is_frame_non_blank_rgba,
};
use crate::shaders::{FXAA_VERT_SPV, PRESENT_BLIT_FRAG_SPV};
use crate::texture::ImageLayoutCell;

type SwapchainImageTargets = (Vec<vk::ImageView>, Vec<vk::Framebuffer>, Vec<vk::Semaphore>);

/// Size of one HUD frame in RGBA8 bytes.
const HUD_BYTES: usize = (HUD_WIDTH * HUD_HEIGHT * 4) as usize;

/// Distance between the HUD staging buffer's frames. A multiple of the largest
/// `nonCoherentAtomSize` Vulkan permits (256), so flushing one frame's range
/// never touches a neighbour the GPU is reading.
const HUD_STAGING_STRIDE: usize = HUD_BYTES.next_multiple_of(256);

/// Size of one boot loading splash frame in RGBA8 bytes.
const SPLASH_BYTES: usize = (SPLASH_WIDTH * SPLASH_HEIGHT * 4) as usize;
/// Stride between splash staging frames, aligned to 256 bytes.
const SPLASH_STAGING_STRIDE: usize = SPLASH_BYTES.next_multiple_of(256);
/// Size of the tiny downsampled blank-frame probe readback buffer in RGBA8 bytes.
const PROBE_BYTES: usize = (PROBE_WIDTH * PROBE_HEIGHT * 4) as usize;

/// Lazy GPU texture + triple-buffered staging buffer for the boot loading splash.
///
/// Created only while the loading splash is visible in windowed mode and
/// immediately destroyed once the first non-blank game frame renders (zero
/// lingering VRAM overhead during gameplay).
struct SplashGpuResources {
    image: vk::Image,
    image_alloc: crate::memory::Allocation,
    view: vk::ImageView,
    staging_buf: vk::Buffer,
    staging_alloc: crate::memory::Allocation,
}

impl SplashGpuResources {
    fn create(device: &VulkanDevice) -> Result<Self, VulkanError> {
        let (image, image_alloc) = device.create_image_2d(
            SPLASH_WIDTH,
            SPLASH_HEIGHT,
            1,
            vk::ImageType::TYPE_2D,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            1,
            1,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageCreateFlags::empty(),
        )?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        // SAFETY: `image` was created above on this device.
        let view = match unsafe { device.device().create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                device.destroy_image_alloc(image, image_alloc);
                return Err(e.into());
            }
        };
        let (staging_buf, staging_alloc) = match device.create_host_buffer(
            SPLASH_STAGING_STRIDE * ACQUIRE_SEM_COUNT,
            vk::BufferUsageFlags::TRANSFER_SRC,
            device.host_buffer_location(),
        ) {
            Ok(b) => b,
            Err(e) => {
                // SAFETY: `view` created above and unused.
                unsafe { device.device().destroy_image_view(view, None) };
                device.destroy_image_alloc(image, image_alloc);
                return Err(e);
            }
        };
        Ok(Self {
            image,
            image_alloc,
            view,
            staging_buf,
            staging_alloc,
        })
    }

    fn write_staging(&mut self, device: &VulkanDevice, slot: usize, rgba: &[u8]) -> u64 {
        let start = slot * SPLASH_STAGING_STRIDE;
        if let Some(mapped) = self.staging_alloc.mapped_slice_mut() {
            mapped[start..start + SPLASH_BYTES].copy_from_slice(&rgba[..SPLASH_BYTES]);
        }
        device.flush_allocation(&self.staging_alloc, start as u64, SPLASH_BYTES as u64);
        start as u64
    }

    fn destroy(self, device: &VulkanDevice) {
        // SAFETY: caller ensured in-flight splash submissions retired before destruction.
        unsafe { device.device().destroy_image_view(self.view, None) };
        device.destroy_image_alloc(self.image, self.image_alloc);
        device.destroy_buffer_alloc(self.staging_buf, self.staging_alloc);
    }
}

/// Tiny `32x18` GPU-to-CPU probe resources used only during boot to distinguish
/// solid-white/solid-black blank frames from real game visuals.
struct ProbeGpuResources {
    image: vk::Image,
    image_alloc: crate::memory::Allocation,
    buf: vk::Buffer,
    buf_alloc: crate::memory::Allocation,
}

impl ProbeGpuResources {
    fn create(device: &VulkanDevice) -> Result<Self, VulkanError> {
        let (image, image_alloc) = device.create_image_2d(
            PROBE_WIDTH,
            PROBE_HEIGHT,
            1,
            vk::ImageType::TYPE_2D,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
            1,
            1,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageCreateFlags::empty(),
        )?;
        let (buf, buf_alloc) = match device.create_host_buffer(
            PROBE_BYTES,
            vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuToCpu,
        ) {
            Ok(b) => b,
            Err(e) => {
                device.destroy_image_alloc(image, image_alloc);
                return Err(e);
            }
        };
        Ok(Self {
            image,
            image_alloc,
            buf,
            buf_alloc,
        })
    }

    fn destroy(self, device: &VulkanDevice) {
        device.destroy_image_alloc(self.image, self.image_alloc);
        device.destroy_buffer_alloc(self.buf, self.buf_alloc);
    }
}

/// Lazy GPU texture + host-visible staging buffer for the in-window performance HUD.
///
/// The staging buffer holds one HUD frame per [`PresentResources::acquire_sems`]
/// slot. A slot is only reused after its previous submission has retired, so the
/// CPU never writes a frame the GPU may still be copying from.
struct HudGpuResources {
    image: vk::Image,
    image_alloc: crate::memory::Allocation,
    view: vk::ImageView,
    staging_buf: vk::Buffer,
    staging_alloc: crate::memory::Allocation,
}

impl HudGpuResources {
    fn create(device: &VulkanDevice) -> Result<Self, VulkanError> {
        let (image, image_alloc) = device.create_image_2d(
            HUD_WIDTH,
            HUD_HEIGHT,
            1,
            vk::ImageType::TYPE_2D,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            1,
            1,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageCreateFlags::empty(),
        )?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        // SAFETY: `image` was created above on this device.
        let view = match unsafe { device.device().create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                device.destroy_image_alloc(image, image_alloc);
                return Err(e.into());
            }
        };
        let (staging_buf, staging_alloc) = match device.create_host_buffer(
            HUD_STAGING_STRIDE * ACQUIRE_SEM_COUNT,
            vk::BufferUsageFlags::TRANSFER_SRC,
            device.host_buffer_location(),
        ) {
            Ok(b) => b,
            Err(e) => {
                // SAFETY: `view` created above and unused.
                unsafe { device.device().destroy_image_view(view, None) };
                device.destroy_image_alloc(image, image_alloc);
                return Err(e);
            }
        };
        Ok(Self {
            image,
            image_alloc,
            view,
            staging_buf,
            staging_alloc,
        })
    }

    /// Write `rgba` into the staging frame of `slot` and make it visible to the
    /// GPU, returning its buffer offset. The slot's previous submission must have
    /// retired.
    fn write_staging(&mut self, device: &VulkanDevice, slot: usize, rgba: &[u8]) -> u64 {
        let start = slot * HUD_STAGING_STRIDE;
        if let Some(mapped) = self.staging_alloc.mapped_slice_mut() {
            mapped[start..start + HUD_BYTES].copy_from_slice(&rgba[..HUD_BYTES]);
        }
        // No-op on `HOST_COHERENT` memory.
        device.flush_allocation(&self.staging_alloc, start as u64, HUD_BYTES as u64);
        start as u64
    }

    fn destroy(self, device: &VulkanDevice) {
        // SAFETY: caller ensured `device_wait_idle` before tearing down HUD resources.
        unsafe { device.device().destroy_image_view(self.view, None) };
        device.destroy_image_alloc(self.image, self.image_alloc);
        device.destroy_buffer_alloc(self.staging_buf, self.staging_alloc);
    }
}

/// Number of recycled `acquire_next_image` semaphores kept in a ring (3 =
/// standard triple-buffered frame pacing: keeps CPU/GPU 100% pipelined without
/// letting unbounded mode build an 8-frame GPU backlog or staging-ring stalls).
const ACQUIRE_SEM_COUNT: usize = 3;

/// Cached Vulkan shader-blit presentation pipeline and per-image targets.
struct PresentResources {
    render_pass: vk::RenderPass,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    hud_pipeline: vk::Pipeline,
    hud_gpu: Option<HudGpuResources>,
    splash_gpu: Option<SplashGpuResources>,
    probe_gpu: Option<ProbeGpuResources>,
    linear_sampler: vk::Sampler,
    nearest_sampler: vk::Sampler,
    image_views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
    render_finished_sems: Vec<vk::Semaphore>,
    acquire_sems: [(vk::Semaphore, u64); ACQUIRE_SEM_COUNT],
    acquire_idx: usize,
}

impl PresentResources {
    #[allow(clippy::too_many_lines)]
    fn create(
        device: &VulkanDevice,
        images: &[vk::Image],
        format: vk::Format,
        extent: vk::Extent2D,
    ) -> Result<Self, VulkanError> {
        let dev = device.device();
        let attachment = vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::PRESENT_SRC_KHR);
        let color_ref = vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        let color_refs = [color_ref];
        let subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_refs);
        let dependency = vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
        let attachments = [attachment];
        let subpasses = [subpass];
        let dependencies = [dependency];
        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        // SAFETY: valid create info; destroyed on `PresentResources::destroy`.
        let render_pass = unsafe { dev.create_render_pass(&rp_info, None) }?;

        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT);
        let bindings = [binding];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: valid create info; destroyed on `PresentResources::destroy`.
        let set_layout = unsafe { dev.create_descriptor_set_layout(&dsl_info, None) }?;

        let set_layouts = [set_layout];
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(16);
        let push_ranges = [push_range];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        // SAFETY: valid create info; destroyed on `PresentResources::destroy`.
        let pipeline_layout = unsafe { dev.create_pipeline_layout(&pl_info, None) }?;

        let vert_info = vk::ShaderModuleCreateInfo::default().code(FXAA_VERT_SPV);
        let frag_info = vk::ShaderModuleCreateInfo::default().code(PRESENT_BLIT_FRAG_SPV);
        // SAFETY: embedded SPIR-V modules are valid Vulkan SPIR-V 1.0.
        let vert_mod = unsafe { dev.create_shader_module(&vert_info, None) }?;
        let frag_mod = match unsafe { dev.create_shader_module(&frag_info, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: `vert_mod` created above and unused.
                unsafe { dev.destroy_shader_module(vert_mod, None) };
                return Err(e.into());
            }
        };

        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert_mod)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_mod)
                .name(entry),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let color_blend_att = vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        let color_blend_atts = [color_blend_att];
        let color_blending =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_atts);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let gp_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending)
            .dynamic_state(&dynamic_state)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0);
        let hud_blend_att = vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        let hud_blend_atts = [hud_blend_att];
        let hud_blending =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&hud_blend_atts);
        let hud_gp_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&hud_blending)
            .dynamic_state(&dynamic_state)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0);
        // SAFETY: valid pipeline states referencing live shader modules, layout, and render pass.
        let pipeline_res = unsafe {
            dev.create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info, hud_gp_info], None)
        };
        // SAFETY: shader modules are no longer needed once pipeline creation returns.
        unsafe {
            dev.destroy_shader_module(frag_mod, None);
            dev.destroy_shader_module(vert_mod, None);
        }
        let pipelines = pipeline_res.map_err(|(_, e)| VulkanError::Vk(e))?;
        let pipeline = pipelines[0];
        let hud_pipeline = pipelines[1];

        let make_sampler = |filter: vk::Filter| -> Result<vk::Sampler, VulkanError> {
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(filter)
                .min_filter(filter)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            // SAFETY: valid sampler create info; destroyed in `PresentResources::destroy`.
            Ok(unsafe { dev.create_sampler(&info, None) }?)
        };
        let linear_sampler = make_sampler(vk::Filter::LINEAR)?;
        let nearest_sampler = make_sampler(vk::Filter::NEAREST)?;

        let (image_views, framebuffers, render_finished_sems) =
            Self::build_image_targets(dev, images, format, extent, render_pass)?;

        let mut acquire_sems = [(vk::Semaphore::null(), 0u64); ACQUIRE_SEM_COUNT];
        for slot in &mut acquire_sems {
            // SAFETY: valid semaphore create info; destroyed in `PresentResources::destroy`.
            let sem = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }?;
            *slot = (sem, 0);
        }

        // Suppress unused-import warning when `c"..."` literal is used.
        let _ = CStr::from_bytes_with_nul;

        Ok(Self {
            render_pass,
            set_layout,
            pipeline_layout,
            pipeline,
            hud_pipeline,
            hud_gpu: None,
            splash_gpu: None,
            probe_gpu: None,
            linear_sampler,
            nearest_sampler,
            image_views,
            framebuffers,
            render_finished_sems,
            acquire_sems,
            acquire_idx: 0,
        })
    }

    fn build_image_targets(
        dev: &ash::Device,
        images: &[vk::Image],
        format: vk::Format,
        extent: vk::Extent2D,
        render_pass: vk::RenderPass,
    ) -> Result<SwapchainImageTargets, VulkanError> {
        let mut image_views = Vec::with_capacity(images.len());
        let mut framebuffers = Vec::with_capacity(images.len());
        let mut render_finished_sems = Vec::with_capacity(images.len());
        for &img in images {
            let view_info = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                );
            // SAFETY: `img` is a live swapchain image of `format`.
            let view = unsafe { dev.create_image_view(&view_info, None) }?;
            image_views.push(view);

            let views = [view];
            let fb_info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&views)
                .width(extent.width.max(1))
                .height(extent.height.max(1))
                .layers(1);
            // SAFETY: `render_pass` and `view` are live and compatible.
            let fb = unsafe { dev.create_framebuffer(&fb_info, None) }?;
            framebuffers.push(fb);

            // SAFETY: valid semaphore create info; destroyed on rebuild/drop.
            let sem = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }?;
            render_finished_sems.push(sem);
        }
        Ok((image_views, framebuffers, render_finished_sems))
    }

    fn destroy_image_targets(&mut self, dev: &ash::Device) {
        // SAFETY: caller ensured `device_wait_idle` before destroying per-image targets.
        unsafe {
            for fb in self.framebuffers.drain(..) {
                dev.destroy_framebuffer(fb, None);
            }
            for v in self.image_views.drain(..) {
                dev.destroy_image_view(v, None);
            }
            for s in self.render_finished_sems.drain(..) {
                dev.destroy_semaphore(s, None);
            }
        }
    }

    fn destroy(&mut self, device: &VulkanDevice) {
        let dev = device.device();
        if let Some(hud_gpu) = self.hud_gpu.take() {
            hud_gpu.destroy(device);
        }
        if let Some(splash_gpu) = self.splash_gpu.take() {
            splash_gpu.destroy(device);
        }
        if let Some(probe_gpu) = self.probe_gpu.take() {
            probe_gpu.destroy(device);
        }
        self.destroy_image_targets(dev);
        // SAFETY: caller ensured `device_wait_idle` before destroying pipeline resources.
        unsafe {
            for (sem, sub) in &mut self.acquire_sems {
                if *sem != vk::Semaphore::null() {
                    dev.destroy_semaphore(*sem, None);
                    *sem = vk::Semaphore::null();
                    *sub = 0;
                }
            }
            dev.destroy_sampler(self.linear_sampler, None);
            dev.destroy_sampler(self.nearest_sampler, None);
            dev.destroy_pipeline(self.hud_pipeline, None);
            dev.destroy_pipeline(self.pipeline, None);
            dev.destroy_pipeline_layout(self.pipeline_layout, None);
            dev.destroy_descriptor_set_layout(self.set_layout, None);
            dev.destroy_render_pass(self.render_pass, None);
        }
    }
}

/// Source and destination blit coordinates in pixels, plus whether letterboxing
/// leaves uncovered border pixels that must be cleared to black.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresentRegions {
    /// Source crop X0 (pixels).
    pub src_x0: i32,
    /// Source crop Y0 (pixels).
    pub src_y0: i32,
    /// Source crop X1 (pixels).
    pub src_x1: i32,
    /// Source crop Y1 (pixels).
    pub src_y1: i32,
    /// Destination blit X0 (pixels; may exceed `dst_x1` when `flip_x` is set).
    pub dst_x0: i32,
    /// Destination blit Y0 (pixels; may exceed `dst_y1` when `flip_y` is set).
    pub dst_y0: i32,
    /// Destination blit X1 (pixels).
    pub dst_x1: i32,
    /// Destination blit Y1 (pixels).
    pub dst_y1: i32,
    /// Whether letterbox/pillarbox padding requires clearing the swapchain image.
    pub needs_clear: bool,
}

/// Compute source crop and destination aspect-preserved / flipped blit bounds.
///
/// Mirrors C# `Ryujinx.Graphics.Vulkan.Window.Present` (`Window.cs:366-423`).
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::similar_names
)]
pub fn compute_present_regions(
    src_extent: vk::Extent2D,
    dst_extent: vk::Extent2D,
    crop: ImageCrop,
) -> PresentRegions {
    let sw = (src_extent.width.max(1)) as i32;
    let sh = (src_extent.height.max(1)) as i32;
    let dw = (dst_extent.width.max(1)) as i32;
    let dh = (dst_extent.height.max(1)) as i32;

    let (src_x0, src_x1) = if crop.left == 0 && crop.right == 0 {
        (0, sw)
    } else {
        let l = crop.left.clamp(0, sw);
        let r = crop.right.clamp(0, sw);
        if l == r { (0, sw) } else { (l, r) }
    };

    let (src_y0, src_y1) = if crop.top == 0 && crop.bottom == 0 {
        (0, sh)
    } else {
        let t = crop.top.clamp(0, sh);
        let b = crop.bottom.clamp(0, sh);
        if t == b { (0, sh) } else { (t, b) }
    };

    let dw_f = dw as f32;
    let dh_f = dh as f32;
    let aspect_valid = crop.aspect_ratio_x > 0.0 && crop.aspect_ratio_y > 0.0;
    let ratio_x = if crop.is_stretched || !aspect_valid {
        1.0
    } else {
        (dh_f * crop.aspect_ratio_x / (dw_f * crop.aspect_ratio_y)).min(1.0)
    };
    let ratio_y = if crop.is_stretched || !aspect_valid {
        1.0
    } else {
        (dw_f * crop.aspect_ratio_y / (dh_f * crop.aspect_ratio_x)).min(1.0)
    };

    let out_w = ((dw_f * ratio_x) as i32).clamp(1, dw);
    let out_h = ((dh_f * ratio_y) as i32).clamp(1, dh);
    let pad_x = (dw - out_w) / 2;
    let pad_y = (dh - out_h) / 2;

    let (dst_x0, dst_x1) = if crop.flip_x {
        (dw - pad_x, pad_x)
    } else {
        (pad_x, dw - pad_x)
    };

    let (dst_y0, dst_y1) = if crop.flip_y {
        (dh - pad_y, pad_y)
    } else {
        (pad_y, dh - pad_y)
    };

    PresentRegions {
        src_x0,
        src_y0,
        src_x1,
        src_y1,
        dst_x0,
        dst_y0,
        dst_x1,
        dst_y1,
        needs_clear: pad_x > 0 || pad_y > 0,
    }
}

/// A swapchain bound to either a headless surface or a native window surface,
/// with full crop/flip/aspect-ratio blit presentation.
pub struct VulkanSwapchain {
    device: Arc<VulkanDevice>,
    surface_fn: ash::khr::surface::Instance,
    swapchain_fn: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
    present_mode: vk::PresentModeKHR,
    vsync_mode: VSyncMode,
    color_space_passthrough: bool,
    supports_storage: bool,
    present_res: PresentResources,
}

impl VulkanSwapchain {
    /// Create a swapchain of (at least) `width`x`height` on a fresh headless
    /// surface (`VK_EXT_headless_surface`).
    ///
    /// # Errors
    ///
    /// [`VulkanError::SwapchainUnsupported`] if the device lacks swapchain or
    /// headless-surface support; otherwise [`VulkanError::Vk`] on a failed
    /// Vulkan call.
    pub fn new(device: Arc<VulkanDevice>, width: u32, height: u32) -> Result<Self, VulkanError> {
        if !device.swapchain_supported() || !device.headless_surface_supported() {
            return Err(VulkanError::SwapchainUnsupported(
                "VK_KHR_swapchain / VK_EXT_headless_surface not enabled".to_owned(),
            ));
        }
        let headless_fn =
            ash::ext::headless_surface::Instance::new(device.entry(), device.instance());
        // SAFETY: valid (empty) create info; ownership transfers into `from_owned_surface`.
        let surface = unsafe {
            headless_fn.create_headless_surface(&vk::HeadlessSurfaceCreateInfoEXT::default(), None)
        }?;

        Self::from_owned_surface(device, surface, width, height, VSyncMode::Switch, false)
    }

    /// Create a swapchain on an already-created `VkSurfaceKHR`, taking ownership
    /// of `surface` (which will be destroyed on drop or creation failure).
    ///
    /// # Errors
    ///
    /// [`VulkanError::SwapchainUnsupported`] if the device lacks swapchain
    /// support or the surface exposes no usable format; otherwise
    /// [`VulkanError::Vk`] on a failed Vulkan call.
    pub fn from_owned_surface(
        device: Arc<VulkanDevice>,
        surface: vk::SurfaceKHR,
        width: u32,
        height: u32,
        vsync_mode: VSyncMode,
        color_space_passthrough: bool,
    ) -> Result<Self, VulkanError> {
        let entry = device.entry();
        let instance = device.instance();
        let surface_fn = ash::khr::surface::Instance::new(entry, instance);
        let swapchain_fn = ash::khr::swapchain::Device::new(instance, device.device());

        if !device.swapchain_supported() {
            // SAFETY: caller transferred ownership of `surface`.
            unsafe { surface_fn.destroy_surface(surface, None) };
            return Err(VulkanError::SwapchainUnsupported(
                "VK_KHR_swapchain / VK_KHR_surface not enabled".to_owned(),
            ));
        }

        match Self::build(
            &device,
            &surface_fn,
            &swapchain_fn,
            surface,
            vk::SwapchainKHR::null(),
            width.max(1),
            height.max(1),
            vsync_mode,
            color_space_passthrough,
        ) {
            Ok(built) => {
                let present_res = match PresentResources::create(
                    &device,
                    &built.images,
                    built.format,
                    built.extent,
                ) {
                    Ok(res) => res,
                    Err(e) => {
                        // SAFETY: newly created swapchain and owned surface have no in-flight work.
                        unsafe {
                            swapchain_fn.destroy_swapchain(built.swapchain, None);
                            surface_fn.destroy_surface(surface, None);
                        }
                        return Err(e);
                    }
                };
                Ok(Self {
                    device,
                    surface_fn,
                    swapchain_fn,
                    surface,
                    swapchain: built.swapchain,
                    images: built.images,
                    format: built.format,
                    extent: built.extent,
                    present_mode: built.present_mode,
                    vsync_mode,
                    color_space_passthrough,
                    supports_storage: built.supports_storage,
                    present_res,
                })
            }
            Err(e) => {
                // SAFETY: `surface` is owned here and no swapchain references it.
                unsafe { surface_fn.destroy_surface(surface, None) };
                Err(e)
            }
        }
    }

    /// Recreate the swapchain on the existing surface with updated dimensions,
    /// `VSync` mode, or color-space passthrough setting.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if swapchain recreation fails.
    pub fn recreate(
        &mut self,
        width: u32,
        height: u32,
        vsync_mode: VSyncMode,
        color_space_passthrough: bool,
    ) -> Result<(), VulkanError> {
        let device = self.device.device();
        // SAFETY: wait for any in-flight present before retiring the old swapchain.
        unsafe { device.device_wait_idle() }?;

        let old = self.swapchain;
        let built = Self::build(
            &self.device,
            &self.surface_fn,
            &self.swapchain_fn,
            self.surface,
            old,
            width.max(1),
            height.max(1),
            vsync_mode,
            color_space_passthrough,
        )?;
        // SAFETY: `old` has been retired by `create_swapchain` with `old_swapchain(old)`
        // and the device was waited idle.
        unsafe { self.swapchain_fn.destroy_swapchain(old, None) };

        if built.format == self.format {
            self.present_res.destroy_image_targets(device);
            let (views, fbs, sems) = PresentResources::build_image_targets(
                device,
                &built.images,
                built.format,
                built.extent,
                self.present_res.render_pass,
            )?;
            self.present_res.image_views = views;
            self.present_res.framebuffers = fbs;
            self.present_res.render_finished_sems = sems;
            for (_, sub) in &mut self.present_res.acquire_sems {
                *sub = 0;
            }
        } else {
            self.present_res.destroy(&self.device);
            self.present_res =
                PresentResources::create(&self.device, &built.images, built.format, built.extent)?;
        }

        self.swapchain = built.swapchain;
        self.images = built.images;
        self.format = built.format;
        self.extent = built.extent;
        self.present_mode = built.present_mode;
        self.vsync_mode = vsync_mode;
        self.color_space_passthrough = color_space_passthrough;
        self.supports_storage = built.supports_storage;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        device: &VulkanDevice,
        surface_fn: &ash::khr::surface::Instance,
        swapchain_fn: &ash::khr::swapchain::Device,
        surface: vk::SurfaceKHR,
        old_swapchain: vk::SwapchainKHR,
        width: u32,
        height: u32,
        vsync_mode: VSyncMode,
        color_space_passthrough: bool,
    ) -> Result<BuiltSwapchain, VulkanError> {
        let physical_device = device.physical_device();
        let qfi = device.queue_family_index();
        // SAFETY: `physical_device`/`surface` belong to this instance.
        let supported = unsafe {
            surface_fn.get_physical_device_surface_support(physical_device, qfi, surface)
        }?;
        if !supported {
            return Err(VulkanError::SwapchainUnsupported(
                "graphics queue family cannot present to the surface".to_owned(),
            ));
        }
        // SAFETY: as above.
        let caps = unsafe {
            surface_fn.get_physical_device_surface_capabilities(physical_device, surface)
        }?;
        // SAFETY: as above.
        let formats =
            unsafe { surface_fn.get_physical_device_surface_formats(physical_device, surface) }?;
        // SAFETY: as above.
        let present_modes = unsafe {
            surface_fn.get_physical_device_surface_present_modes(physical_device, surface)
        }?;

        if !caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_DST)
        {
            return Err(VulkanError::SwapchainUnsupported(
                "surface does not support TRANSFER_DST on swapchain images".to_owned(),
            ));
        }
        let mut usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_SRC)
        {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        let supports_storage = caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::STORAGE);
        if supports_storage {
            usage |= vk::ImageUsageFlags::STORAGE;
        }

        let surface_format = choose_format(&formats, color_space_passthrough)?;
        let present_mode = choose_present_mode(&present_modes, vsync_mode);
        let extent = choose_extent(&caps, width, height);
        let min_desired = caps.min_image_count.saturating_add(1).max(3);
        let image_count = if caps.max_image_count == 0 {
            min_desired
        } else {
            min_desired.min(caps.max_image_count)
        };
        let composite_alpha = choose_composite_alpha(caps.supported_composite_alpha);

        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(surface_format.format)
            .image_color_space(surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        // SAFETY: valid create info; the swapchain is owned and destroyed on drop/recreate.
        let swapchain = unsafe { swapchain_fn.create_swapchain(&create_info, None) }?;
        // SAFETY: `swapchain` was just created on this device.
        let images = unsafe { swapchain_fn.get_swapchain_images(swapchain) }?;
        Ok(BuiltSwapchain {
            swapchain,
            images,
            format: surface_format.format,
            extent,
            present_mode,
            supports_storage,
        })
    }

    /// The swapchain image format.
    #[must_use]
    pub const fn format(&self) -> vk::Format {
        self.format
    }

    /// The swapchain image extent.
    pub const fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// Current `VSync` mode configured on this swapchain.
    #[must_use]
    pub const fn vsync_mode(&self) -> VSyncMode {
        self.vsync_mode
    }

    /// Whether color-space passthrough is enabled on this swapchain.
    #[must_use]
    pub const fn color_space_passthrough(&self) -> bool {
        self.color_space_passthrough
    }

    /// Number of swapchain images.
    #[must_use]
    pub fn image_count(&self) -> usize {
        self.images.len()
    }

    /// Whether swapchain images support `VK_IMAGE_USAGE_STORAGE_BIT`.
    #[must_use]
    pub const fn supports_storage(&self) -> bool {
        self.supports_storage
    }

    /// Present `source` verbatim (a `TRANSFER_SRC`-capable color image currently
    /// in `source_layout`, sized to [`extent`](Self::extent)): acquire a
    /// swapchain image, copy the frame in, transition to `PRESENT_SRC`, and
    /// present. Returns the presented image index.
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if acquisition, submission, or present fails.
    pub fn present(
        &self,
        source: vk::Image,
        source_layout: vk::ImageLayout,
    ) -> Result<u32, VulkanError> {
        self.present_inner(source, source_layout, TransferMode::VerbatimCopy, None)
    }

    /// Present `source` verbatim and additionally read the presented swapchain
    /// image's pixels back to host memory (for verification).
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if any step fails.
    ///
    /// # Panics
    ///
    /// Panics if the host readback allocation is not mapped.
    pub fn present_and_read_back(
        &self,
        source: vk::Image,
        source_layout: vk::ImageLayout,
    ) -> Result<(u32, Vec<u8>), VulkanError> {
        self.present_with_readback(source, source_layout, TransferMode::VerbatimCopy)
    }

    /// Present `source` (of size `src_extent`) into the swapchain with full
    /// `ImageCrop` (crop, flip X/Y, aspect-ratio letterboxing, black border
    /// clear, and linear/nearest hardware `vkCmdBlitImage` with RGBA/BGRA
    /// conversion).
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if acquisition, submission, or present fails.
    pub fn present_cropped(
        &self,
        source: vk::Image,
        source_layout: vk::ImageLayout,
        src_extent: vk::Extent2D,
        crop: ImageCrop,
        linear_filter: bool,
    ) -> Result<u32, VulkanError> {
        let regions = compute_present_regions(src_extent, self.extent, crop);
        let filter = if linear_filter {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        self.present_inner(
            source,
            source_layout,
            TransferMode::Blit { regions, filter },
            None,
        )
    }

    /// Present `source` with full `ImageCrop` blit and read back the presented
    /// swapchain image's pixels to host memory (used for screenshots and
    /// integration verification).
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if any step fails.
    ///
    /// # Panics
    ///
    /// Panics if the host readback allocation is not mapped.
    pub fn present_cropped_and_read_back(
        &self,
        source: vk::Image,
        source_layout: vk::ImageLayout,
        src_extent: vk::Extent2D,
        crop: ImageCrop,
        linear_filter: bool,
    ) -> Result<(u32, Vec<u8>), VulkanError> {
        let regions = compute_present_regions(src_extent, self.extent, crop);
        let filter = if linear_filter {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        self.present_with_readback(
            source,
            source_layout,
            TransferMode::Blit { regions, filter },
        )
    }

    /// Pipelined, zero-stall shader presentation: samples `source_view` (which
    /// interprets sRGB guest framebuffers as raw `UNORM` bytes so no double
    /// sRGB linearization occurs) through a fullscreen triangle pass into the
    /// swapchain framebuffer, synchronized purely with GPU semaphores.
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if acquisition, submission, or present fails.
    pub fn present_view_cropped(
        &mut self,
        source: vk::Image,
        source_view: vk::ImageView,
        source_layout: vk::ImageLayout,
        src_extent: vk::Extent2D,
        crop: ImageCrop,
        linear_filter: bool,
    ) -> Result<u32, VulkanError> {
        self.present_view_cropped_with_hud(
            source,
            source_view,
            source_layout,
            src_extent,
            crop,
            linear_filter,
            None,
        )
    }

    /// Releases temporary boot loading splash and blank-frame probe GPU
    /// resources once the first real game frame is visible.
    pub fn release_splash_resources(&mut self) {
        if self.present_res.splash_gpu.is_none() && self.present_res.probe_gpu.is_none() {
            return;
        }
        for &(_, sid) in &self.present_res.acquire_sems {
            if sid != 0 {
                let _ = self.device.wait_submission(sid);
            }
        }
        if let Some(splash_gpu) = self.present_res.splash_gpu.take() {
            splash_gpu.destroy(&self.device);
        }
        if let Some(probe_gpu) = self.present_res.probe_gpu.take() {
            probe_gpu.destroy(&self.device);
        }
    }

    /// Presents a `SPLASH_WIDTH x SPLASH_HEIGHT` RGBA8 loading splash directly
    /// onto the swapchain (letterboxed to 16:9 with linear filtering).
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if acquisition, upload, submission, or present fails.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn present_rgba_splash(&mut self, rgba: &[u8]) -> Result<u32, VulkanError> {
        if rgba.len() < SPLASH_BYTES {
            return Ok(0);
        }
        let sem_slot = self.present_res.acquire_idx;
        let (acquire_sem, last_sub_id) = self.present_res.acquire_sems[sem_slot];
        if last_sub_id != 0 {
            self.device.wait_submission(last_sub_id)?;
        }

        let splash_gpu = match self.present_res.splash_gpu.take() {
            Some(g) => g,
            None => SplashGpuResources::create(&self.device)?,
        };
        let splash_gpu = self.present_res.splash_gpu.insert(splash_gpu);
        let staging_offset = splash_gpu.write_staging(&self.device, sem_slot, rgba);
        let splash_img = splash_gpu.image;
        let splash_view = splash_gpu.view;
        let splash_staging = splash_gpu.staging_buf;

        // SAFETY: `acquire_sem` is unsignaled and unused by any in-flight work.
        let (index, _suboptimal) = unsafe {
            self.swapchain_fn.acquire_next_image(
                self.swapchain,
                u64::MAX,
                acquire_sem,
                vk::Fence::null(),
            )
        }?;

        let idx = index as usize;
        let framebuffer = self.present_res.framebuffers[idx];
        let render_finished_sem = self.present_res.render_finished_sems[idx];
        let render_pass = self.present_res.render_pass;
        let set_layout = self.present_res.set_layout;
        let pipeline_layout = self.present_res.pipeline_layout;
        let pipeline = self.present_res.pipeline;
        let sampler = self.present_res.linear_sampler;
        let extent = self.extent;

        let crop = ImageCrop {
            left: 0,
            right: i32::try_from(SPLASH_WIDTH).unwrap_or(i32::MAX),
            top: 0,
            bottom: i32::try_from(SPLASH_HEIGHT).unwrap_or(i32::MAX),
            flip_x: false,
            flip_y: false,
            is_stretched: false,
            aspect_ratio_x: 16.0,
            aspect_ratio_y: 9.0,
        };
        let regions = compute_present_regions(
            vk::Extent2D {
                width: SPLASH_WIDTH,
                height: SPLASH_HEIGHT,
            },
            extent,
            crop,
        );
        let vp_x = regions.dst_x0.min(regions.dst_x1).max(0) as f32;
        let vp_y = regions.dst_y0.min(regions.dst_y1).max(0) as f32;
        let vp_w = (regions.dst_x1 - regions.dst_x0).abs().max(1) as f32;
        let vp_h = (regions.dst_y1 - regions.dst_y0).abs().max(1) as f32;

        let wait_sems = [acquire_sem];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let signal_sems = [render_finished_sem];
        let sub_id = self.device.submit_present_pass(
            set_layout,
            false,
            &wait_sems,
            &wait_stages,
            &signal_sems,
            |dev, cmd, ds, _| {
                let img_info = vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(splash_view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                let img_infos = [img_info];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_infos);
                let copy = vk::BufferImageCopy::default()
                    .buffer_offset(staging_offset)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: SPLASH_WIDTH,
                        height: SPLASH_HEIGHT,
                        depth: 1,
                    });
                let clear_vals = [vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.035, 0.055, 0.102, 1.0],
                    },
                }];
                let rp_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent,
                    })
                    .clear_values(&clear_vals);
                let viewport = vk::Viewport {
                    x: vp_x,
                    y: vp_y,
                    width: vp_w,
                    height: vp_h,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                let scissor = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                };
                let uv_bytes = f32x4_ne_bytes([0.0, 0.0, 1.0, 1.0]);
                // SAFETY: all handles are live on `dev`; `cmd` is recording outside a render pass.
                unsafe {
                    dev.update_descriptor_sets(&[write], &[]);
                    barrier_stage(
                        dev,
                        cmd,
                        splash_img,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        1,
                        1,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                    );
                    dev.cmd_copy_buffer_to_image(
                        cmd,
                        splash_staging,
                        splash_img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[copy],
                    );
                    barrier_stage(
                        dev,
                        cmd,
                        splash_img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        1,
                        1,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    );
                    dev.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        pipeline_layout,
                        0,
                        &[ds],
                        &[],
                    );
                    dev.cmd_set_viewport(cmd, 0, &[viewport]);
                    dev.cmd_set_scissor(cmd, 0, &[scissor]);
                    dev.cmd_push_constants(
                        cmd,
                        pipeline_layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        &uv_bytes,
                    );
                    dev.cmd_draw(cmd, 3, 1, 0, 0);
                    dev.cmd_end_render_pass(cmd);
                }
            },
        )?;

        self.present_res.acquire_sems[sem_slot].1 = sub_id.unwrap_or(0);
        self.present_res.acquire_idx = (sem_slot + 1) % ACQUIRE_SEM_COUNT;

        let swapchains = [self.swapchain];
        let indices = [index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&signal_sems)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let present_res = {
            let _rec = self.device.recorder();
            // SAFETY: `render_finished_sem` is signaled by `submit_present_pass`,
            // and `_rec` enforces exclusive external synchronization on `queue()`.
            unsafe {
                self.swapchain_fn
                    .queue_present(self.device.queue(), &present_info)
            }
        };
        present_res.inspect_err(|&err| self.device.note_device_lost(err, "queue_present"))?;
        Ok(index)
    }

    /// Downsamples `source` to a tiny `32x18` RGBA8 probe via linear blit and
    /// returns `true` if the frame contains real visual content (not a solid
    /// white/black/flat blank boot screen).
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if probe allocation or submission fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn probe_texture_is_non_blank(
        &mut self,
        source: vk::Image,
        source_layout_cell: &ImageLayoutCell,
        post_layout: vk::ImageLayout,
        src_extent: vk::Extent2D,
        base_level: u32,
        base_layer: u32,
        is_3d: bool,
    ) -> Result<bool, VulkanError> {
        let source_layout = source_layout_cell.get();
        if source_layout == vk::ImageLayout::UNDEFINED {
            return Ok(false);
        }
        let _ = self.device.flush();

        let probe_gpu = match self.present_res.probe_gpu.take() {
            Some(p) => p,
            None => ProbeGpuResources::create(&self.device)?,
        };
        let probe_gpu = self.present_res.probe_gpu.insert(probe_gpu);
        let probe_img = probe_gpu.image;
        let probe_buf = probe_gpu.buf;

        let effective_post_layout = if post_layout == vk::ImageLayout::UNDEFINED {
            vk::ImageLayout::GENERAL
        } else {
            post_layout
        };
        let dev = self.device.device();
        let src_w = i32::try_from(src_extent.width.max(1)).unwrap_or(1);
        let src_h = i32::try_from(src_extent.height.max(1)).unwrap_or(1);
        let src_layer = if is_3d { 0 } else { base_layer };
        let src_z0 = if is_3d {
            i32::try_from(base_layer).unwrap_or(0)
        } else {
            0
        };
        let src_z1 = src_z0.saturating_add(1);
        let dst_w = i32::try_from(PROBE_WIDTH).unwrap_or(32);
        let dst_h = i32::try_from(PROBE_HEIGHT).unwrap_or(18);
        let blit = vk::ImageBlit {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: base_level,
                base_array_layer: src_layer,
                layer_count: 1,
            },
            src_offsets: [
                vk::Offset3D {
                    x: 0,
                    y: 0,
                    z: src_z0,
                },
                vk::Offset3D {
                    x: src_w,
                    y: src_h,
                    z: src_z1,
                },
            ],
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            dst_offsets: [
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: dst_w,
                    y: dst_h,
                    z: 1,
                },
            ],
        };
        let copy = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: PROBE_WIDTH,
                height: PROBE_HEIGHT,
                depth: 1,
            });

        self.device.one_time_submit(|cmd| {
            // SAFETY: single-threaded recording on a valid one-time command buffer.
            unsafe {
                barrier_all_subresources(
                    dev,
                    cmd,
                    source,
                    source_layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                barrier(
                    dev,
                    cmd,
                    probe_img,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
                dev.cmd_blit_image(
                    cmd,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    probe_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[blit],
                    vk::Filter::LINEAR,
                );
                barrier(
                    dev,
                    cmd,
                    probe_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                dev.cmd_copy_image_to_buffer(
                    cmd,
                    probe_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    probe_buf,
                    &[copy],
                );
                barrier_all_subresources(
                    dev,
                    cmd,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    effective_post_layout,
                );
            }
        })?;
        source_layout_cell.set(effective_post_layout);

        let non_blank = probe_gpu.buf_alloc.mapped_ptr().is_some_and(|ptr| {
            // SAFETY: `one_time_submit` waited for completion before returning;
            // `buf_alloc` is `GpuToCpu` host-mapped of at least `PROBE_BYTES`.
            let bytes =
                unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), PROBE_BYTES) };
            is_frame_non_blank_rgba(bytes)
        });
        Ok(non_blank)
    }

    /// Pipelined shader presentation with optional RGBA8 performance HUD
    /// overlay (`HUD_WIDTH x HUD_HEIGHT`) alpha-blended in the top-left corner.
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if acquisition, upload, submission, or present fails.
    #[allow(clippy::too_many_arguments)]
    pub fn present_view_cropped_with_hud(
        &mut self,
        source: vk::Image,
        source_view: vk::ImageView,
        source_layout: vk::ImageLayout,
        src_extent: vk::Extent2D,
        crop: ImageCrop,
        linear_filter: bool,
        hud_rgba: Option<&[u8]>,
    ) -> Result<u32, VulkanError> {
        let regions = compute_present_regions(src_extent, self.extent, crop);
        self.present_shader_inner(
            source,
            source_view,
            source_layout,
            1,
            1,
            vk::ImageLayout::GENERAL,
            None,
            src_extent,
            regions,
            linear_filter,
            hud_rgba,
            None,
        )
    }

    /// Pipelined shader presentation synchronized with `source`'s tracked
    /// [`ImageLayoutCell`], covering all backing subresources and leaving
    /// `source` in `post_layout` (`SHADER_READ_ONLY_OPTIMAL` or `GENERAL`).
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if acquisition, upload, submission, or present fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn present_view_cropped_with_hud_and_layout(
        &mut self,
        source: vk::Image,
        source_view: vk::ImageView,
        source_layout_cell: &ImageLayoutCell,
        post_layout: vk::ImageLayout,
        src_extent: vk::Extent2D,
        crop: ImageCrop,
        linear_filter: bool,
        hud_rgba: Option<&[u8]>,
    ) -> Result<u32, VulkanError> {
        let regions = compute_present_regions(src_extent, self.extent, crop);
        let (levels, layers) = source_layout_cell.backing_subresource_counts();
        self.present_shader_inner(
            source,
            source_view,
            source_layout_cell.get(),
            levels,
            layers,
            post_layout,
            Some(source_layout_cell),
            src_extent,
            regions,
            linear_filter,
            hud_rgba,
            None,
        )
    }

    /// Shader-blit presentation with synchronous host readback of the presented
    /// swapchain pixels (for `F8` screenshots and visual verification tests).
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if any step fails.
    ///
    /// # Panics
    ///
    /// Panics if the host readback allocation is not mapped.
    pub fn present_view_cropped_and_read_back(
        &mut self,
        source: vk::Image,
        source_view: vk::ImageView,
        source_layout: vk::ImageLayout,
        src_extent: vk::Extent2D,
        crop: ImageCrop,
        linear_filter: bool,
    ) -> Result<(u32, Vec<u8>), VulkanError> {
        self.present_view_cropped_and_read_back_with_hud(
            source,
            source_view,
            source_layout,
            src_extent,
            crop,
            linear_filter,
            None,
        )
    }

    /// Shader-blit presentation with optional HUD overlay and synchronous host
    /// readback of the final presented pixels.
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if any step fails.
    ///
    /// # Panics
    ///
    /// Panics if the host readback allocation is not mapped.
    #[allow(clippy::too_many_arguments)]
    pub fn present_view_cropped_and_read_back_with_hud(
        &mut self,
        source: vk::Image,
        source_view: vk::ImageView,
        source_layout: vk::ImageLayout,
        src_extent: vk::Extent2D,
        crop: ImageCrop,
        linear_filter: bool,
        hud_rgba: Option<&[u8]>,
    ) -> Result<(u32, Vec<u8>), VulkanError> {
        self.present_view_cropped_and_read_back_inner(
            source,
            source_view,
            source_layout,
            1,
            1,
            vk::ImageLayout::GENERAL,
            None,
            src_extent,
            crop,
            linear_filter,
            hud_rgba,
        )
    }

    /// Layout-aware shader-blit presentation with optional HUD overlay and
    /// synchronous host readback of the final presented pixels.
    ///
    /// # Errors
    ///
    /// [`VulkanError`] if any step fails.
    ///
    /// # Panics
    ///
    /// Panics if the host readback allocation is not mapped.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn present_view_cropped_and_read_back_with_hud_and_layout(
        &mut self,
        source: vk::Image,
        source_view: vk::ImageView,
        source_layout_cell: &ImageLayoutCell,
        post_layout: vk::ImageLayout,
        src_extent: vk::Extent2D,
        crop: ImageCrop,
        linear_filter: bool,
        hud_rgba: Option<&[u8]>,
    ) -> Result<(u32, Vec<u8>), VulkanError> {
        let (levels, layers) = source_layout_cell.backing_subresource_counts();
        self.present_view_cropped_and_read_back_inner(
            source,
            source_view,
            source_layout_cell.get(),
            levels,
            layers,
            post_layout,
            Some(source_layout_cell),
            src_extent,
            crop,
            linear_filter,
            hud_rgba,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn present_view_cropped_and_read_back_inner(
        &mut self,
        source: vk::Image,
        source_view: vk::ImageView,
        source_layout: vk::ImageLayout,
        source_levels: u32,
        source_layers: u32,
        post_layout: vk::ImageLayout,
        source_layout_cell: Option<&ImageLayoutCell>,
        src_extent: vk::Extent2D,
        crop: ImageCrop,
        linear_filter: bool,
        hud_rgba: Option<&[u8]>,
    ) -> Result<(u32, Vec<u8>), VulkanError> {
        let regions = compute_present_regions(src_extent, self.extent, crop);
        let byte_len = self.extent.width as usize * self.extent.height as usize * 4;
        let (readback, readback_alloc) = self.device.create_host_buffer(
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuToCpu,
        )?;
        let result = self.present_shader_inner(
            source,
            source_view,
            source_layout,
            source_levels,
            source_layers,
            post_layout,
            source_layout_cell,
            src_extent,
            regions,
            linear_filter,
            hud_rgba,
            Some(readback),
        );
        let out = result.map(|index| {
            let ptr = readback_alloc.mapped_ptr().expect("GpuToCpu mapped");
            // SAFETY: `present_shader_inner` waited for the readback submission
            // fence to retire before returning.
            let bytes =
                unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), byte_len).to_vec() };
            (index, bytes)
        });
        self.device.destroy_buffer_alloc(readback, readback_alloc);
        out
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    fn present_shader_inner(
        &mut self,
        source: vk::Image,
        source_view: vk::ImageView,
        source_layout: vk::ImageLayout,
        source_levels: u32,
        source_layers: u32,
        post_layout: vk::ImageLayout,
        source_layout_cell: Option<&ImageLayoutCell>,
        src_extent: vk::Extent2D,
        regions: PresentRegions,
        linear_filter: bool,
        hud_rgba: Option<&[u8]>,
        readback: Option<vk::Buffer>,
    ) -> Result<u32, VulkanError> {
        // Submit the frame's offscreen passes before acquiring, so they run while
        // this thread waits for an image and never sit behind `acquire_sem`.
        if flushes_before_acquire(self.present_mode) {
            let _ = self.device.flush();
        }

        let sem_slot = self.present_res.acquire_idx;
        let (acquire_sem, last_sub_id) = self.present_res.acquire_sems[sem_slot];
        // Wait only if the submission from `ACQUIRE_SEM_COUNT` frames ago has
        // not yet retired (virtually never blocks in normal pipelined operation).
        if last_sub_id != 0 {
            self.device.wait_submission(last_sub_id)?;
        }

        // Lazily initialize HUD GPU texture + staging buffer only when HUD is active.
        // The wait above also retired the last copy out of this slot's staging frame.
        let hud_handles = if let Some(rgba) = hud_rgba.filter(|b| b.len() >= HUD_BYTES) {
            let hud_gpu = match self.present_res.hud_gpu.take() {
                Some(hud_gpu) => hud_gpu,
                None => HudGpuResources::create(&self.device)?,
            };
            let hud_gpu = self.present_res.hud_gpu.insert(hud_gpu);
            let offset = hud_gpu.write_staging(&self.device, sem_slot, rgba);
            Some((hud_gpu.image, hud_gpu.view, hud_gpu.staging_buf, offset))
        } else {
            None
        };

        // SAFETY: `acquire_sem` is unsignaled and unused by any in-flight work.
        let (index, _suboptimal) = unsafe {
            self.swapchain_fn.acquire_next_image(
                self.swapchain,
                u64::MAX,
                acquire_sem,
                vk::Fence::null(),
            )
        }?;

        let idx = index as usize;
        let target_image = self.images[idx];
        let framebuffer = self.present_res.framebuffers[idx];
        let render_finished_sem = self.present_res.render_finished_sems[idx];
        let render_pass = self.present_res.render_pass;
        let set_layout = self.present_res.set_layout;
        let pipeline_layout = self.present_res.pipeline_layout;
        let pipeline = self.present_res.pipeline;
        let hud_pipeline = self.present_res.hud_pipeline;
        let hud_sampler = self.present_res.nearest_sampler;
        let sampler = if linear_filter {
            self.present_res.linear_sampler
        } else {
            self.present_res.nearest_sampler
        };
        let extent = self.extent;

        let sw = src_extent.width.max(1) as f32;
        let sh = src_extent.height.max(1) as f32;
        let u_left = regions.src_x0 as f32 / sw;
        let u_right = regions.src_x1 as f32 / sw;
        let v_top = regions.src_y0 as f32 / sh;
        let v_bottom = regions.src_y1 as f32 / sh;
        let (u0, du) = if regions.dst_x0 > regions.dst_x1 {
            (u_right, u_left - u_right)
        } else {
            (u_left, u_right - u_left)
        };
        let (v0, dv) = if regions.dst_y0 > regions.dst_y1 {
            (v_bottom, v_top - v_bottom)
        } else {
            (v_top, v_bottom - v_top)
        };
        let uv_rect: [f32; 4] = [u0, v0, du, dv];

        let vp_x = regions.dst_x0.min(regions.dst_x1).max(0) as f32;
        let vp_y = regions.dst_y0.min(regions.dst_y1).max(0) as f32;
        let vp_w = (regions.dst_x1 - regions.dst_x0).abs().max(1) as f32;
        let vp_h = (regions.dst_y1 - regions.dst_y0).abs().max(1) as f32;

        let wait_sems = [acquire_sem];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let signal_sems = [render_finished_sem];
        let effective_post_layout = if post_layout == vk::ImageLayout::UNDEFINED {
            vk::ImageLayout::GENERAL
        } else {
            post_layout
        };
        let sample_layout = if crate::texture::PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE
            && effective_post_layout == vk::ImageLayout::GENERAL
        {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };

        let sub_id = self.device.submit_present_pass(
            set_layout,
            hud_handles.is_some(),
            &wait_sems,
            &wait_stages,
            &signal_sems,
            |dev, cmd, ds, hud_ds_opt| {
                let img_info = vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(source_view)
                    .image_layout(sample_layout);
                let img_infos = [img_info];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_infos);
                // SAFETY: `ds` was freshly allocated from this slot's pool and `source_view` is live.
                unsafe { dev.update_descriptor_sets(&[write], &[]) };

                if let (Some((hud_img, hud_view, hud_staging, hud_offset)), Some(hud_ds)) =
                    (hud_handles, hud_ds_opt)
                {
                    let hud_img_info = vk::DescriptorImageInfo::default()
                        .sampler(hud_sampler)
                        .image_view(hud_view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                    let hud_infos = [hud_img_info];
                    let hud_write = vk::WriteDescriptorSet::default()
                        .dst_set(hud_ds)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&hud_infos);
                    // SAFETY: `hud_ds` and `hud_view` are live; `hud_staging` holds HUD
                    // RGBA8 bytes at `hud_offset`.
                    unsafe {
                        dev.update_descriptor_sets(&[hud_write], &[]);
                        // The previous frame may still be sampling the image.
                        barrier_stage(
                            dev,
                            cmd,
                            hud_img,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            1,
                            1,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::empty(),
                            vk::AccessFlags::TRANSFER_WRITE,
                        );
                        let copy = vk::BufferImageCopy::default()
                            .buffer_offset(hud_offset)
                            .buffer_row_length(0)
                            .buffer_image_height(0)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: HUD_WIDTH,
                                height: HUD_HEIGHT,
                                depth: 1,
                            });
                        self.device.checkpoint(cmd, CheckpointKind::Copy, 0);
                        dev.cmd_copy_buffer_to_image(
                            cmd,
                            hud_staging,
                            hud_img,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[copy],
                        );
                        barrier_stage(
                            dev,
                            cmd,
                            hud_img,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            1,
                            1,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        );
                    }
                }

                // Transition source image to `sample_layout` for fragment sampling.
                let present_src_stages = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER;
                let (pre_src_stage, pre_src_access) = if source_layout == vk::ImageLayout::UNDEFINED
                {
                    (
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::AccessFlags::empty(),
                    )
                } else {
                    (
                        present_src_stages,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                            | vk::AccessFlags::TRANSFER_WRITE
                            | vk::AccessFlags::SHADER_WRITE,
                    )
                };
                // SAFETY: `cmd` is recording outside any render pass.
                unsafe {
                    barrier_stage(
                        dev,
                        cmd,
                        source,
                        source_layout,
                        sample_layout,
                        source_levels,
                        source_layers,
                        pre_src_stage,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        pre_src_access,
                        vk::AccessFlags::SHADER_READ,
                    );
                }

                let clear_vals = [vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                }];
                let rp_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent,
                    })
                    .clear_values(&clear_vals);
                let viewport = vk::Viewport {
                    x: vp_x,
                    y: vp_y,
                    width: vp_w,
                    height: vp_h,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                let scissor = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                };
                let pc_bytes = f32x4_ne_bytes(uv_rect);

                // SAFETY: valid render pass, framebuffer, pipeline, descriptor set, and push constants.
                unsafe {
                    self.device.checkpoint(cmd, CheckpointKind::RenderPass, 0);
                    dev.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        pipeline_layout,
                        0,
                        &[ds],
                        &[],
                    );
                    dev.cmd_set_viewport(cmd, 0, &[viewport]);
                    dev.cmd_set_scissor(cmd, 0, &[scissor]);
                    dev.cmd_push_constants(
                        cmd,
                        pipeline_layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        &pc_bytes,
                    );
                    dev.cmd_draw(cmd, 3, 1, 0, 0);

                    // Draw translucent performance HUD in top-left corner inside the same pass.
                    if let Some(hud_ds) = hud_ds_opt {
                        let hud_w = (HUD_WIDTH as f32)
                            .min(extent.width.saturating_sub(16) as f32)
                            .max(1.0);
                        let hud_h = (HUD_HEIGHT as f32)
                            .min(extent.height.saturating_sub(16) as f32)
                            .max(1.0);
                        let hud_vp = vk::Viewport {
                            x: 12.0,
                            y: 12.0,
                            width: hud_w,
                            height: hud_h,
                            min_depth: 0.0,
                            max_depth: 1.0,
                        };
                        let hud_uv = f32x4_ne_bytes([0.0, 0.0, 1.0, 1.0]);
                        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, hud_pipeline);
                        dev.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            pipeline_layout,
                            0,
                            &[hud_ds],
                            &[],
                        );
                        dev.cmd_set_viewport(cmd, 0, &[hud_vp]);
                        dev.cmd_push_constants(
                            cmd,
                            pipeline_layout,
                            vk::ShaderStageFlags::FRAGMENT,
                            0,
                            &hud_uv,
                        );
                        dev.cmd_draw(cmd, 3, 1, 0, 0);
                    }

                    dev.cmd_end_render_pass(cmd);

                    // Restore `source` to `effective_post_layout` only when it
                    // differs from `sample_layout` (zero post-present barrier
                    // when persistent optimal layouts keep the image in
                    // `SHADER_READ_ONLY_OPTIMAL` or `GENERAL`).
                    if sample_layout != effective_post_layout {
                        barrier_stage(
                            dev,
                            cmd,
                            source,
                            sample_layout,
                            effective_post_layout,
                            source_levels,
                            source_layers,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            present_src_stages,
                            vk::AccessFlags::empty(),
                            vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                                | vk::AccessFlags::TRANSFER_WRITE
                                | vk::AccessFlags::SHADER_WRITE
                                | vk::AccessFlags::SHADER_READ,
                        );
                    }

                    if let Some(rb) = readback {
                        barrier(
                            dev,
                            cmd,
                            target_image,
                            vk::ImageLayout::PRESENT_SRC_KHR,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        );
                        dev.cmd_copy_image_to_buffer(
                            cmd,
                            target_image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            rb,
                            &[buffer_copy(extent)],
                        );
                        barrier(
                            dev,
                            cmd,
                            target_image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::PRESENT_SRC_KHR,
                        );
                    }
                }
            },
        )?;

        // Update tracked layout immediately after the present pass is submitted
        // (before `queue_present`, which may return `OUT_OF_DATE`/`SUBOPTIMAL`
        // and trigger a recreate+retry that must observe the transitioned layout).
        if let Some(cell) = source_layout_cell {
            cell.set(effective_post_layout);
        }

        self.present_res.acquire_sems[sem_slot].1 = sub_id.unwrap_or(0);
        self.present_res.acquire_idx = (sem_slot + 1) % ACQUIRE_SEM_COUNT;

        let swapchains = [self.swapchain];
        let indices = [index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&signal_sems)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let present_res = {
            // Serialize `vkQueuePresentKHR` with all `vkQueueSubmit` / `vkQueueBindSparse`
            // callers (`VUID-vkQueuePresentKHR-queue-00062`), including cross-thread
            // `wait_sync` flushes.
            let _rec = self.device.recorder();
            // SAFETY: `render_finished_sem` is signaled by the submitted present pass
            // once the swapchain image reaches `PRESENT_SRC_KHR`, and `_rec` enforces
            // exclusive external synchronization on `self.device.queue()`.
            unsafe {
                self.swapchain_fn
                    .queue_present(self.device.queue(), &present_info)
            }
        };
        present_res.inspect_err(|&err| self.device.note_device_lost(err, "queue_present"))?;

        // Only stall on the host when an explicit screenshot readback was requested.
        if readback.is_some() {
            if let Some(sid) = sub_id {
                self.device.wait_submission(sid)?;
            }
        }
        Ok(index)
    }

    fn present_with_readback(
        &self,
        source: vk::Image,
        source_layout: vk::ImageLayout,
        mode: TransferMode,
    ) -> Result<(u32, Vec<u8>), VulkanError> {
        let byte_len = self.extent.width as usize * self.extent.height as usize * 4;
        let (readback, readback_alloc) = self.device.create_host_buffer(
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuToCpu,
        )?;

        let result = self.present_inner(source, source_layout, mode, Some(readback));
        let out = result.map(|index| {
            let ptr = readback_alloc.mapped_ptr().expect("GpuToCpu mapped");
            // SAFETY: the submit fence was waited on, so the copy completed; the
            // mapped region covers `byte_len` bytes.
            let bytes =
                unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), byte_len).to_vec() };
            (index, bytes)
        });

        self.device.destroy_buffer_alloc(readback, readback_alloc);
        out
    }

    fn present_inner(
        &self,
        source: vk::Image,
        source_layout: vk::ImageLayout,
        mode: TransferMode,
        readback: Option<vk::Buffer>,
    ) -> Result<u32, VulkanError> {
        let device = self.device.device();

        // Flush any batched GPU work on `source` before reading it for present.
        let _ = self.device.flush();

        // Acquire the next swapchain image (signalling a fence we wait on, so the
        // image is free before we write it).
        // SAFETY: valid create info; destroyed below.
        let acquire_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        // SAFETY: the swapchain/fence belong to this device.
        let acquire = unsafe {
            self.swapchain_fn.acquire_next_image(
                self.swapchain,
                u64::MAX,
                vk::Semaphore::null(),
                acquire_fence,
            )
        };
        let index = match acquire {
            Ok((index, _suboptimal)) => index,
            Err(e) => {
                // SAFETY: fence created above, not in use, destroyed once.
                unsafe { device.destroy_fence(acquire_fence, None) };
                return Err(e.into());
            }
        };
        // SAFETY: the acquire signals this fence; wait then destroy it.
        let waited = unsafe { device.wait_for_fences(&[acquire_fence], true, u64::MAX) };
        // SAFETY: fence no longer in use.
        unsafe { device.destroy_fence(acquire_fence, None) };
        waited?;

        let target = self.images[index as usize];
        let extent = self.extent;
        let post_layout = if crate::texture::PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE
            && source_layout != vk::ImageLayout::UNDEFINED
        {
            source_layout
        } else {
            vk::ImageLayout::GENERAL
        };
        let submit = self.device.one_time_submit(|cmd| {
            // SAFETY: single-threaded recording on a valid command buffer.
            unsafe {
                record_present_transfer(
                    device,
                    cmd,
                    source,
                    source_layout,
                    post_layout,
                    target,
                    extent,
                    mode,
                    readback,
                );
            }
        });
        submit?;

        // Present the now-`PRESENT_SRC` image. Work already completed (we waited
        // on the submit fence), so no wait semaphore is needed.
        let swapchains = [self.swapchain];
        let indices = [index];
        let present_info = vk::PresentInfoKHR::default()
            .swapchains(&swapchains)
            .image_indices(&indices);
        let present_res = {
            // Serialize `vkQueuePresentKHR` with all `vkQueueSubmit` / `vkQueueBindSparse`
            // callers (`VUID-vkQueuePresentKHR-queue-00062`), including cross-thread
            // `wait_sync` flushes.
            let _rec = self.device.recorder();
            // SAFETY: the swapchain image is in PRESENT_SRC, the submit fence
            // signaled, and `_rec` enforces exclusive external synchronization
            // on `self.device.queue()`.
            unsafe {
                self.swapchain_fn
                    .queue_present(self.device.queue(), &present_info)
            }
        };
        present_res.inspect_err(|&err| self.device.note_device_lost(err, "queue_present"))?;
        Ok(index)
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn record_present_transfer(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    source_post_layout: vk::ImageLayout,
    target: vk::Image,
    extent: vk::Extent2D,
    mode: TransferMode,
    readback: Option<vk::Buffer>,
) {
    // SAFETY: per caller contract, `cmd` is recording on `device` and images are valid.
    unsafe {
        barrier(
            device,
            cmd,
            source,
            source_layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        barrier(
            device,
            cmd,
            target,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        match mode {
            TransferMode::VerbatimCopy => {
                device.cmd_copy_image(
                    cmd,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    target,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[full_image_copy(extent)],
                );
            }
            TransferMode::Blit { regions, filter } => {
                if regions.needs_clear {
                    let clear = vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    };
                    let range = vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1);
                    device.cmd_clear_color_image(
                        cmd,
                        target,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &clear,
                        &[range],
                    );
                    barrier(
                        device,
                        cmd,
                        target,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    );
                }
                let layers = vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1);
                let blit = vk::ImageBlit::default()
                    .src_subresource(layers)
                    .src_offsets([
                        vk::Offset3D {
                            x: regions.src_x0,
                            y: regions.src_y0,
                            z: 0,
                        },
                        vk::Offset3D {
                            x: regions.src_x1,
                            y: regions.src_y1,
                            z: 1,
                        },
                    ])
                    .dst_subresource(layers)
                    .dst_offsets([
                        vk::Offset3D {
                            x: regions.dst_x0,
                            y: regions.dst_y0,
                            z: 0,
                        },
                        vk::Offset3D {
                            x: regions.dst_x1,
                            y: regions.dst_y1,
                            z: 1,
                        },
                    ]);
                device.cmd_blit_image(
                    cmd,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    target,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[blit],
                    filter,
                );
            }
        }
        // Restore `source` to `source_post_layout` so subsequent render passes
        // and sampled descriptors observe its tracked layout.
        barrier(
            device,
            cmd,
            source,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            source_post_layout,
        );
        if let Some(readback) = readback {
            barrier(
                device,
                cmd,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            device.cmd_copy_image_to_buffer(
                cmd,
                target,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback,
                &[buffer_copy(extent)],
            );
            barrier(
                device,
                cmd,
                target,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
            );
        } else {
            barrier(
                device,
                cmd,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
            );
        }
    }
}

impl Drop for VulkanSwapchain {
    fn drop(&mut self) {
        let device = self.device.device();
        // SAFETY: ensure no present/submit is in flight before teardown.
        unsafe {
            let _ = device.device_wait_idle();
        }
        self.present_res.destroy(&self.device);
        // SAFETY: `present_res` destroyed above; swapchain and surface are idle.
        unsafe {
            self.swapchain_fn.destroy_swapchain(self.swapchain, None);
            self.surface_fn.destroy_surface(self.surface, None);
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn barrier_stage(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    level_count: u32,
    layer_count: u32,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) {
    let subresource = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(0)
        .level_count(level_count.max(1))
        .base_array_layer(0)
        .layer_count(layer_count.max(1));
    let effective_src_access = if old == vk::ImageLayout::UNDEFINED {
        vk::AccessFlags::empty()
    } else {
        src_access
    };
    let b = vk::ImageMemoryBarrier::default()
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(subresource)
        .src_access_mask(effective_src_access)
        .dst_access_mask(dst_access);
    // SAFETY: caller guarantees `cmd` is recording outside a render pass and `image` is valid.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[b],
        );
    }
}

struct BuiltSwapchain {
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
    present_mode: vk::PresentModeKHR,
    supports_storage: bool,
}

#[derive(Clone, Copy)]
enum TransferMode {
    VerbatimCopy,
    Blit {
        regions: PresentRegions,
        filter: vk::Filter,
    },
}

/// Pack 4 `f32` push-constant lanes into a stack `[u8; 16]` without heap allocation.
const fn f32x4_ne_bytes(vals: [f32; 4]) -> [u8; 16] {
    let a = vals[0].to_ne_bytes();
    let b = vals[1].to_ne_bytes();
    let c = vals[2].to_ne_bytes();
    let d = vals[3].to_ne_bytes();
    [
        a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], c[0], c[1], c[2], c[3], d[0], d[1], d[2],
        d[3],
    ]
}

/// Pick a usable surface format, mirroring C# `ChooseSwapSurfaceFormat`.
fn choose_format(
    formats: &[vk::SurfaceFormatKHR],
    color_space_passthrough: bool,
) -> Result<vk::SurfaceFormatKHR, VulkanError> {
    if let [single] = formats {
        if single.format == vk::Format::UNDEFINED {
            return Ok(vk::SurfaceFormatKHR {
                format: vk::Format::B8G8R8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            });
        }
    }
    if color_space_passthrough {
        if let Some(f) = formats.iter().copied().find(|f| {
            matches!(
                f.format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
            ) && f.color_space == vk::ColorSpaceKHR::PASS_THROUGH_EXT
        }) {
            return Ok(f);
        }
    }
    formats
        .iter()
        .copied()
        .find(|f| {
            matches!(
                f.format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
            ) && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .or_else(|| {
            formats.iter().copied().find(|f| {
                matches!(
                    f.format,
                    vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
                )
            })
        })
        .or_else(|| formats.first().copied())
        .ok_or_else(|| VulkanError::SwapchainUnsupported("surface exposes no formats".to_owned()))
}

/// Pick a composite alpha flag supported by the surface.
const fn choose_composite_alpha(
    supported: vk::CompositeAlphaFlagsKHR,
) -> vk::CompositeAlphaFlagsKHR {
    if supported.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) {
        vk::CompositeAlphaFlagsKHR::OPAQUE
    } else if supported.contains(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED) {
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
    } else {
        vk::CompositeAlphaFlagsKHR::INHERIT
    }
}

/// Pick a swapchain present mode.
///
/// `VsyncCompositor` already enforces exact Switch 60/30 Hz (or custom Hz)
/// cadence in software, so preferring `MAILBOX -> IMMEDIATE -> FIFO` in paced
/// modes prevents host DWM / panel-self-refresh `FIFO` throttling (e.g. 32 Hz
/// idle laptop panels) and double-VSync phase beats from cutting 60 FPS titles
/// down to 30--40 FPS while windowed desktop compositors still present tear-free.
fn choose_present_mode(
    available: &[vk::PresentModeKHR],
    vsync_mode: VSyncMode,
) -> vk::PresentModeKHR {
    if vsync_mode == VSyncMode::Unbounded {
        if available.contains(&vk::PresentModeKHR::IMMEDIATE) {
            vk::PresentModeKHR::IMMEDIATE
        } else if available.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else {
            vk::PresentModeKHR::FIFO
        }
    } else if available.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else if available.contains(&vk::PresentModeKHR::IMMEDIATE) {
        vk::PresentModeKHR::IMMEDIATE
    } else {
        vk::PresentModeKHR::FIFO
    }
}

/// Whether to submit recorded work before `vkAcquireNextImageKHR`. The present
/// pass waits for the acquired image, and anything folded into its submission
/// waits along with it, however many images the swapchain has. `IMMEDIATE` never
/// waits for one, so it keeps the single submission.
fn flushes_before_acquire(present_mode: vk::PresentModeKHR) -> bool {
    present_mode != vk::PresentModeKHR::IMMEDIATE
}

/// Resolve the swapchain extent, honouring a fixed surface extent when set.
fn choose_extent(caps: &vk::SurfaceCapabilitiesKHR, width: u32, height: u32) -> vk::Extent2D {
    if caps.current_extent.width != u32::MAX {
        return caps.current_extent;
    }
    vk::Extent2D {
        width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
        height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
    }
}

/// A full-extent image<->image copy region.
fn full_image_copy(extent: vk::Extent2D) -> vk::ImageCopy {
    let layers = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    vk::ImageCopy::default()
        .src_subresource(layers)
        .dst_subresource(layers)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
}

/// A full-extent image->buffer copy region.
fn buffer_copy(extent: vk::Extent2D) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
}

/// Record a conservative color-image layout transition across all mip levels
/// and array layers of `image` (`ALL_COMMANDS` stages), keeping whole-image
/// [`ImageLayoutCell`] tracking consistent even when presenting/probing a
/// non-zero mip or array-layer view.
///
/// # Safety
///
/// `cmd` must be a recording command buffer on `device`, and `image` valid.
unsafe fn barrier_all_subresources(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) {
    let (src_stage, src_access) = if old == vk::ImageLayout::UNDEFINED {
        (
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::AccessFlags::empty(),
        )
    } else {
        (
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::AccessFlags::MEMORY_WRITE,
        )
    };
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(vk::REMAINING_MIP_LEVELS)
                .layer_count(vk::REMAINING_ARRAY_LAYERS),
        )
        .src_access_mask(src_access)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    // SAFETY: per the contract, `cmd` is recording on `device`.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            src_stage,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

/// Record a conservative color-image layout transition (`ALL_COMMANDS` stages).
///
/// # Safety
///
/// `cmd` must be a recording command buffer on `device`, and `image` valid.
unsafe fn barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) {
    let (src_stage, src_access) = if old == vk::ImageLayout::UNDEFINED {
        (
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::AccessFlags::empty(),
        )
    } else {
        (
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::AccessFlags::MEMORY_WRITE,
        )
    };
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        )
        .src_access_mask(src_access)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    // SAFETY: per the contract, `cmd` is recording on `device`.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            src_stage,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ACQUIRE_SEM_COUNT, HUD_BYTES, HUD_STAGING_STRIDE, HudGpuResources, VulkanSwapchain,
        compute_present_regions, flushes_before_acquire,
    };
    use crate::device::VulkanDevice;
    use crate::texture::VulkanTexture;
    use ash::vk;
    use ryujinx_graphics_gal::ImageCrop;
    use std::sync::Arc;

    #[test]
    fn compute_present_regions_letterboxes_and_flips() {
        // 16:9 source presented into a square 100x100 window -> vertical letterbox.
        let r = compute_present_regions(
            vk::Extent2D {
                width: 1280,
                height: 720,
            },
            vk::Extent2D {
                width: 100,
                height: 100,
            },
            ImageCrop {
                left: 0,
                right: 0,
                top: 0,
                bottom: 0,
                flip_x: false,
                flip_y: true,
                is_stretched: false,
                aspect_ratio_x: 16.0,
                aspect_ratio_y: 9.0,
            },
        );
        assert_eq!((r.src_x0, r.src_y0, r.src_x1, r.src_y1), (0, 0, 1280, 720));
        assert_eq!((r.dst_x0, r.dst_x1), (0, 100));
        assert!(r.needs_clear, "square window must letterbox 16:9 source");
        assert!(
            r.dst_y0 > r.dst_y1,
            "flip_y inverts vertical blit coordinates"
        );
    }

    #[test]
    fn presents_a_frame_through_a_headless_swapchain() {
        let Ok(device) = VulkanDevice::new_present_capable() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.swapchain_supported() || !device.headless_surface_supported() {
            eprintln!("skipping: swapchain/headless surface unsupported");
            return;
        }
        let device = Arc::new(device);

        let swapchain = match VulkanSwapchain::new(Arc::clone(&device), 64, 64) {
            Ok(sc) => sc,
            Err(e) => {
                eprintln!("skipping: swapchain creation failed: {e}");
                return;
            }
        };
        assert!(swapchain.image_count() >= 1);
        let extent = swapchain.extent();

        // A solid-magenta source frame the size of the swapchain image.
        let color = [255u8, 0, 255, 255];
        let pixels: Vec<u8> = color
            .iter()
            .copied()
            .cycle()
            .take(extent.width as usize * extent.height as usize * 4)
            .collect();
        let (source, source_alloc) = device
            .create_color_image(
                extent.width,
                extent.height,
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .expect("source image");
        let layout = device
            .upload_pixels(
                source,
                vk::ImageLayout::UNDEFINED,
                extent.width,
                extent.height,
                &pixels,
            )
            .expect("upload");

        // Present it and read the presented swapchain image back.
        let (index, presented) = swapchain
            .present_and_read_back(source, layout)
            .expect("present");
        assert!((index as usize) < swapchain.image_count());
        assert_eq!(presented.len(), pixels.len());
        // The copy is verbatim, so the presented bytes equal the source bytes.
        assert_eq!(
            &presented[0..4],
            &color,
            "first presented texel matches source"
        );
        assert_eq!(presented, pixels, "entire presented frame matches source");

        device.destroy_image_alloc(source, source_alloc);

        // A second present reuses the swapchain (round-robins images).
        let (source2, alloc2) = device
            .create_color_image(
                extent.width,
                extent.height,
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .expect("source2");
        let layout2 = device
            .upload_pixels(
                source2,
                vk::ImageLayout::UNDEFINED,
                extent.width,
                extent.height,
                &pixels,
            )
            .expect("upload2");
        swapchain.present(source2, layout2).expect("second present");
        device.destroy_image_alloc(source2, alloc2);
    }

    #[test]
    fn cropped_blit_flips_and_letterboxes_on_real_swapchain() {
        let Ok(device) = VulkanDevice::new_present_capable() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.swapchain_supported() || !device.headless_surface_supported() {
            eprintln!("skipping: swapchain/headless surface unsupported");
            return;
        }
        let device = Arc::new(device);
        let Ok(swapchain) = VulkanSwapchain::new(Arc::clone(&device), 64, 64) else {
            eprintln!("skipping: swapchain creation failed");
            return;
        };

        // 32x16 source (2:1 aspect): top half green, bottom half white.
        let (src_w, src_h) = (32u32, 16u32);
        let mut pixels = vec![0u8; (src_w * src_h * 4) as usize];
        for y in 0..src_h {
            let rgba = if y < src_h / 2 {
                [0u8, 255, 0, 255]
            } else {
                [255u8, 255, 255, 255]
            };
            for x in 0..src_w {
                let off = ((y * src_w + x) * 4) as usize;
                pixels[off..off + 4].copy_from_slice(&rgba);
            }
        }
        let (source, alloc) = device
            .create_color_image(
                src_w,
                src_h,
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .expect("source");
        let layout = device
            .upload_pixels(source, vk::ImageLayout::UNDEFINED, src_w, src_h, &pixels)
            .expect("upload");

        // Blit 2:1 source into 64x64 swapchain with flip_y = true -> top/bottom
        // 16-pixel bars are black, upper content band is white (was bottom),
        // lower content band is green (was top).
        let crop = ImageCrop {
            left: 0,
            right: 32,
            top: 0,
            bottom: 16,
            flip_x: false,
            flip_y: true,
            is_stretched: false,
            aspect_ratio_x: 2.0,
            aspect_ratio_y: 1.0,
        };
        let (_, presented) = swapchain
            .present_cropped_and_read_back(
                source,
                layout,
                vk::Extent2D {
                    width: src_w,
                    height: src_h,
                },
                crop,
                false,
            )
            .expect("present_cropped");

        let px = |x: usize, y: usize| -> [u8; 4] {
            let off = (y * 64 + x) * 4;
            [
                presented[off],
                presented[off + 1],
                presented[off + 2],
                presented[off + 3],
            ]
        };
        // Row 4 is in the top letterbox bar -> black [0, 0, 0, 255].
        assert_eq!(px(32, 4), [0, 0, 0, 255], "top letterbox bar must be black");
        // Row 20 is in the upper content half -> white (flipped from bottom).
        assert_eq!(
            px(32, 20),
            [255, 255, 255, 255],
            "upper band must be flipped bottom (white)"
        );
        // Row 44 is in the lower content half -> green (flipped from top; G channel is index 1 in both RGBA & BGRA).
        assert_eq!(
            px(32, 44),
            [0, 255, 0, 255],
            "lower band must be flipped top (green)"
        );
        // Row 60 is in the bottom letterbox bar -> black.
        assert_eq!(
            px(32, 60),
            [0, 0, 0, 255],
            "bottom letterbox bar must be black"
        );

        device.destroy_image_alloc(source, alloc);
    }

    #[test]
    fn shader_present_preserves_srgb_bytes_and_letterboxes() {
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, TextureCreateInfo,
        };

        let Ok(device) = VulkanDevice::new_present_capable() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.swapchain_supported() || !device.headless_surface_supported() {
            eprintln!("skipping: swapchain/headless surface unsupported");
            return;
        }
        let device = Arc::new(device);
        let Ok(mut swapchain) = VulkanSwapchain::new(Arc::clone(&device), 64, 64) else {
            eprintln!("skipping: swapchain creation failed");
            return;
        };

        // Create an R8G8B8A8_SRGB texture (like Nintendo Switch EAD/EPD framebuffers)
        // filled with mid-gray sRGB [128, 128, 128, 100]. Old `vkCmdBlitImage`
        // linearized this to ~[55, 55, 55, 100]; shader presentation through
        // `present_view()` (UNORM) must preserve [128, 128, 128, 255] bit-exact!
        let info = TextureCreateInfo {
            width: 32,
            height: 16,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 4,
            format: Format::R8G8B8A8Srgb,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let tex = VulkanTexture::from_create_info(Arc::clone(&device), &info).expect("srgb tex");
        let pixels: Vec<u8> = [128u8, 128, 128, 100]
            .iter()
            .copied()
            .cycle()
            .take(32 * 16 * 4)
            .collect();
        tex.upload(&pixels).expect("upload");

        let view = tex.present_view().expect("present_view");
        let crop = ImageCrop {
            left: 0,
            right: 32,
            top: 0,
            bottom: 16,
            flip_x: false,
            flip_y: false,
            is_stretched: false,
            aspect_ratio_x: 2.0,
            aspect_ratio_y: 1.0,
        };
        let (_, presented) = swapchain
            .present_view_cropped_and_read_back(
                tex.image(),
                view,
                tex.current_layout(),
                vk::Extent2D {
                    width: 32,
                    height: 16,
                },
                crop,
                false,
            )
            .expect("shader present");

        let px = |x: usize, y: usize| -> [u8; 4] {
            let off = (y * 64 + x) * 4;
            [
                presented[off],
                presented[off + 1],
                presented[off + 2],
                presented[off + 3],
            ]
        };
        assert_eq!(px(32, 4), [0, 0, 0, 255], "letterbox bar must be black");
        assert_eq!(
            px(32, 32),
            [128, 128, 128, 255],
            "sRGB guest framebuffer must NOT be double-linearized and alpha must clear to 255"
        );
    }

    #[test]
    fn flushes_before_acquire_unless_presenting_immediately() {
        for mode in [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::FIFO_RELAXED,
            vk::PresentModeKHR::MAILBOX,
        ] {
            assert!(flushes_before_acquire(mode), "{mode:?}");
        }
        assert!(!flushes_before_acquire(vk::PresentModeKHR::IMMEDIATE));
    }

    /// Presents the source stretched over the whole swapchain image.
    const WHOLE_IMAGE: ImageCrop = ImageCrop {
        left: 0,
        right: 0,
        top: 0,
        bottom: 0,
        flip_x: false,
        flip_y: false,
        is_stretched: true,
        aspect_ratio_x: 1.0,
        aspect_ratio_y: 1.0,
    };

    /// A headless swapchain and a 32x16 black texture to present, or `None` if
    /// the host cannot create them.
    fn headless_presenter(
        width: u32,
        height: u32,
    ) -> Option<(Arc<VulkanDevice>, VulkanSwapchain, VulkanTexture)> {
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, TextureCreateInfo,
        };

        let device = VulkanDevice::new_present_capable()
            .ok()
            .filter(|d| d.swapchain_supported() && d.headless_surface_supported())
            .map(Arc::new);
        let presenter = device.and_then(|device| {
            let swapchain = VulkanSwapchain::new(Arc::clone(&device), width, height).ok()?;
            let info = TextureCreateInfo {
                width: 32,
                height: 16,
                depth: 1,
                levels: 1,
                samples: 1,
                block_width: 1,
                block_height: 1,
                bytes_per_pixel: 4,
                format: Format::R8G8B8A8Unorm,
                depth_stencil_mode: DepthStencilMode::Depth,
                target: Target::Texture2D,
                swizzle_r: SwizzleComponent::Red,
                swizzle_g: SwizzleComponent::Green,
                swizzle_b: SwizzleComponent::Blue,
                swizzle_a: SwizzleComponent::Alpha,
            };
            let tex = VulkanTexture::from_create_info(Arc::clone(&device), &info).ok()?;
            tex.upload(&[0u8; 32 * 16 * 4]).ok()?;
            Some((device, swapchain, tex))
        });
        if presenter.is_none() {
            eprintln!("skipping: headless presentation unavailable");
        }
        presenter
    }

    fn present_with_hud(swapchain: &mut VulkanSwapchain, tex: &VulkanTexture, hud: Option<&[u8]>) {
        let extent = vk::Extent2D {
            width: 32,
            height: 16,
        };
        let view = tex.present_view().expect("present_view");
        swapchain
            .present_view_cropped_with_hud(
                tex.image(),
                view,
                tex.current_layout(),
                extent,
                WHOLE_IMAGE,
                false,
                hud,
            )
            .expect("present");
    }

    #[test]
    fn offscreen_work_is_submitted_apart_from_the_present_pass() {
        let Some((device, mut swapchain, tex)) = headless_presenter(64, 64) else {
            return;
        };
        assert!(swapchain.images.len() >= 3, "{}", swapchain.images.len());

        // Submissions made by presenting while offscreen work is still recorded.
        let mut submissions = |mode| {
            swapchain.present_mode = mode;
            tex.upload(&[0u8; 32 * 16 * 4]).expect("upload");
            let before = device.current_submission_id_fast();
            present_with_hud(&mut swapchain, &tex, None);
            device.current_submission_id_fast() - before
        };
        assert_eq!(submissions(vk::PresentModeKHR::FIFO), 2);
        assert_eq!(submissions(vk::PresentModeKHR::MAILBOX), 2);
        assert_eq!(submissions(vk::PresentModeKHR::IMMEDIATE), 1);
    }

    /// An opaque gray HUD frame.
    fn hud_frame(level: u8) -> Vec<u8> {
        [level, level, level, 255].repeat(HUD_BYTES / 4)
    }

    #[test]
    fn hud_staging_frames_are_separate_and_flushable() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let mut hud = HudGpuResources::create(&device).expect("HUD resources");
        for slot in 0..ACQUIRE_SEM_COUNT {
            let level = u8::try_from(slot + 1).unwrap();
            let offset = hud.write_staging(&device, slot, &hud_frame(level));
            assert_eq!(offset, (slot * HUD_STAGING_STRIDE) as u64);
            // Frames share no `nonCoherentAtomSize` (at most 256 bytes) unit.
            assert_eq!(offset % 256, 0);
        }
        let mapped = hud.staging_alloc.mapped_slice().expect("host visible");
        for slot in 0..ACQUIRE_SEM_COUNT {
            let frame = &mapped[slot * HUD_STAGING_STRIDE..][..HUD_BYTES];
            assert!(
                frame == hud_frame(u8::try_from(slot + 1).unwrap()),
                "{slot}"
            );
        }
        hud.destroy(&device);
    }

    #[test]
    fn hud_frames_in_flight_are_not_overwritten() {
        let Some((_, mut swapchain, tex)) = headless_presenter(512, 256) else {
            return;
        };

        // Without readback nothing waits for these, so up to three are in flight.
        for level in 1..=5u8 {
            present_with_hud(&mut swapchain, &tex, Some(&hud_frame(level * 20)));
        }
        let staged: Vec<u8> = {
            let hud = swapchain.present_res.hud_gpu.as_ref().expect("HUD in use");
            let mapped = hud.staging_alloc.mapped_slice().expect("host visible");
            (0..ACQUIRE_SEM_COUNT)
                .map(|slot| {
                    let frame = &mapped[slot * HUD_STAGING_STRIDE..][..HUD_BYTES];
                    assert!(frame.iter().step_by(4).all(|&b| b == frame[0]), "torn");
                    frame[0]
                })
                .collect()
        };
        assert_eq!(staged, [80, 100, 60], "the last three frames, one per slot");
        // Every slot tracks the submission that reads its staging frame.
        let subs = swapchain.present_res.acquire_sems.map(|(_, sub)| sub);
        assert!(subs[2] > 0 && subs[2] < subs[0] && subs[0] < subs[1]);

        // Each frame shows its own HUD contents, whichever slot carries it.
        for level in [40u8, 90, 140, 190] {
            let view = tex.present_view().expect("present_view");
            let (_, pixels) = swapchain
                .present_view_cropped_and_read_back_with_hud(
                    tex.image(),
                    view,
                    tex.current_layout(),
                    vk::Extent2D {
                        width: 32,
                        height: 16,
                    },
                    WHOLE_IMAGE,
                    false,
                    Some(&hud_frame(level)),
                )
                .expect("present");
            let at = (64 * swapchain.extent().width as usize + 64) * 4;
            assert_eq!(pixels[at..at + 3], [level; 3]);
        }
    }
}
