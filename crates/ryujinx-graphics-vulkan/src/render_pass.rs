// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Cached Vulkan `VkRenderPass` and `VkFramebuffer` management.
//!
//! Port of C# `Ryujinx.Graphics.Vulkan.RenderPassHolder` + `FramebufferParams`:
//! render passes are keyed by attachment formats and sample counts, always use
//! `LOAD_OP_LOAD` + `STORE_OP_STORE` in `GENERAL` layout so consecutive draws
//! accumulate cleanly inside a single open render pass, and framebuffers are
//! cached per `(render_pass, attachment views, extent)` with O(1) invalidation
//! when a texture is destroyed.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;

use ash::vk;

use crate::cb_pool::{DeferredResource, FastDescKeyHasher};
use crate::device::{VulkanDevice, VulkanError};

/// Maximum simultaneous color attachments (Switch / Maxwell supports 8 MRTs).
pub const MAX_COLOR_ATTACHMENTS: usize = 8;

/// Key uniquely identifying a cached `VkRenderPass`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RenderPassKey {
    /// Vulkan format for each color attachment slot (`0..color_count`).
    /// `vk::Format::UNDEFINED` indicates an unused/sparse slot (`VK_ATTACHMENT_UNUSED`).
    pub color_formats: [vk::Format; MAX_COLOR_ATTACHMENTS],
    /// Number of color attachment slots (`0..=8`).
    pub color_count: u8,
    /// Vulkan format of the depth/stencil attachment, or `vk::Format::UNDEFINED` if absent.
    pub depth_stencil_format: vk::Format,
    /// Attachment sample count (`TYPE_1`, `TYPE_2`, `TYPE_4`, ...).
    pub samples: vk::SampleCountFlags,
    /// Bitmask of attachments cleared via `LOAD_OP_CLEAR` on render-pass begin:
    /// bits `0..8` = color slot `i`, bit `8` = depth aspect, bit `9` = stencil aspect.
    /// Does not affect Vulkan §8.2 render-pass compatibility; normalized to `0`
    /// in `GraphicsPipelineKey` and `FramebufferKey`.
    pub clear_mask: u16,
    /// Bitmask of attachments kept in `vk::ImageLayout::GENERAL` during subpass 0
    /// (bits `0..8` = color slot `i`, bit `8` = depth/stencil) to support
    /// simultaneous sampling/storage feedback loops. All other attachments use
    /// `COLOR_ATTACHMENT_OPTIMAL` / `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` during
    /// subpass 0 (unlocking Intel Gen12+ `CCS_E` color compression and `HiZ`), while
    /// `initial_layout` and `final_layout` remain `GENERAL`.
    pub general_subpass_mask: u16,
}

impl RenderPassKey {
    /// Build a key for a single color attachment and optional depth/stencil attachment.
    #[must_use]
    pub const fn single(
        color_format: vk::Format,
        depth_stencil_format: vk::Format,
        samples: vk::SampleCountFlags,
    ) -> Self {
        let mut color_formats = [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS];
        color_formats[0] = color_format;
        Self {
            color_formats,
            color_count: 1,
            depth_stencil_format,
            samples,
            clear_mask: 0,
            general_subpass_mask: 0,
        }
    }

    /// Normalize to the canonical Vulkan §8.2 render-pass compatibility key
    /// (`clear_mask = 0`, `general_subpass_mask = 0`) for `VkFramebuffer` and
    /// `VkPipeline` caching so clear/layout variants share zero-duplication
    /// framebuffers and PSOs.
    #[must_use]
    pub const fn compatible_key(self) -> Self {
        Self {
            clear_mask: 0,
            general_subpass_mask: 0,
            ..self
        }
    }

    /// Whether this render pass includes a depth/stencil attachment.
    #[must_use]
    pub const fn has_depth_stencil(&self) -> bool {
        self.depth_stencil_format.as_raw() != vk::Format::UNDEFINED.as_raw()
    }
}

/// Key uniquely identifying a cached `VkFramebuffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FramebufferKey {
    /// Compatible render pass handle.
    pub render_pass: vk::RenderPass,
    /// Packed active attachment image views (`0..view_count`).
    pub views: [vk::ImageView; MAX_COLOR_ATTACHMENTS + 1],
    /// Number of active attachment views in `views`.
    pub view_count: u8,
    /// Framebuffer width in pixels.
    pub width: u32,
    /// Framebuffer height in pixels.
    pub height: u32,
    /// Framebuffer layer count (usually 1).
    pub layers: u32,
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastDescKeyHasher>>;

/// Cache of `VkRenderPass` and `VkFramebuffer` objects owned by [`VulkanDevice`].
#[derive(Default)]
pub struct RenderPassCache {
    render_passes: FastMap<RenderPassKey, vk::RenderPass>,
    framebuffers: FastMap<FramebufferKey, vk::Framebuffer>,
    /// Reverse lookup from `VkImageView` -> all framebuffer keys referencing it,
    /// enabling immediate invalidation when a texture is destroyed.
    view_to_fbs: FastMap<vk::ImageView, Vec<FramebufferKey>>,
}

impl RenderPassCache {
    /// Get or create a `VkRenderPass` matching `key` (uses `LOAD_OP_LOAD` /
    /// `STORE_OP_STORE` and `GENERAL` layout matching C# `RenderPassHolder`).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if `vkCreateRenderPass` fails.
    #[allow(clippy::too_many_lines)]
    pub fn get_or_create_render_pass(
        &mut self,
        device: &ash::Device,
        key: RenderPassKey,
    ) -> Result<vk::RenderPass, VulkanError> {
        if let Some(&rp) = self.render_passes.get(&key) {
            return Ok(rp);
        }

        let mut attachments: Vec<vk::AttachmentDescription> =
            Vec::with_capacity(MAX_COLOR_ATTACHMENTS + 1);
        let mut color_refs: Vec<vk::AttachmentReference> =
            Vec::with_capacity(usize::from(key.color_count));

        for i in 0..usize::from(key.color_count).min(MAX_COLOR_ATTACHMENTS) {
            let fmt = key.color_formats[i];
            if fmt == vk::Format::UNDEFINED {
                color_refs.push(
                    vk::AttachmentReference::default()
                        .attachment(vk::ATTACHMENT_UNUSED)
                        .layout(vk::ImageLayout::UNDEFINED),
                );
            } else {
                let att_idx = u32::try_from(attachments.len()).unwrap_or(0);
                let load_op = if (key.clear_mask & (1u16 << i)) != 0 {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                };
                // Keep `B10G11R11_UFLOAT_PACK32` and mixed feedback-loop
                // subpasses in `GENERAL` layout to avoid Intel Gen12 `CCS_E`
                // render-pass compression corruption (random quadrant NaNs on
                // stencil-tested HDR lighting passes).
                let subpass_layout = if (key.general_subpass_mask & (1u16 << i)) != 0
                    || key.general_subpass_mask != 0
                    || fmt == vk::Format::B10G11R11_UFLOAT_PACK32
                {
                    vk::ImageLayout::GENERAL
                } else {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                };
                attachments.push(
                    vk::AttachmentDescription::default()
                        .format(fmt)
                        .samples(key.samples)
                        .load_op(load_op)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                        .initial_layout(vk::ImageLayout::GENERAL)
                        .final_layout(vk::ImageLayout::GENERAL),
                );
                color_refs.push(
                    vk::AttachmentReference::default()
                        .attachment(att_idx)
                        .layout(subpass_layout),
                );
            }
        }

        let ds_ref = key.has_depth_stencil().then(|| {
            let att_idx = u32::try_from(attachments.len()).unwrap_or(0);
            let depth_load_op = if (key.clear_mask & (1u16 << 8)) != 0 {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            };
            let stencil_load_op = if (key.clear_mask & (1u16 << 9)) != 0 {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            };
            let subpass_layout = if (key.general_subpass_mask & (1u16 << 8)) != 0 {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            };
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(key.depth_stencil_format)
                    .samples(key.samples)
                    .load_op(depth_load_op)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(stencil_load_op)
                    .stencil_store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(vk::ImageLayout::GENERAL)
                    .final_layout(vk::ImageLayout::GENERAL),
            );
            vk::AttachmentReference::default()
                .attachment(att_idx)
                .layout(subpass_layout)
        });

        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_refs);
        if let Some(ref ds) = ds_ref {
            subpass = subpass.depth_stencil_attachment(ds);
        }
        let subpasses = [subpass];

        // Pre-rasterization stages besides VERTEX that can sample a prior pass's
        // output or write storage. Guest texture barriers between passes are
        // satisfied by these dependencies alone, so every shader stage is listed.
        let geometry_stages = vk::PipelineStageFlags::TESSELLATION_CONTROL_SHADER
            | vk::PipelineStageFlags::TESSELLATION_EVALUATION_SHADER
            | vk::PipelineStageFlags::GEOMETRY_SHADER;
        // External -> subpass 0: order prior attachment, shader, compute, and
        // transfer writes before the automatic `GENERAL -> OPTIMAL` layout
        // transition and subpass loads/clears.
        let dep_in = vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::VERTEX_SHADER
                    | geometry_stages
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::VERTEX_SHADER
                    | geometry_stages
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            )
            .src_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE,
            );
        // Subpass 0 -> external: make attachment and shader writes (and the
        // `OPTIMAL -> GENERAL` resolve/transition) visible to subsequent render
        // passes, compute shaders, and transfer copies.
        let dep_out = vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::VERTEX_SHADER
                    | geometry_stages,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::VERTEX_SHADER
                    | geometry_stages
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER,
            )
            .src_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::SHADER_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        // Subpass 0 -> subpass 0 self-dependency (mirrors C# `PipelineConverter.CreateSubpassDependency`),
        // enabling in-render-pass texture/memory barriers without invalid usage.
        let dep_self = vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::ALL_GRAPHICS)
            .dst_stage_mask(vk::PipelineStageFlags::ALL_GRAPHICS)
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
        let dependencies = [dep_in, dep_out, dep_self];

        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        // SAFETY: valid create info; render pass cached and destroyed in `destroy`.
        let rp = unsafe { device.create_render_pass(&rp_info, None) }?;
        self.render_passes.insert(key, rp);
        Ok(rp)
    }

    /// Get or create a `VkFramebuffer` matching `key`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if `vkCreateFramebuffer` fails.
    pub fn get_or_create_framebuffer(
        &mut self,
        device: &ash::Device,
        key: FramebufferKey,
    ) -> Result<vk::Framebuffer, VulkanError> {
        if let Some(&fb) = self.framebuffers.get(&key) {
            return Ok(fb);
        }

        let count = usize::from(key.view_count).min(MAX_COLOR_ATTACHMENTS + 1);
        let views = &key.views[..count];
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(key.render_pass)
            .attachments(views)
            .width(key.width.max(1))
            .height(key.height.max(1))
            .layers(key.layers.max(1));
        // SAFETY: `key.render_pass` and all views in `views` are live.
        let fb = unsafe { device.create_framebuffer(&fb_info, None) }?;

        self.framebuffers.insert(key, fb);
        for &v in views {
            self.view_to_fbs.entry(v).or_default().push(key);
        }
        Ok(fb)
    }

    /// Remove and return all cached `VkFramebuffer`s referencing `view` so the
    /// caller can defer their destruction until the current command buffer
    /// completes (called from `VulkanTexture::drop`).
    pub fn invalidate_view(&mut self, view: vk::ImageView) -> Vec<DeferredResource> {
        let Some(keys) = self.view_to_fbs.remove(&view) else {
            return Vec::new();
        };
        let mut retired = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(fb) = self.framebuffers.remove(&key) {
                retired.push(DeferredResource::Framebuffer(fb));
            }
        }
        retired
    }

    /// Number of cached `VkRenderPass` objects (diagnostics/tests).
    #[must_use]
    pub fn render_pass_count(&self) -> usize {
        self.render_passes.len()
    }

    /// Number of cached `VkFramebuffer` objects (diagnostics/tests).
    #[must_use]
    pub fn framebuffer_count(&self) -> usize {
        self.framebuffers.len()
    }

    /// Destroy all cached framebuffers and render passes (device must be idle).
    pub fn destroy(&mut self, device: &VulkanDevice) {
        let dev = device.device();
        for (_, fb) in self.framebuffers.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_framebuffer(fb, None) };
        }
        self.view_to_fbs.clear();
        for (_, rp) in self.render_passes.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_render_pass(rp, None) };
        }
    }
}
