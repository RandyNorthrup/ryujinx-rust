// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Real Vulkan post-processing (FXAA, SMAA) and scaling filter (FSR 1.0 EASU+RCAS,
//! Area) compute pipelines.
//!
//! Directly embeds the precompiled SPIR-V compute shaders and SMAA lookup-table
//! textures from upstream `Ryujinx.Graphics.Vulkan/Effects/`, using Ryujinx's
//! 4-set descriptor layout convention (`set 0`: UBOs, `set 1`: unused SSBO slot,
//! `set 2`: combined image samplers, `set 3`: storage output image).

use std::sync::Arc;

use ash::vk;
use ryujinx_graphics_gal::{DepthStencilMode, Format, SwizzleComponent, Target, TextureCreateInfo};

use crate::device::{VulkanDevice, VulkanError};
use crate::swapchain::PresentRegions;
use crate::texture::VulkanTexture;

// Embedded upstream SPIR-V compute shaders and SMAA lookup textures.
const FXAA_SPV: &[u8] = include_bytes!("shaders/Fxaa.spv");
const SMAA_EDGE_SPV: &[u8] = include_bytes!("shaders/SmaaEdge.spv");
const SMAA_BLEND_SPV: &[u8] = include_bytes!("shaders/SmaaBlend.spv");
const SMAA_NEIGHBOUR_SPV: &[u8] = include_bytes!("shaders/SmaaNeighbour.spv");
const AREA_SCALING_SPV: &[u8] = include_bytes!("shaders/AreaScaling.spv");
const FSR_SCALING_SPV: &[u8] = include_bytes!("shaders/FsrScaling.spv");
const FSR_SHARPENING_SPV: &[u8] = include_bytes!("shaders/FsrSharpening.spv");

const SMAA_AREA_TEX_BYTES: &[u8] = include_bytes!("textures/SmaaAreaTexture.bin");
const SMAA_SEARCH_TEX_BYTES: &[u8] = include_bytes!("textures/SmaaSearchTexture.bin");

/// Pixel block covered per workgroup by FXAA and SMAA (`16x16` threads * `4x4` texels).
const POST_PROCESS_GROUP_PIXELS: u32 = 64;
/// Pixel block covered per workgroup by Area and FSR scaling shaders.
const SCALING_GROUP_PIXELS: u32 = 16;

const SMAA_AREA_WIDTH: i32 = 160;
const SMAA_AREA_HEIGHT: i32 = 560;
const SMAA_SEARCH_WIDTH: i32 = 64;
const SMAA_SEARCH_HEIGHT: i32 = 16;

/// SMAA preset quality level (0 = Low, 1 = Medium, 2 = High, 3 = Ultra).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmaaQuality {
    /// Low quality preset.
    Low = 0,
    /// Medium quality preset.
    Medium = 1,
    /// High quality preset.
    High = 2,
    /// Ultra quality preset.
    Ultra = 3,
}

/// Convert raw little-endian SPIR-V bytes into a 4-byte-aligned `Vec<u32>`.
fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Write a slice of `f32` values into a `CpuToGpu` mapped allocation as little-endian bytes.
fn write_f32_ubo(alloc: &gpu_allocator::vulkan::Allocation, values: &[f32]) {
    if let Some(ptr) = alloc.mapped_ptr() {
        let byte_len = values.len() * 4;
        // SAFETY: the staging UBO buffer was allocated with at least `byte_len` bytes
        // and `CpuToGpu` guarantees host-visible mapped memory.
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<u8>(), byte_len) };
        for (i, &v) in values.iter().enumerate() {
            dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// Create a linear clamp-to-edge sampler for post-processing / scaling passes.
fn create_linear_sampler(device: &ash::Device) -> Result<vk::Sampler, VulkanError> {
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .max_lod(0.0);
    // SAFETY: valid create info; caller owns and destroys the sampler.
    Ok(unsafe { device.create_sampler(&info, None) }?)
}

/// Self-contained 4-set compute pipeline matching Ryujinx's effect shader layout:
/// - `set 0`: uniform buffers (`ubo_bindings`)
/// - `set 1`: empty placeholder layout
/// - `set 2`: combined image samplers (`sampler_bindings`)
/// - `set 3`: storage output image (binding `0`)
struct ComputePass {
    device: Arc<VulkanDevice>,
    set_layouts: [vk::DescriptorSetLayout; 4],
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set0: vk::DescriptorSet,
    set2: vk::DescriptorSet,
    set3: vk::DescriptorSet,
}

impl ComputePass {
    fn create_set_layouts(
        vk_dev: &ash::Device,
        ubo_bindings: &[u32],
        sampler_bindings: &[u32],
    ) -> Result<[vk::DescriptorSetLayout; 4], VulkanError> {
        let set0_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = ubo_bindings
            .iter()
            .map(|&b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set2_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = sampler_bindings
            .iter()
            .map(|&b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set3_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];

        // SAFETY: valid descriptor set layout create infos; owned by `ComputePass`.
        let sl0 = unsafe {
            vk_dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set0_bindings),
                None,
            )
        }?;
        let sl1 = unsafe {
            vk_dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None)
        }?;
        let sl2 = unsafe {
            vk_dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set2_bindings),
                None,
            )
        }?;
        let sl3 = unsafe {
            vk_dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set3_bindings),
                None,
            )
        }?;
        Ok([sl0, sl1, sl2, sl3])
    }

    fn new(
        device: &Arc<VulkanDevice>,
        spv_bytes: &[u8],
        ubo_bindings: &[u32],
        sampler_bindings: &[u32],
        spec_info: Option<&vk::SpecializationInfo<'_>>,
    ) -> Result<Self, VulkanError> {
        let vk_dev = device.device();
        let words = spv_words(spv_bytes);
        let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: `words` is a valid SPIR-V word stream; module destroyed after pipeline build.
        let module = unsafe { vk_dev.create_shader_module(&module_info, None) }?;

        let build = (|| -> Result<Self, VulkanError> {
            let set_layouts = Self::create_set_layouts(vk_dev, ubo_bindings, sampler_bindings)?;
            let [sl0, _, sl2, sl3] = set_layouts;

            let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            // SAFETY: valid layout create info.
            let pipeline_layout = unsafe { vk_dev.create_pipeline_layout(&pl_info, None) }?;

            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if let Some(spec) = spec_info {
                stage = stage.specialization_info(spec);
            }
            let cp_info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(pipeline_layout);
            // SAFETY: valid compute pipeline info.
            let pipelines = unsafe {
                vk_dev.create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None)
            }
            .map_err(|(_, e)| VulkanError::Vk(e))?;
            let pipeline = pipelines[0];

            let pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(u32::try_from(ubo_bindings.len()).unwrap_or(1).max(1)),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(u32::try_from(sampler_bindings.len()).unwrap_or(1).max(1)),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1),
            ];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(3)
                .pool_sizes(&pool_sizes);
            // SAFETY: valid descriptor pool create info.
            let pool = unsafe { vk_dev.create_descriptor_pool(&pool_info, None) }?;

            let alloc_layouts = [sl0, sl2, sl3];
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&alloc_layouts);
            // SAFETY: pool has capacity for all 3 sets.
            let sets = unsafe { vk_dev.allocate_descriptor_sets(&alloc_info) }?;

            Ok(Self {
                device: Arc::clone(device),
                set_layouts,
                pipeline_layout,
                pipeline,
                pool,
                set0: sets[0],
                set2: sets[1],
                set3: sets[2],
            })
        })();

        // SAFETY: shader module is no longer needed once compute pipeline is compiled.
        unsafe { vk_dev.destroy_shader_module(module, None) };
        build
    }

    fn update_descriptors(
        &self,
        ubos: &[(u32, vk::Buffer, u64)],
        samplers: &[(u32, vk::ImageView, vk::Sampler)],
        output_view: vk::ImageView,
    ) {
        let vk_dev = self.device.device();
        let buf_infos: Vec<vk::DescriptorBufferInfo> = ubos
            .iter()
            .map(|&(_, buffer, range)| {
                vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(0)
                    .range(range)
            })
            .collect();
        let sampler_infos: Vec<vk::DescriptorImageInfo> = samplers
            .iter()
            .map(|&(_, view, sampler)| {
                vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)
            })
            .collect();
        let out_info = [vk::DescriptorImageInfo::default()
            .image_view(output_view)
            .image_layout(vk::ImageLayout::GENERAL)];

        let mut writes: Vec<vk::WriteDescriptorSet<'_>> =
            Vec::with_capacity(ubos.len() + samplers.len() + 1);
        for (idx, &(binding, _, _)) in ubos.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set0)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&buf_infos[idx..=idx]),
            );
        }
        for (idx, &(binding, _, _)) in samplers.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set2)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&sampler_infos[idx..=idx]),
            );
        }
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(self.set3)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&out_info),
        );

        // SAFETY: all referenced buffers, views, samplers, and descriptor sets are valid.
        unsafe { vk_dev.update_descriptor_sets(&writes, &[]) };
    }

    /// Record compute bind + dispatch onto `cmd`.
    ///
    /// # Safety
    ///
    /// `cmd` must be a recording command buffer on `self.device`.
    unsafe fn record_dispatch(&self, cmd: vk::CommandBuffer, gx: u32, gy: u32) {
        let vk_dev = self.device.device();
        // SAFETY: per caller contract, `cmd` is recording; descriptors were updated.
        unsafe {
            vk_dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            vk_dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[self.set0],
                &[],
            );
            vk_dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                2,
                &[self.set2, self.set3],
                &[],
            );
            vk_dev.cmd_dispatch(cmd, gx.max(1), gy.max(1), 1);
        }
    }
}

impl Drop for ComputePass {
    fn drop(&mut self) {
        let vk_dev = self.device.device();
        // SAFETY: wait for GPU idle before destroying compute pipeline resources.
        unsafe {
            let _ = vk_dev.device_wait_idle();
            vk_dev.destroy_descriptor_pool(self.pool, None);
            vk_dev.destroy_pipeline(self.pipeline, None);
            vk_dev.destroy_pipeline_layout(self.pipeline_layout, None);
            for sl in self.set_layouts {
                vk_dev.destroy_descriptor_set_layout(sl, None);
            }
        }
    }
}

/// Record a color-image layout transition barrier.
///
/// # Safety
///
/// `cmd` must be recording on `vk_dev` and `image` must be valid.
unsafe fn image_barrier(
    vk_dev: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        )
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    // SAFETY: per caller contract.
    unsafe {
        vk_dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

/// Record a compute-to-compute memory barrier.
///
/// # Safety
///
/// `cmd` must be recording on `vk_dev`.
unsafe fn compute_barrier(vk_dev: &ash::Device, cmd: vk::CommandBuffer) {
    let mem = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
    // SAFETY: per caller contract.
    unsafe {
        vk_dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[mem],
            &[],
            &[],
        );
    }
}

// ---------------------------------------------------------------------------
// FXAA Post-Processing Effect
// ---------------------------------------------------------------------------

/// Fast Approximate Anti-Aliasing (`Fxaa.spv`) compute pass.
pub struct FxaaEffect {
    device: Arc<VulkanDevice>,
    pass: ComputePass,
    sampler: vk::Sampler,
    ubo_buf: vk::Buffer,
    ubo_alloc: Option<gpu_allocator::vulkan::Allocation>,
    output: Option<VulkanTexture>,
}

impl FxaaEffect {
    /// Create a new FXAA compute post-processing effect on `device`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if shader/pipeline/buffer creation fails.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VulkanError> {
        let pass = ComputePass::new(&device, FXAA_SPV, &[2], &[1], None)?;
        let sampler = create_linear_sampler(device.device())?;
        let (ubo_buf, ubo_alloc) = device.create_host_buffer(
            64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            gpu_allocator::MemoryLocation::CpuToGpu,
        )?;
        Ok(Self {
            device,
            pass,
            sampler,
            ubo_buf,
            ubo_alloc: Some(ubo_alloc),
            output: None,
        })
    }

    /// Run FXAA on `input` and return the antialiased output [`VulkanTexture`].
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if allocation or GPU submission fails.
    ///
    /// # Panics
    ///
    /// Never panics; internal output texture is initialized before unwrap.
    #[allow(clippy::cast_precision_loss)]
    pub fn run(&mut self, input: &VulkanTexture) -> Result<&VulkanTexture, VulkanError> {
        let (w, h) = (input.width().max(1), input.height().max(1));
        if self
            .output
            .as_ref()
            .is_none_or(|t| t.width() != w || t.height() != h)
        {
            self.output = Some(VulkanTexture::new(Arc::clone(&self.device), w, h)?);
        }
        let out = self.output.as_ref().expect("output allocated above");

        if let Some(ref alloc) = self.ubo_alloc {
            write_f32_ubo(alloc, &[w as f32, h as f32]);
        }
        self.pass.update_descriptors(
            &[(2, self.ubo_buf, 8)],
            &[(1, input.sampled_view(), self.sampler)],
            out.sampled_view(),
        );

        let _ = self.device.flush();
        let vk_dev = self.device.device();
        let in_img = input.image();
        let in_layout = input.current_layout();
        let out_img = out.image();
        let out_layout = out.current_layout();
        let gx = w.div_ceil(POST_PROCESS_GROUP_PIXELS);
        let gy = h.div_ceil(POST_PROCESS_GROUP_PIXELS);

        self.device.one_time_submit(|cmd| {
            // SAFETY: valid recording command buffer and live textures.
            unsafe {
                image_barrier(vk_dev, cmd, in_img, in_layout, vk::ImageLayout::GENERAL);
                image_barrier(vk_dev, cmd, out_img, out_layout, vk::ImageLayout::GENERAL);
                self.pass.record_dispatch(cmd, gx, gy);
                compute_barrier(vk_dev, cmd);
            }
        })?;
        input.set_layout(vk::ImageLayout::GENERAL);
        out.set_layout(vk::ImageLayout::GENERAL);
        Ok(self.output.as_ref().expect("output present"))
    }

    /// The most recently rendered output texture, if [`run`](Self::run) has succeeded.
    #[must_use]
    pub const fn output_texture(&self) -> Option<&VulkanTexture> {
        self.output.as_ref()
    }
}

impl Drop for FxaaEffect {
    fn drop(&mut self) {
        let vk_dev = self.device.device();
        // SAFETY: wait for GPU idle before destroying sampler and UBO.
        unsafe {
            let _ = vk_dev.device_wait_idle();
            vk_dev.destroy_sampler(self.sampler, None);
        }
        if let Some(alloc) = self.ubo_alloc.take() {
            self.device.destroy_buffer_alloc(self.ubo_buf, alloc);
        }
    }
}

// ---------------------------------------------------------------------------
// SMAA Post-Processing Effect (3-pass Edge -> Blend -> Neighbour)
// ---------------------------------------------------------------------------

/// Subpixel Morphological Anti-Aliasing (`SmaaEdge`/`SmaaBlend`/`SmaaNeighbour`)
/// 3-pass compute pipeline with embedded Area (`R8G8_UNORM`) and Search (`R8_UNORM`) LUTs.
pub struct SmaaEffect {
    device: Arc<VulkanDevice>,
    quality: SmaaQuality,
    compiled_dims: (u32, u32),
    edge_pass: Option<ComputePass>,
    blend_pass: Option<ComputePass>,
    neighbour_pass: Option<ComputePass>,
    sampler: vk::Sampler,
    ubo_buf: vk::Buffer,
    ubo_alloc: Option<gpu_allocator::vulkan::Allocation>,
    area_tex: VulkanTexture,
    search_tex: VulkanTexture,
    edge_tex: Option<VulkanTexture>,
    blend_tex: Option<VulkanTexture>,
    output_tex: Option<VulkanTexture>,
}

impl SmaaEffect {
    /// Create a new SMAA 3-pass compute effect and upload its Area/Search LUTs.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if texture, sampler, or buffer creation fails.
    pub fn new(device: Arc<VulkanDevice>, quality: SmaaQuality) -> Result<Self, VulkanError> {
        let sampler = create_linear_sampler(device.device())?;
        let (ubo_buf, ubo_alloc) = device.create_host_buffer(
            64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            gpu_allocator::MemoryLocation::CpuToGpu,
        )?;

        let area_info = TextureCreateInfo {
            width: SMAA_AREA_WIDTH,
            height: SMAA_AREA_HEIGHT,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 2,
            format: Format::R8G8Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let search_info = TextureCreateInfo {
            width: SMAA_SEARCH_WIDTH,
            height: SMAA_SEARCH_HEIGHT,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_pixel: 1,
            format: Format::R8Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let area_tex = VulkanTexture::from_create_info(Arc::clone(&device), &area_info)?;
        let search_tex = VulkanTexture::from_create_info(Arc::clone(&device), &search_info)?;
        ryujinx_graphics_gal::Texture::set_data(&area_tex, SMAA_AREA_TEX_BYTES.to_vec());
        ryujinx_graphics_gal::Texture::set_data(&search_tex, SMAA_SEARCH_TEX_BYTES.to_vec());

        Ok(Self {
            device,
            quality,
            compiled_dims: (0, 0),
            edge_pass: None,
            blend_pass: None,
            neighbour_pass: None,
            sampler,
            ubo_buf,
            ubo_alloc: Some(ubo_alloc),
            area_tex,
            search_tex,
            edge_tex: None,
            blend_tex: None,
            output_tex: None,
        })
    }

    /// Update the SMAA preset quality (triggers pipeline recompilation on next run).
    pub fn set_quality(&mut self, quality: SmaaQuality) {
        if self.quality != quality {
            self.quality = quality;
            self.compiled_dims = (0, 0);
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn rebuild_for_dims(&mut self, w: u32, h: u32) -> Result<(), VulkanError> {
        let q = self.quality as i32;
        let mut spec_bytes = [0u8; 24];
        spec_bytes[0..4].copy_from_slice(&i32::from(q == 0).to_ne_bytes());
        spec_bytes[4..8].copy_from_slice(&i32::from(q == 1).to_ne_bytes());
        spec_bytes[8..12].copy_from_slice(&i32::from(q == 2).to_ne_bytes());
        spec_bytes[12..16].copy_from_slice(&i32::from(q == 3).to_ne_bytes());
        spec_bytes[16..20].copy_from_slice(&(w as f32).to_ne_bytes());
        spec_bytes[20..24].copy_from_slice(&(h as f32).to_ne_bytes());

        let entries = [
            vk::SpecializationMapEntry {
                constant_id: 0,
                offset: 0,
                size: 4,
            },
            vk::SpecializationMapEntry {
                constant_id: 1,
                offset: 4,
                size: 4,
            },
            vk::SpecializationMapEntry {
                constant_id: 2,
                offset: 8,
                size: 4,
            },
            vk::SpecializationMapEntry {
                constant_id: 3,
                offset: 12,
                size: 4,
            },
            vk::SpecializationMapEntry {
                constant_id: 4,
                offset: 16,
                size: 4,
            },
            vk::SpecializationMapEntry {
                constant_id: 5,
                offset: 20,
                size: 4,
            },
        ];
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&spec_bytes);

        self.edge_pass = Some(ComputePass::new(
            &self.device,
            SMAA_EDGE_SPV,
            &[2],
            &[1],
            Some(&spec_info),
        )?);
        self.blend_pass = Some(ComputePass::new(
            &self.device,
            SMAA_BLEND_SPV,
            &[2],
            &[1, 3, 4],
            Some(&spec_info),
        )?);
        self.neighbour_pass = Some(ComputePass::new(
            &self.device,
            SMAA_NEIGHBOUR_SPV,
            &[2],
            &[1, 3],
            Some(&spec_info),
        )?);

        self.edge_tex = Some(VulkanTexture::new(Arc::clone(&self.device), w, h)?);
        self.blend_tex = Some(VulkanTexture::new(Arc::clone(&self.device), w, h)?);
        self.output_tex = Some(VulkanTexture::new(Arc::clone(&self.device), w, h)?);
        self.compiled_dims = (w, h);
        Ok(())
    }

    /// Run all three SMAA compute passes on `input` and return the output texture.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if shader/texture allocation or submission fails.
    ///
    /// # Panics
    ///
    /// Never panics; internal passes and textures are rebuilt before use.
    #[allow(clippy::cast_precision_loss)]
    pub fn run(&mut self, input: &VulkanTexture) -> Result<&VulkanTexture, VulkanError> {
        let (w, h) = (input.width().max(1), input.height().max(1));
        if self.compiled_dims != (w, h) || self.output_tex.is_none() {
            self.rebuild_for_dims(w, h)?;
        }

        if let Some(ref alloc) = self.ubo_alloc {
            write_f32_ubo(alloc, &[w as f32, h as f32]);
        }

        let edge_tex = self.edge_tex.as_ref().expect("edge tex");
        let blend_tex = self.blend_tex.as_ref().expect("blend tex");
        let output_tex = self.output_tex.as_ref().expect("output tex");
        let edge_pass = self.edge_pass.as_ref().expect("edge pass");
        let blend_pass = self.blend_pass.as_ref().expect("blend pass");
        let neighbour_pass = self.neighbour_pass.as_ref().expect("neighbour pass");

        edge_pass.update_descriptors(
            &[(2, self.ubo_buf, 8)],
            &[(1, input.sampled_view(), self.sampler)],
            edge_tex.sampled_view(),
        );
        blend_pass.update_descriptors(
            &[(2, self.ubo_buf, 8)],
            &[
                (1, edge_tex.sampled_view(), self.sampler),
                (3, self.area_tex.sampled_view(), self.sampler),
                (4, self.search_tex.sampled_view(), self.sampler),
            ],
            blend_tex.sampled_view(),
        );
        neighbour_pass.update_descriptors(
            &[(2, self.ubo_buf, 8)],
            &[
                (1, input.sampled_view(), self.sampler),
                (3, blend_tex.sampled_view(), self.sampler),
            ],
            output_tex.sampled_view(),
        );

        let _ = self.device.flush();
        let vk_dev = self.device.device();
        let gx = w.div_ceil(POST_PROCESS_GROUP_PIXELS);
        let gy = h.div_ceil(POST_PROCESS_GROUP_PIXELS);
        let clear = vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 1.0],
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);

        self.device.one_time_submit(|cmd| {
            // SAFETY: valid recording command buffer and live textures.
            unsafe {
                image_barrier(
                    vk_dev,
                    cmd,
                    input.image(),
                    input.current_layout(),
                    vk::ImageLayout::GENERAL,
                );
                image_barrier(
                    vk_dev,
                    cmd,
                    self.area_tex.image(),
                    self.area_tex.current_layout(),
                    vk::ImageLayout::GENERAL,
                );
                image_barrier(
                    vk_dev,
                    cmd,
                    self.search_tex.image(),
                    self.search_tex.current_layout(),
                    vk::ImageLayout::GENERAL,
                );
                image_barrier(
                    vk_dev,
                    cmd,
                    edge_tex.image(),
                    edge_tex.current_layout(),
                    vk::ImageLayout::GENERAL,
                );
                image_barrier(
                    vk_dev,
                    cmd,
                    blend_tex.image(),
                    blend_tex.current_layout(),
                    vk::ImageLayout::GENERAL,
                );
                image_barrier(
                    vk_dev,
                    cmd,
                    output_tex.image(),
                    output_tex.current_layout(),
                    vk::ImageLayout::GENERAL,
                );

                vk_dev.cmd_clear_color_image(
                    cmd,
                    edge_tex.image(),
                    vk::ImageLayout::GENERAL,
                    &clear,
                    &[range],
                );
                vk_dev.cmd_clear_color_image(
                    cmd,
                    blend_tex.image(),
                    vk::ImageLayout::GENERAL,
                    &clear,
                    &[range],
                );
                image_barrier(
                    vk_dev,
                    cmd,
                    edge_tex.image(),
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                );
                image_barrier(
                    vk_dev,
                    cmd,
                    blend_tex.image(),
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                );

                edge_pass.record_dispatch(cmd, gx, gy);
                compute_barrier(vk_dev, cmd);

                blend_pass.record_dispatch(cmd, gx, gy);
                compute_barrier(vk_dev, cmd);

                neighbour_pass.record_dispatch(cmd, gx, gy);
                compute_barrier(vk_dev, cmd);
            }
        })?;

        input.set_layout(vk::ImageLayout::GENERAL);
        self.area_tex.set_layout(vk::ImageLayout::GENERAL);
        self.search_tex.set_layout(vk::ImageLayout::GENERAL);
        edge_tex.set_layout(vk::ImageLayout::GENERAL);
        blend_tex.set_layout(vk::ImageLayout::GENERAL);
        output_tex.set_layout(vk::ImageLayout::GENERAL);

        Ok(self.output_tex.as_ref().expect("output tex"))
    }

    /// The most recently rendered output texture, if [`run`](Self::run) has succeeded.
    #[must_use]
    pub const fn output_texture(&self) -> Option<&VulkanTexture> {
        self.output_tex.as_ref()
    }
}

impl Drop for SmaaEffect {
    fn drop(&mut self) {
        let vk_dev = self.device.device();
        // SAFETY: wait for GPU idle before destroying sampler and UBO.
        unsafe {
            let _ = vk_dev.device_wait_idle();
            vk_dev.destroy_sampler(self.sampler, None);
        }
        if let Some(alloc) = self.ubo_alloc.take() {
            self.device.destroy_buffer_alloc(self.ubo_buf, alloc);
        }
    }
}

// ---------------------------------------------------------------------------
// Area Scaling Filter
// ---------------------------------------------------------------------------

/// Area-average scaling filter (`AreaScaling.spv`) compute pass.
pub struct AreaScalingEffect {
    device: Arc<VulkanDevice>,
    pass: ComputePass,
    sampler: vk::Sampler,
    ubo_buf: vk::Buffer,
    ubo_alloc: Option<gpu_allocator::vulkan::Allocation>,
    output: Option<VulkanTexture>,
}

impl AreaScalingEffect {
    /// Create a new area scaling filter compute pipeline on `device`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if pipeline or resource creation fails.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VulkanError> {
        let pass = ComputePass::new(&device, AREA_SCALING_SPV, &[2], &[1], None)?;
        let sampler = create_linear_sampler(device.device())?;
        let (ubo_buf, ubo_alloc) = device.create_host_buffer(
            64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            gpu_allocator::MemoryLocation::CpuToGpu,
        )?;
        Ok(Self {
            device,
            pass,
            sampler,
            ubo_buf,
            ubo_alloc: Some(ubo_alloc),
            output: None,
        })
    }

    /// Run area scaling from `input` into a `dst_width`x`dst_height` output
    /// texture using `regions`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if allocation or GPU submission fails.
    ///
    /// # Panics
    ///
    /// Never panics; output texture is allocated before use.
    #[allow(clippy::cast_precision_loss)]
    pub fn run(
        &mut self,
        input: &VulkanTexture,
        dst_width: u32,
        dst_height: u32,
        regions: PresentRegions,
    ) -> Result<&VulkanTexture, VulkanError> {
        let (dw, dh) = (dst_width.max(1), dst_height.max(1));
        if self
            .output
            .as_ref()
            .is_none_or(|t| t.width() != dw || t.height() != dh)
        {
            self.output = Some(VulkanTexture::new(Arc::clone(&self.device), dw, dh)?);
        }
        let out = self.output.as_ref().expect("output allocated");

        let dims = [
            regions.src_x0 as f32,
            regions.src_x1 as f32,
            regions.src_y0 as f32,
            regions.src_y1 as f32,
            regions.dst_x0 as f32,
            regions.dst_x1 as f32,
            regions.dst_y0 as f32,
            regions.dst_y1 as f32,
        ];
        if let Some(ref alloc) = self.ubo_alloc {
            write_f32_ubo(alloc, &dims);
        }
        self.pass.update_descriptors(
            &[(2, self.ubo_buf, 32)],
            &[(1, input.sampled_view(), self.sampler)],
            out.sampled_view(),
        );

        let _ = self.device.flush();
        let vk_dev = self.device.device();
        let gx = dw.div_ceil(SCALING_GROUP_PIXELS);
        let gy = dh.div_ceil(SCALING_GROUP_PIXELS);
        let clear = vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 1.0],
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);

        self.device.one_time_submit(|cmd| {
            // SAFETY: valid recording command buffer and live textures.
            unsafe {
                image_barrier(
                    vk_dev,
                    cmd,
                    input.image(),
                    input.current_layout(),
                    vk::ImageLayout::GENERAL,
                );
                image_barrier(
                    vk_dev,
                    cmd,
                    out.image(),
                    out.current_layout(),
                    vk::ImageLayout::GENERAL,
                );
                vk_dev.cmd_clear_color_image(
                    cmd,
                    out.image(),
                    vk::ImageLayout::GENERAL,
                    &clear,
                    &[range],
                );
                image_barrier(
                    vk_dev,
                    cmd,
                    out.image(),
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                );
                self.pass.record_dispatch(cmd, gx, gy);
                compute_barrier(vk_dev, cmd);
            }
        })?;
        input.set_layout(vk::ImageLayout::GENERAL);
        out.set_layout(vk::ImageLayout::GENERAL);
        Ok(self.output.as_ref().expect("output present"))
    }

    /// The most recently rendered output texture, if [`run`](Self::run) has succeeded.
    #[must_use]
    pub const fn output_texture(&self) -> Option<&VulkanTexture> {
        self.output.as_ref()
    }
}

impl Drop for AreaScalingEffect {
    fn drop(&mut self) {
        let vk_dev = self.device.device();
        // SAFETY: wait for GPU idle before destroying sampler and UBO.
        unsafe {
            let _ = vk_dev.device_wait_idle();
            vk_dev.destroy_sampler(self.sampler, None);
        }
        if let Some(alloc) = self.ubo_alloc.take() {
            self.device.destroy_buffer_alloc(self.ubo_buf, alloc);
        }
    }
}

// ---------------------------------------------------------------------------
// AMD FidelityFX Super Resolution 1.0 (EASU + RCAS) Scaling Filter
// ---------------------------------------------------------------------------

/// AMD `FidelityFX` Super Resolution 1.0 (`FsrScaling.spv` EASU +
/// `FsrSharpening.spv` RCAS) 2-pass compute scaling filter.
pub struct FsrScalingEffect {
    device: Arc<VulkanDevice>,
    scaling_pass: ComputePass,
    sharpening_pass: ComputePass,
    sampler: vk::Sampler,
    dims_buf: vk::Buffer,
    dims_alloc: Option<gpu_allocator::vulkan::Allocation>,
    sharp_buf: vk::Buffer,
    sharp_alloc: Option<gpu_allocator::vulkan::Allocation>,
    intermediary: Option<VulkanTexture>,
    output: Option<VulkanTexture>,
    level: f32,
}

impl FsrScalingEffect {
    /// Create a new FSR 1.0 (EASU + RCAS) compute scaling filter on `device`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if shader/pipeline/buffer creation fails.
    pub fn new(device: Arc<VulkanDevice>, level: f32) -> Result<Self, VulkanError> {
        let scaling_pass = ComputePass::new(&device, FSR_SCALING_SPV, &[2], &[1], None)?;
        let sharpening_pass =
            ComputePass::new(&device, FSR_SHARPENING_SPV, &[2, 3, 4], &[1], None)?;
        let sampler = create_linear_sampler(device.device())?;
        let (dims_buf, dims_alloc) = device.create_host_buffer(
            64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            gpu_allocator::MemoryLocation::CpuToGpu,
        )?;
        let (sharp_buf, sharp_alloc) = device.create_host_buffer(
            64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            gpu_allocator::MemoryLocation::CpuToGpu,
        )?;
        Ok(Self {
            device,
            scaling_pass,
            sharpening_pass,
            sampler,
            dims_buf,
            dims_alloc: Some(dims_alloc),
            sharp_buf,
            sharp_alloc: Some(sharp_alloc),
            intermediary: None,
            output: None,
            level: level.max(0.01),
        })
    }

    /// Update the RCAS sharpening level (matching C# `MathF.Max(0.01f, value)`).
    pub const fn set_level(&mut self, level: f32) {
        self.level = level.max(0.01);
    }

    /// Run FSR 1.0 EASU scaling + RCAS sharpening from `input` into a
    /// `dst_width`x`dst_height` output texture using `regions`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if allocation or GPU submission fails.
    ///
    /// # Panics
    ///
    /// Never panics; internal textures are allocated before use.
    #[allow(clippy::cast_precision_loss)]
    pub fn run(
        &mut self,
        input: &VulkanTexture,
        dst_width: u32,
        dst_height: u32,
        regions: PresentRegions,
    ) -> Result<&VulkanTexture, VulkanError> {
        let (dw, dh) = (dst_width.max(1), dst_height.max(1));
        if self
            .intermediary
            .as_ref()
            .is_none_or(|t| t.width() != dw || t.height() != dh)
        {
            self.intermediary = Some(VulkanTexture::new(Arc::clone(&self.device), dw, dh)?);
            self.output = Some(VulkanTexture::new(Arc::clone(&self.device), dw, dh)?);
        }
        let inter = self.intermediary.as_ref().expect("intermediary allocated");
        let out = self.output.as_ref().expect("output allocated");

        let src_w = (regions.src_x1 - regions.src_x0).abs() as f32;
        let src_h = (regions.src_y1 - regions.src_y0).abs() as f32;
        let scale_x = src_w / (input.width().max(1) as f32);
        let scale_y = src_h / (input.height().max(1) as f32);

        let dims = [
            regions.src_x0 as f32,
            regions.src_x1 as f32,
            regions.src_y0 as f32,
            regions.src_y1 as f32,
            regions.dst_x0 as f32,
            regions.dst_x1 as f32,
            regions.dst_y0 as f32,
            regions.dst_y1 as f32,
            scale_x,
            scale_y,
        ];
        if let Some(ref alloc) = self.dims_alloc {
            write_f32_ubo(alloc, &dims);
        }
        let sharpness = (self.level * 0.01).mul_add(-1.5, 1.5);
        if let Some(ref alloc) = self.sharp_alloc {
            write_f32_ubo(alloc, &[sharpness]);
        }

        self.scaling_pass.update_descriptors(
            &[(2, self.dims_buf, 40)],
            &[(1, input.sampled_view(), self.sampler)],
            inter.sampled_view(),
        );
        self.sharpening_pass.update_descriptors(
            &[
                (2, self.dims_buf, 40),
                (3, self.dims_buf, 40),
                (4, self.sharp_buf, 4),
            ],
            &[(1, inter.sampled_view(), self.sampler)],
            out.sampled_view(),
        );

        let _ = self.device.flush();
        let vk_dev = self.device.device();
        let gx = dw.div_ceil(SCALING_GROUP_PIXELS);
        let gy = dh.div_ceil(SCALING_GROUP_PIXELS);
        let clear = vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 1.0],
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);

        self.device.one_time_submit(|cmd| {
            // SAFETY: valid recording command buffer and live textures.
            unsafe {
                image_barrier(
                    vk_dev,
                    cmd,
                    input.image(),
                    input.current_layout(),
                    vk::ImageLayout::GENERAL,
                );
                image_barrier(
                    vk_dev,
                    cmd,
                    inter.image(),
                    inter.current_layout(),
                    vk::ImageLayout::GENERAL,
                );
                image_barrier(
                    vk_dev,
                    cmd,
                    out.image(),
                    out.current_layout(),
                    vk::ImageLayout::GENERAL,
                );

                vk_dev.cmd_clear_color_image(
                    cmd,
                    inter.image(),
                    vk::ImageLayout::GENERAL,
                    &clear,
                    &[range],
                );
                image_barrier(
                    vk_dev,
                    cmd,
                    inter.image(),
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                );

                self.scaling_pass.record_dispatch(cmd, gx, gy);
                compute_barrier(vk_dev, cmd);

                self.sharpening_pass.record_dispatch(cmd, gx, gy);
                compute_barrier(vk_dev, cmd);
            }
        })?;

        input.set_layout(vk::ImageLayout::GENERAL);
        inter.set_layout(vk::ImageLayout::GENERAL);
        out.set_layout(vk::ImageLayout::GENERAL);
        Ok(self.output.as_ref().expect("output present"))
    }

    /// The most recently rendered output texture, if [`run`](Self::run) has succeeded.
    #[must_use]
    pub const fn output_texture(&self) -> Option<&VulkanTexture> {
        self.output.as_ref()
    }
}

impl Drop for FsrScalingEffect {
    fn drop(&mut self) {
        let vk_dev = self.device.device();
        // SAFETY: wait for GPU idle before destroying sampler and UBOs.
        unsafe {
            let _ = vk_dev.device_wait_idle();
            vk_dev.destroy_sampler(self.sampler, None);
        }
        if let Some(alloc) = self.dims_alloc.take() {
            self.device.destroy_buffer_alloc(self.dims_buf, alloc);
        }
        if let Some(alloc) = self.sharp_alloc.take() {
            self.device.destroy_buffer_alloc(self.sharp_buf, alloc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AreaScalingEffect, FsrScalingEffect, FxaaEffect, SmaaEffect, SmaaQuality};
    use crate::device::VulkanDevice;
    use crate::swapchain::compute_present_regions;
    use crate::texture::VulkanTexture;
    use ash::vk;
    use ryujinx_graphics_gal::ImageCrop;
    use std::sync::Arc;

    fn make_checkerboard(device: &Arc<VulkanDevice>, w: u32, h: u32) -> VulkanTexture {
        let tex = VulkanTexture::new(Arc::clone(device), w, h).expect("texture");
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let c = if ((x / 4) + (y / 4)) % 2 == 0 {
                    [220u8, 60, 40, 255]
                } else {
                    [40u8, 180, 220, 255]
                };
                let off = ((y * w + x) * 4) as usize;
                pixels[off..off + 4].copy_from_slice(&c);
            }
        }
        tex.upload(&pixels).expect("upload");
        tex
    }

    #[test]
    fn fxaa_smaa_area_and_fsr_execute_on_real_vulkan_device() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let input = make_checkerboard(&device, 64, 64);

        // 1. FXAA
        let mut fxaa = FxaaEffect::new(Arc::clone(&device)).expect("FXAA init");
        let fxaa_out = fxaa.run(&input).expect("FXAA run");
        let fxaa_bytes = fxaa_out.download().expect("FXAA readback");
        assert_eq!(fxaa_bytes.len(), 64 * 64 * 4);
        assert!(
            fxaa_bytes.iter().any(|&b| b > 100),
            "FXAA produced non-black output"
        );

        // 2. SMAA (3-pass Edge -> Blend -> Neighbour)
        let mut smaa = SmaaEffect::new(Arc::clone(&device), SmaaQuality::High).expect("SMAA init");
        let smaa_out = smaa.run(&input).expect("SMAA run");
        let smaa_bytes = smaa_out.download().expect("SMAA readback");
        assert_eq!(smaa_bytes.len(), 64 * 64 * 4);
        assert!(
            smaa_bytes.iter().any(|&b| b > 100),
            "SMAA produced non-black output"
        );

        let regions = compute_present_regions(
            vk::Extent2D {
                width: 64,
                height: 64,
            },
            vk::Extent2D {
                width: 128,
                height: 128,
            },
            ImageCrop {
                left: 0,
                right: 64,
                top: 0,
                bottom: 64,
                flip_x: false,
                flip_y: false,
                is_stretched: true,
                aspect_ratio_x: 1.0,
                aspect_ratio_y: 1.0,
            },
        );

        // 3. Area scaling filter
        let mut area = AreaScalingEffect::new(Arc::clone(&device)).expect("Area init");
        let area_out = area.run(&input, 128, 128, regions).expect("Area run");
        let area_bytes = area_out.download().expect("Area readback");
        assert_eq!(area_bytes.len(), 128 * 128 * 4);
        assert!(
            area_bytes.iter().any(|&b| b > 100),
            "Area scaling produced non-black output"
        );

        // 4. FSR 1.0 (EASU + RCAS)
        let mut fsr = FsrScalingEffect::new(Arc::clone(&device), 80.0).expect("FSR init");
        let fsr_out = fsr.run(&input, 128, 128, regions).expect("FSR run");
        let fsr_bytes = fsr_out.download().expect("FSR readback");
        assert_eq!(fsr_bytes.len(), 128 * 128 * 4);
        assert!(
            fsr_bytes.iter().any(|&b| b > 100),
            "FSR scaling produced non-black output"
        );
    }
}
