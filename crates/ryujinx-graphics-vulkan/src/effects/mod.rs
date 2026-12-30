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

use crate::cb_pool::{CommandRecorder, DeferredResource};
use crate::checkpoints::CheckpointKind;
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

/// Host-written slice inside [`CommandRecorder`]'s staging ring bound as a
/// `UNIFORM_BUFFER` descriptor for the active batched submission.
#[derive(Clone, Copy)]
struct UboSlice {
    buffer: vk::Buffer,
    offset: u64,
    range: u64,
}

/// Allocate a 256-byte-aligned UBO slice from `rec`'s persistently-mapped
/// staging ring and populate it with little-endian `f32` values.
///
/// Each dispatch receives a fresh, immutable slice pinned to the active
/// submission so consecutive in-flight frames never overwrite live UBO data
/// and never require synchronous GPU waits.
fn alloc_ubo_f32(
    rec: &mut CommandRecorder,
    device: &VulkanDevice,
    values: &[f32],
) -> Result<UboSlice, VulkanError> {
    let byte_len = values.len() * 4;
    let (buffer, offset, ptr) = rec
        .alloc_staging(device, byte_len, 256)?
        .ok_or(VulkanError::Vk(vk::Result::ERROR_OUT_OF_HOST_MEMORY))?;
    // SAFETY: `alloc_staging` returned an exclusive host-mapped slice of at
    // least `byte_len` bytes, 256-byte aligned (satisfying worst-case Vulkan
    // `minUniformBufferOffsetAlignment`), kept alive until this submission retires.
    let dst = unsafe { std::slice::from_raw_parts_mut(ptr, byte_len) };
    for (i, &v) in values.iter().enumerate() {
        dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(UboSlice {
        buffer,
        offset,
        range: u64::try_from(byte_len).unwrap_or(u64::MAX),
    })
}

/// Transient per-dispatch descriptor sets allocated from the active
/// [`CommandRecorder`] slot's recycled pool chain.
#[derive(Clone, Copy)]
struct PassDescriptorSets {
    set0: vk::DescriptorSet,
    set2: vk::DescriptorSet,
    set3: vk::DescriptorSet,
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
    // SAFETY: valid create info; caller owns and defers destruction of the sampler.
    Ok(unsafe { device.create_sampler(&info, None) }?)
}

/// Self-contained 4-set compute pipeline matching Ryujinx's effect shader layout:
/// - `set 0`: uniform buffers (`ubo_bindings`)
/// - `set 1`: empty placeholder layout
/// - `set 2`: combined image samplers (`sampler_bindings`)
/// - `set 3`: storage output image (binding `0`)
///
/// Descriptor sets are allocated transiently per dispatch from the active
/// [`CommandRecorder`] slot so back-to-back in-flight frames never mutate a
/// descriptor set still referenced by pending GPU work.
struct ComputePass {
    device: Arc<VulkanDevice>,
    set_layouts: [vk::DescriptorSetLayout; 4],
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    ubo_count: u32,
    sampler_count: u32,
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

        // SAFETY: valid descriptor set layout create infos; owned by `ComputePass`
        // (cleaned up immediately if a subsequent layout fails to create).
        let sl0 = unsafe {
            vk_dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set0_bindings),
                None,
            )
        }?;
        let sl1 = match unsafe {
            vk_dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None)
        } {
            Ok(sl) => sl,
            Err(e) => {
                // SAFETY: `sl0` was created above and is unused.
                unsafe { vk_dev.destroy_descriptor_set_layout(sl0, None) };
                return Err(e.into());
            }
        };
        let sl2 = match unsafe {
            vk_dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set2_bindings),
                None,
            )
        } {
            Ok(sl) => sl,
            Err(e) => {
                // SAFETY: `sl0` and `sl1` were created above and are unused.
                unsafe {
                    vk_dev.destroy_descriptor_set_layout(sl1, None);
                    vk_dev.destroy_descriptor_set_layout(sl0, None);
                }
                return Err(e.into());
            }
        };
        let sl3 = match unsafe {
            vk_dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set3_bindings),
                None,
            )
        } {
            Ok(sl) => sl,
            Err(e) => {
                // SAFETY: `sl0`, `sl1`, and `sl2` were created above and are unused.
                unsafe {
                    vk_dev.destroy_descriptor_set_layout(sl2, None);
                    vk_dev.destroy_descriptor_set_layout(sl1, None);
                    vk_dev.destroy_descriptor_set_layout(sl0, None);
                }
                return Err(e.into());
            }
        };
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

            let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            // SAFETY: valid layout create info.
            let pipeline_layout = match unsafe { vk_dev.create_pipeline_layout(&pl_info, None) } {
                Ok(pl) => pl,
                Err(e) => {
                    // SAFETY: `set_layouts` were created above and are unused.
                    unsafe {
                        for sl in set_layouts {
                            vk_dev.destroy_descriptor_set_layout(sl, None);
                        }
                    }
                    return Err(e.into());
                }
            };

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
            let pipeline = match unsafe {
                vk_dev.create_compute_pipelines(device.pipeline_cache_handle(), &[cp_info], None)
            } {
                Ok(pipelines) => pipelines[0],
                Err((_, e)) => {
                    // SAFETY: `pipeline_layout` and `set_layouts` were created above and are unused.
                    unsafe {
                        vk_dev.destroy_pipeline_layout(pipeline_layout, None);
                        for sl in set_layouts {
                            vk_dev.destroy_descriptor_set_layout(sl, None);
                        }
                    }
                    return Err(VulkanError::Vk(e));
                }
            };

            Ok(Self {
                device: Arc::clone(device),
                set_layouts,
                pipeline_layout,
                pipeline,
                ubo_count: u32::try_from(ubo_bindings.len()).unwrap_or(1).max(1),
                sampler_count: u32::try_from(sampler_bindings.len()).unwrap_or(1).max(1),
            })
        })();

        // SAFETY: shader module is no longer needed once compute pipeline is compiled.
        unsafe { vk_dev.destroy_shader_module(module, None) };
        build
    }

    /// Allocate fresh per-slot descriptor sets from `rec` and populate them for
    /// this dispatch.
    fn prepare_descriptors(
        &self,
        rec: &mut CommandRecorder,
        ubos: &[(u32, UboSlice)],
        samplers: &[(u32, vk::ImageView, vk::Sampler, vk::ImageLayout)],
        output_view: vk::ImageView,
    ) -> Result<PassDescriptorSets, VulkanError> {
        let set0 = rec.allocate_descriptor_set(
            &self.device,
            self.set_layouts[0],
            self.ubo_count,
            false,
            &[(vk::DescriptorType::UNIFORM_BUFFER, self.ubo_count)],
            None,
        )?;
        let set2 = rec.allocate_descriptor_set(
            &self.device,
            self.set_layouts[2],
            self.sampler_count,
            false,
            &[(
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                self.sampler_count,
            )],
            None,
        )?;
        let set3 = rec.allocate_descriptor_set(
            &self.device,
            self.set_layouts[3],
            1,
            false,
            &[(vk::DescriptorType::STORAGE_IMAGE, 1)],
            None,
        )?;

        let vk_dev = self.device.device();
        let buf_infos: Vec<vk::DescriptorBufferInfo> = ubos
            .iter()
            .map(|&(_, ubo)| {
                vk::DescriptorBufferInfo::default()
                    .buffer(ubo.buffer)
                    .offset(ubo.offset)
                    .range(ubo.range)
            })
            .collect();
        let sampler_infos: Vec<vk::DescriptorImageInfo> = samplers
            .iter()
            .map(|&(_, view, sampler, layout)| {
                vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(view)
                    .image_layout(layout)
            })
            .collect();
        let out_info = [vk::DescriptorImageInfo::default()
            .image_view(output_view)
            .image_layout(vk::ImageLayout::GENERAL)];

        let mut writes: Vec<vk::WriteDescriptorSet<'_>> =
            Vec::with_capacity(ubos.len() + samplers.len() + 1);
        for (idx, &(binding, _)) in ubos.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set0)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&buf_infos[idx..=idx]),
            );
        }
        for (idx, &(binding, _, _, _)) in samplers.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set2)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&sampler_infos[idx..=idx]),
            );
        }
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(set3)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&out_info),
        );

        // SAFETY: descriptor sets were freshly allocated for this submission and
        // all referenced buffers, views, and samplers stay live until retirement.
        unsafe { vk_dev.update_descriptor_sets(&writes, &[]) };

        Ok(PassDescriptorSets { set0, set2, set3 })
    }

    /// Record compute bind + dispatch onto `cmd`.
    ///
    /// # Safety
    ///
    /// `cmd` must be a recording command buffer on `self.device` outside any
    /// render pass, and `sets` must have been populated via
    /// [`prepare_descriptors`](Self::prepare_descriptors) for the active slot.
    unsafe fn record_dispatch(
        &self,
        cmd: vk::CommandBuffer,
        sets: PassDescriptorSets,
        gx: u32,
        gy: u32,
    ) {
        let vk_dev = self.device.device();
        // SAFETY: per caller contract, `cmd` is recording; descriptors are valid.
        unsafe {
            vk_dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            vk_dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[sets.set0],
                &[],
            );
            vk_dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                2,
                &[sets.set2, sets.set3],
                &[],
            );
            self.device.checkpoint(cmd, CheckpointKind::Dispatch, 0);
            vk_dev.cmd_dispatch(cmd, gx.max(1), gy.max(1), 1);
        }
    }
}

impl Drop for ComputePass {
    fn drop(&mut self) {
        // Retire handles behind the active/queued GPU submission in strict
        // Vulkan dependency order (pipeline -> pipeline layout -> set layouts)
        // so resizing or toggling effects never stalls on `vkDeviceWaitIdle`.
        self.device
            .defer_drop(DeferredResource::Pipeline(self.pipeline), 0);
        self.device
            .defer_drop(DeferredResource::PipelineLayout(self.pipeline_layout), 0);
        for sl in self.set_layouts {
            self.device
                .defer_drop(DeferredResource::DescriptorSetLayout(sl), 0);
        }
    }
}

/// Build a whole-image color-image memory barrier covering all backing mips and
/// layers of `tex` (preserving the whole-image uniform layout invariant).
fn texture_color_barrier(
    tex: &VulkanTexture,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) -> vk::ImageMemoryBarrier<'static> {
    let (levels, layers) = tex.layout_cell().backing_subresource_counts();
    let effective_src_access = if old_layout == vk::ImageLayout::UNDEFINED {
        vk::AccessFlags::empty()
    } else {
        src_access
    };
    vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(tex.image())
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(levels)
                .base_array_layer(0)
                .layer_count(layers),
        )
        .src_access_mask(effective_src_access)
        .dst_access_mask(dst_access)
}

/// Record a batched color-image pipeline barrier on `cmd`.
///
/// # Safety
///
/// `cmd` must be recording outside any render pass on `vk_dev`, and every
/// image referenced by `barriers` must be live.
unsafe fn image_barriers(
    vk_dev: &ash::Device,
    cmd: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    barriers: &[vk::ImageMemoryBarrier<'_>],
) {
    if barriers.is_empty() {
        return;
    }
    // SAFETY: per caller contract.
    unsafe {
        vk_dev.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            barriers,
        );
    }
}

/// Record a compute-to-compute memory barrier.
///
/// # Safety
///
/// `cmd` must be recording outside any render pass on `vk_dev`.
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

/// Clear tracked compute bindings and arm [`CommandRecorder`]'s deferred
/// compute post-barrier so subsequent graphics, transfer, present, or compute
/// consumers observe all effect storage writes without a CPU wait.
const fn finish_effect_compute(rec: &mut CommandRecorder) {
    rec.clear_bound_compute_pipeline();
    rec.force_compute_barrier();
    rec.mark_compute_dispatched();
}

// ---------------------------------------------------------------------------
// FXAA Post-Processing Effect
// ---------------------------------------------------------------------------

/// Fast Approximate Anti-Aliasing (`Fxaa.spv`) compute pass.
pub struct FxaaEffect {
    device: Arc<VulkanDevice>,
    pass: ComputePass,
    sampler: vk::Sampler,
    output: Option<VulkanTexture>,
}

impl FxaaEffect {
    /// Create a new FXAA compute post-processing effect on `device`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if shader/pipeline/sampler creation fails.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VulkanError> {
        let pass = ComputePass::new(&device, FXAA_SPV, &[2], &[1], None)?;
        let sampler = create_linear_sampler(device.device())?;
        Ok(Self {
            device,
            pass,
            sampler,
            output: None,
        })
    }

    /// Record FXAA on `input` onto the active batched command buffer and return
    /// the antialiased output [`VulkanTexture`] (no synchronous GPU wait).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if allocation or command recording fails.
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

        let gx = w.div_ceil(POST_PROCESS_GROUP_PIXELS);
        let gy = h.div_ceil(POST_PROCESS_GROUP_PIXELS);
        let vk_dev = self.device.device();

        let input_layout = input.upload_target_layout();
        let input_view = input.present_view()?;
        let mut rec = self.device.recorder();
        rec.end_render_pass_keep_mirrors(&self.device, 3);
        let (_, cmd) = rec.ensure_recording(&self.device)?;
        let ubo = alloc_ubo_f32(&mut rec, &self.device, &[w as f32, h as f32])?;
        let sets = self.pass.prepare_descriptors(
            &mut rec,
            &[(2, ubo)],
            &[(1, input_view, self.sampler, input_layout)],
            out.sampled_view(),
        )?;

        let pre_barriers = [
            texture_color_barrier(
                input,
                input.current_layout(),
                input_layout,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::SHADER_READ,
            ),
            texture_color_barrier(
                out,
                out.current_layout(),
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::SHADER_WRITE,
            ),
        ];
        // SAFETY: `cmd` is recording outside any render pass; `sets`, `input`,
        // and `out` stay live until this submission retires.
        unsafe {
            image_barriers(
                vk_dev,
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &pre_barriers,
            );
            self.pass.record_dispatch(cmd, sets, gx, gy);
        }
        finish_effect_compute(&mut rec);
        input.set_layout(input_layout);
        out.set_layout(vk::ImageLayout::GENERAL);
        rec.note_compute_command_weighted(&self.device, 1)?;
        drop(rec);

        Ok(out)
    }

    /// The most recently rendered output texture, if [`run`](Self::run) has succeeded.
    #[must_use]
    pub const fn output_texture(&self) -> Option<&VulkanTexture> {
        self.output.as_ref()
    }
}

impl Drop for FxaaEffect {
    fn drop(&mut self) {
        self.device
            .defer_drop(DeferredResource::Sampler(self.sampler), 0);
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
    /// Returns [`VulkanError`] if texture or sampler creation fails.
    pub fn new(device: Arc<VulkanDevice>, quality: SmaaQuality) -> Result<Self, VulkanError> {
        let sampler = create_linear_sampler(device.device())?;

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
        let area_tex = match VulkanTexture::from_create_info(Arc::clone(&device), &area_info) {
            Ok(t) => t,
            Err(e) => {
                device.defer_drop(DeferredResource::Sampler(sampler), 0);
                return Err(e);
            }
        };
        let search_tex = match VulkanTexture::from_create_info(Arc::clone(&device), &search_info) {
            Ok(t) => t,
            Err(e) => {
                device.defer_drop(DeferredResource::Sampler(sampler), 0);
                return Err(e);
            }
        };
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

    /// Record all three SMAA compute passes on `input` onto the active batched
    /// command buffer and return the output texture (no synchronous GPU wait).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if shader/texture allocation or recording fails.
    ///
    /// # Panics
    ///
    /// Never panics; internal passes and textures are rebuilt before use.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn run(&mut self, input: &VulkanTexture) -> Result<&VulkanTexture, VulkanError> {
        let (w, h) = (input.width().max(1), input.height().max(1));
        if self.compiled_dims != (w, h) || self.output_tex.is_none() {
            self.rebuild_for_dims(w, h)?;
        }

        let edge_tex = self.edge_tex.as_ref().expect("edge tex");
        let blend_tex = self.blend_tex.as_ref().expect("blend tex");
        let output_tex = self.output_tex.as_ref().expect("output tex");
        let edge_pass = self.edge_pass.as_ref().expect("edge pass");
        let blend_pass = self.blend_pass.as_ref().expect("blend pass");
        let neighbour_pass = self.neighbour_pass.as_ref().expect("neighbour pass");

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

        let input_layout = input.upload_target_layout();
        let input_view = input.present_view()?;
        let area_target = self.area_tex.upload_target_layout();
        let search_target = self.search_tex.upload_target_layout();

        let mut rec = self.device.recorder();
        rec.end_render_pass_keep_mirrors(&self.device, 3);
        let (_, cmd) = rec.ensure_recording(&self.device)?;

        let ubo = alloc_ubo_f32(&mut rec, &self.device, &[w as f32, h as f32])?;
        let edge_sets = edge_pass.prepare_descriptors(
            &mut rec,
            &[(2, ubo)],
            &[(1, input_view, self.sampler, input_layout)],
            edge_tex.sampled_view(),
        )?;
        let blend_sets = blend_pass.prepare_descriptors(
            &mut rec,
            &[(2, ubo)],
            &[
                (
                    1,
                    edge_tex.sampled_view(),
                    self.sampler,
                    vk::ImageLayout::GENERAL,
                ),
                (3, self.area_tex.sampled_view(), self.sampler, area_target),
                (
                    4,
                    self.search_tex.sampled_view(),
                    self.sampler,
                    search_target,
                ),
            ],
            blend_tex.sampled_view(),
        )?;
        let neighbour_sets = neighbour_pass.prepare_descriptors(
            &mut rec,
            &[(2, ubo)],
            &[
                (1, input_view, self.sampler, input_layout),
                (
                    3,
                    blend_tex.sampled_view(),
                    self.sampler,
                    vk::ImageLayout::GENERAL,
                ),
            ],
            output_tex.sampled_view(),
        )?;

        let pre_clear_barriers = [
            texture_color_barrier(
                edge_tex,
                edge_tex.current_layout(),
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
            ),
            texture_color_barrier(
                blend_tex,
                blend_tex.current_layout(),
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
            ),
        ];

        let mut pre_compute_barriers = Vec::with_capacity(6);
        pre_compute_barriers.push(texture_color_barrier(
            input,
            input.current_layout(),
            input_layout,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::SHADER_READ,
        ));
        pre_compute_barriers.push(texture_color_barrier(
            edge_tex,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
        ));
        pre_compute_barriers.push(texture_color_barrier(
            blend_tex,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
        ));
        pre_compute_barriers.push(texture_color_barrier(
            output_tex,
            output_tex.current_layout(),
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::SHADER_WRITE,
        ));
        let area_layout = self.area_tex.current_layout();
        if area_layout != area_target {
            pre_compute_barriers.push(texture_color_barrier(
                &self.area_tex,
                area_layout,
                area_target,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::SHADER_READ,
            ));
        }
        let search_layout = self.search_tex.current_layout();
        if search_layout != search_target {
            pre_compute_barriers.push(texture_color_barrier(
                &self.search_tex,
                search_layout,
                search_target,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::SHADER_READ,
            ));
        }

        // SAFETY: `cmd` is recording outside any render pass; all textures and
        // transient descriptor sets stay live until this submission retires.
        unsafe {
            image_barriers(
                vk_dev,
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                &pre_clear_barriers,
            );
            self.device.checkpoint(cmd, CheckpointKind::ImageOps, 0);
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
            image_barriers(
                vk_dev,
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &pre_compute_barriers,
            );

            edge_pass.record_dispatch(cmd, edge_sets, gx, gy);
            compute_barrier(vk_dev, cmd);

            blend_pass.record_dispatch(cmd, blend_sets, gx, gy);
            compute_barrier(vk_dev, cmd);

            neighbour_pass.record_dispatch(cmd, neighbour_sets, gx, gy);
        }

        finish_effect_compute(&mut rec);
        input.set_layout(input_layout);
        self.area_tex.set_layout(area_target);
        self.search_tex.set_layout(search_target);
        edge_tex.set_layout(vk::ImageLayout::GENERAL);
        blend_tex.set_layout(vk::ImageLayout::GENERAL);
        output_tex.set_layout(vk::ImageLayout::GENERAL);
        rec.note_compute_command_weighted(&self.device, 3)?;
        drop(rec);

        Ok(output_tex)
    }

    /// The most recently rendered output texture, if [`run`](Self::run) has succeeded.
    #[must_use]
    pub const fn output_texture(&self) -> Option<&VulkanTexture> {
        self.output_tex.as_ref()
    }
}

impl Drop for SmaaEffect {
    fn drop(&mut self) {
        self.device
            .defer_drop(DeferredResource::Sampler(self.sampler), 0);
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
        Ok(Self {
            device,
            pass,
            sampler,
            output: None,
        })
    }

    /// Record area scaling from `input` into a `dst_width`x`dst_height` output
    /// texture using `regions` onto the active batched command buffer (no
    /// synchronous GPU wait).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if allocation or command recording fails.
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

        // `AreaScaling.spv` uses OpenGL bottom-up destination coordinates and
        // flips Y when `dstY0 < dstY1`. `compute_present_regions` uses Vulkan
        // top-down blit coordinates (`dst_y0 > dst_y1` when `flip_y` is true),
        // so swap `dst_y0`/`dst_y1` here to match the shader's convention.
        let dims = [
            regions.src_x0 as f32,
            regions.src_x1 as f32,
            regions.src_y0 as f32,
            regions.src_y1 as f32,
            regions.dst_x0 as f32,
            regions.dst_x1 as f32,
            regions.dst_y1 as f32,
            regions.dst_y0 as f32,
        ];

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

        let input_layout = input.upload_target_layout();
        let input_view = input.present_view()?;
        let mut rec = self.device.recorder();
        rec.end_render_pass_keep_mirrors(&self.device, 3);
        let (_, cmd) = rec.ensure_recording(&self.device)?;
        let ubo = alloc_ubo_f32(&mut rec, &self.device, &dims)?;
        let sets = self.pass.prepare_descriptors(
            &mut rec,
            &[(2, ubo)],
            &[(1, input_view, self.sampler, input_layout)],
            out.sampled_view(),
        )?;

        let pre_clear_barriers = [texture_color_barrier(
            out,
            out.current_layout(),
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::TRANSFER_WRITE,
        )];
        let pre_compute_barriers = [
            texture_color_barrier(
                input,
                input.current_layout(),
                input_layout,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::SHADER_READ,
            ),
            texture_color_barrier(
                out,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            ),
        ];

        // SAFETY: `cmd` is recording outside any render pass; `sets`, `input`,
        // and `out` stay live until this submission retires.
        unsafe {
            image_barriers(
                vk_dev,
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                &pre_clear_barriers,
            );
            self.device.checkpoint(cmd, CheckpointKind::ImageOps, 0);
            vk_dev.cmd_clear_color_image(
                cmd,
                out.image(),
                vk::ImageLayout::GENERAL,
                &clear,
                &[range],
            );
            image_barriers(
                vk_dev,
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &pre_compute_barriers,
            );
            self.pass.record_dispatch(cmd, sets, gx, gy);
        }

        finish_effect_compute(&mut rec);
        input.set_layout(input_layout);
        out.set_layout(vk::ImageLayout::GENERAL);
        rec.note_compute_command_weighted(&self.device, 1)?;
        drop(rec);

        Ok(out)
    }

    /// The most recently rendered output texture, if [`run`](Self::run) has succeeded.
    #[must_use]
    pub const fn output_texture(&self) -> Option<&VulkanTexture> {
        self.output.as_ref()
    }
}

impl Drop for AreaScalingEffect {
    fn drop(&mut self) {
        self.device
            .defer_drop(DeferredResource::Sampler(self.sampler), 0);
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
    intermediary: Option<VulkanTexture>,
    output: Option<VulkanTexture>,
    level: f32,
}

impl FsrScalingEffect {
    /// Create a new FSR 1.0 (EASU + RCAS) compute scaling filter on `device`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if shader/pipeline/sampler creation fails.
    pub fn new(device: Arc<VulkanDevice>, level: f32) -> Result<Self, VulkanError> {
        let scaling_pass = ComputePass::new(&device, FSR_SCALING_SPV, &[2], &[1], None)?;
        let sharpening_pass =
            ComputePass::new(&device, FSR_SHARPENING_SPV, &[2, 3, 4], &[1], None)?;
        let sampler = create_linear_sampler(device.device())?;
        Ok(Self {
            device,
            scaling_pass,
            sharpening_pass,
            sampler,
            intermediary: None,
            output: None,
            level: level.max(0.01),
        })
    }

    /// Update the RCAS sharpening level (matching C# `MathF.Max(0.01f, value)`).
    pub const fn set_level(&mut self, level: f32) {
        self.level = level.max(0.01);
    }

    /// Record FSR 1.0 EASU scaling + RCAS sharpening from `input` into a
    /// `dst_width`x`dst_height` output texture using `regions` onto the active
    /// batched command buffer (no synchronous GPU wait).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if allocation or command recording fails.
    ///
    /// # Panics
    ///
    /// Never panics; internal textures are allocated before use.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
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
            || self
                .output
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

        // `FsrScaling.spv` uses OpenGL bottom-up destination coordinates and
        // flips Y when `dstY0 < dstY1`. `compute_present_regions` uses Vulkan
        // top-down blit coordinates (`dst_y0 > dst_y1` when `flip_y` is true),
        // so swap `dst_y0`/`dst_y1` here to match the shader's convention.
        let dims = [
            regions.src_x0 as f32,
            regions.src_x1 as f32,
            regions.src_y0 as f32,
            regions.src_y1 as f32,
            regions.dst_x0 as f32,
            regions.dst_x1 as f32,
            regions.dst_y1 as f32,
            regions.dst_y0 as f32,
            scale_x,
            scale_y,
        ];
        let sharpness = (self.level * 0.01).mul_add(-1.5, 1.5);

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

        let input_layout = input.upload_target_layout();
        let input_view = input.present_view()?;
        let mut rec = self.device.recorder();
        rec.end_render_pass_keep_mirrors(&self.device, 3);
        let (_, cmd) = rec.ensure_recording(&self.device)?;

        let dims_ubo = alloc_ubo_f32(&mut rec, &self.device, &dims)?;
        let sharp_ubo = alloc_ubo_f32(&mut rec, &self.device, &[sharpness])?;
        let scaling_sets = self.scaling_pass.prepare_descriptors(
            &mut rec,
            &[(2, dims_ubo)],
            &[(1, input_view, self.sampler, input_layout)],
            inter.sampled_view(),
        )?;
        let sharpening_sets = self.sharpening_pass.prepare_descriptors(
            &mut rec,
            &[(2, dims_ubo), (3, dims_ubo), (4, sharp_ubo)],
            &[(
                1,
                inter.sampled_view(),
                self.sampler,
                vk::ImageLayout::GENERAL,
            )],
            out.sampled_view(),
        )?;

        let pre_clear_barriers = [texture_color_barrier(
            inter,
            inter.current_layout(),
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::TRANSFER_WRITE,
        )];
        let pre_compute_barriers = [
            texture_color_barrier(
                input,
                input.current_layout(),
                input_layout,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::SHADER_READ,
            ),
            texture_color_barrier(
                inter,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            ),
            texture_color_barrier(
                out,
                out.current_layout(),
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::SHADER_WRITE,
            ),
        ];

        // SAFETY: `cmd` is recording outside any render pass; all textures and
        // transient descriptor sets stay live until this submission retires.
        unsafe {
            image_barriers(
                vk_dev,
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                &pre_clear_barriers,
            );
            self.device.checkpoint(cmd, CheckpointKind::ImageOps, 0);
            vk_dev.cmd_clear_color_image(
                cmd,
                inter.image(),
                vk::ImageLayout::GENERAL,
                &clear,
                &[range],
            );
            image_barriers(
                vk_dev,
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &pre_compute_barriers,
            );

            self.scaling_pass.record_dispatch(cmd, scaling_sets, gx, gy);
            compute_barrier(vk_dev, cmd);

            self.sharpening_pass
                .record_dispatch(cmd, sharpening_sets, gx, gy);
        }

        finish_effect_compute(&mut rec);
        input.set_layout(input_layout);
        inter.set_layout(vk::ImageLayout::GENERAL);
        out.set_layout(vk::ImageLayout::GENERAL);
        rec.note_compute_command_weighted(&self.device, 2)?;
        drop(rec);

        Ok(out)
    }

    /// The most recently rendered output texture, if [`run`](Self::run) has succeeded.
    #[must_use]
    pub const fn output_texture(&self) -> Option<&VulkanTexture> {
        self.output.as_ref()
    }
}

impl Drop for FsrScalingEffect {
    fn drop(&mut self) {
        self.device
            .defer_drop(DeferredResource::Sampler(self.sampler), 0);
    }
}

#[cfg(test)]
mod tests {
    use super::{AreaScalingEffect, FsrScalingEffect, FxaaEffect, SmaaEffect, SmaaQuality};
    use crate::device::VulkanDevice;
    use crate::swapchain::compute_present_regions;
    use crate::texture::VulkanTexture;
    use ash::vk;
    use ryujinx_graphics_gal::{
        DepthStencilMode, Format, ImageCrop, SwizzleComponent, Target, TextureCreateInfo,
    };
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

    #[test]
    fn effects_record_asynchronously_across_inflight_frames_without_stalling() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let input = make_checkerboard(&device, 64, 64);

        let mut fxaa = FxaaEffect::new(Arc::clone(&device)).expect("FXAA init");
        let mut smaa = SmaaEffect::new(Arc::clone(&device), SmaaQuality::Medium).expect("SMAA");
        let mut area = AreaScalingEffect::new(Arc::clone(&device)).expect("Area init");
        let mut fsr = FsrScalingEffect::new(Arc::clone(&device), 70.0).expect("FSR init");

        // Drain initial texture uploads so submission counters start from a known baseline.
        device.flush_and_wait().expect("initial drain");
        let sub_before = device.current_submission_id_fast();
        let retired_before = device.retired_submission_id_fast();

        let regions_128 = compute_present_regions(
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
                is_stretched: false,
                aspect_ratio_x: 2.0,
                aspect_ratio_y: 1.0,
            },
        );

        // Chain FXAA -> FSR and SMAA -> Area inside ONE batched command buffer.
        let fxaa_out = fxaa.run(&input).expect("FXAA run");
        let _ = fsr.run(fxaa_out, 128, 128, regions_128).expect("FSR run");
        let smaa_out = smaa.run(&input).expect("SMAA run");
        let _ = area.run(smaa_out, 128, 128, regions_128).expect("Area run");

        assert_eq!(
            device.current_submission_id_fast(),
            sub_before,
            "effect passes must batch onto the active command buffer without flushing"
        );
        assert_eq!(
            device.retired_submission_id_fast(),
            retired_before,
            "effect passes must not synchronously wait for GPU completion"
        );
        assert!(
            device.recorder().has_pending_work(),
            "batched command buffer should hold recorded effect dispatches"
        );

        // Pipeline 6 consecutive frames asynchronously across separate submissions
        // (changing dimensions, sharpening level, and SMAA quality mid-flight).
        for frame in 0u32..6 {
            let (dst_w, dst_h) = if frame < 3 { (128, 128) } else { (96, 96) };
            let regions = compute_present_regions(
                vk::Extent2D {
                    width: 64,
                    height: 64,
                },
                vk::Extent2D {
                    width: dst_w,
                    height: dst_h,
                },
                ImageCrop {
                    left: 0,
                    right: 64,
                    top: 0,
                    bottom: 64,
                    flip_x: false,
                    flip_y: false,
                    is_stretched: false,
                    aspect_ratio_x: 2.0,
                    aspect_ratio_y: 1.0,
                },
            );
            if frame == 3 {
                smaa.set_quality(SmaaQuality::Ultra);
            }
            #[allow(clippy::cast_precision_loss)]
            fsr.set_level((frame * 15) as f32 + 10.0);

            let fxaa_out = fxaa.run(&input).expect("FXAA frame");
            let _ = fsr.run(fxaa_out, dst_w, dst_h, regions).expect("FSR frame");
            let smaa_out = smaa.run(&input).expect("SMAA frame");
            let _ = area
                .run(smaa_out, dst_w, dst_h, regions)
                .expect("Area frame");

            // Async submit (no CPU wait between frames).
            let _ = device.flush().expect("async flush");
        }

        // Verify final 96x96 letterboxed FSR & Area outputs (2:1 aspect inside 96x96
        // leaves 24-pixel black bars at top and bottom, active content in rows 24..72).
        let fsr_bytes = fsr
            .output_texture()
            .expect("fsr output")
            .download()
            .expect("fsr readback");
        let area_bytes = area
            .output_texture()
            .expect("area output")
            .download()
            .expect("area readback");
        assert_eq!(fsr_bytes.len(), 96 * 96 * 4);
        assert_eq!(area_bytes.len(), 96 * 96 * 4);

        let top_bar_off = (4 * 96 + 48) * 4;
        let center_off = (48 * 96 + 48) * 4;
        assert_eq!(
            &area_bytes[top_bar_off..top_bar_off + 4],
            &[0, 0, 0, 255],
            "Area letterbox top bar must be opaque black"
        );
        assert!(
            area_bytes[center_off..center_off + 3]
                .iter()
                .any(|&c| c > 80),
            "Area active region must contain scaled pixels"
        );
        assert!(
            fsr_bytes[center_off..center_off + 3]
                .iter()
                .any(|&c| c > 80),
            "FSR active region must contain scaled & sharpened pixels"
        );
    }

    #[test]
    fn effects_end_open_render_pass_before_dispatching() {
        use crate::cb_pool::ActiveRenderPass;
        use crate::render_pass::{FramebufferKey, MAX_COLOR_ATTACHMENTS, RenderPassKey};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let input = VulkanTexture::new(Arc::clone(&device), 64, 64).expect("input tex");
        input.upload(&vec![0u8; 64 * 64 * 4]).expect("init input");
        let mut fxaa = FxaaEffect::new(Arc::clone(&device)).expect("FXAA init");

        // Open a live render pass on `input` that clears it to solid green,
        // leaving the render pass active when `fxaa.run` is invoked.
        let extent = vk::Extent2D {
            width: 64,
            height: 64,
        };
        let rp_key = RenderPassKey::single(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        );
        let render_pass = device
            .rp_cache()
            .get_or_create_render_pass(device.device(), rp_key)
            .expect("render pass");
        let mut views = [vk::ImageView::null(); MAX_COLOR_ATTACHMENTS + 1];
        views[0] = input.attachment_view();
        let fb = device
            .rp_cache()
            .get_or_create_framebuffer(
                device.device(),
                FramebufferKey {
                    render_pass,
                    views,
                    view_count: 1,
                    width: extent.width,
                    height: extent.height,
                    layers: 1,
                },
            )
            .expect("framebuffer");

        device.flush_and_wait().expect("drain");
        let sub_before = device.current_submission_id_fast();
        {
            let mut rec = device.recorder();
            let (_, cmd) = rec
                .begin_render_pass(
                    &device,
                    ActiveRenderPass {
                        render_pass,
                        rp_key,
                        framebuffer: fb,
                        extent,
                    },
                )
                .expect("begin render pass");
            let clear_att = vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: 0,
                clear_value: vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 1.0, 0.0, 1.0],
                    },
                },
            };
            let clear_rect = vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                },
                base_array_layer: 0,
                layer_count: 1,
            };
            // SAFETY: render pass is active on `cmd` with color attachment 0.
            unsafe {
                device
                    .device()
                    .cmd_clear_attachments(cmd, &[clear_att], &[clear_rect]);
            }
            // Verify render pass stays open while handing off to `fxaa.run`.
            assert!(rec.active_cmd_in_render_pass().is_some());
            drop(rec);
        }
        input.set_layout(vk::ImageLayout::GENERAL);

        let fxaa_out = fxaa.run(&input).expect("FXAA run while RP open");
        assert!(
            device.recorder().active_cmd_in_render_pass().is_none(),
            "FXAA must close any open render pass before dispatching compute"
        );
        assert_eq!(
            device.current_submission_id_fast(),
            sub_before,
            "FXAA must close the open render pass and record asynchronously without flushing"
        );
        let pixels = fxaa_out.download().expect("readback");
        let mid = (32 * 64 + 32) * 4;
        assert!(
            pixels[mid + 1] > 240 && pixels[mid] < 15 && pixels[mid + 2] < 15,
            "FXAA must observe green render-pass output, got {:?}",
            &pixels[mid..mid + 4]
        );
    }

    fn make_srgb_mid_gray(device: &Arc<VulkanDevice>, w: i32, h: i32) -> VulkanTexture {
        let srgb_info = TextureCreateInfo {
            width: w,
            height: h,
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
        let tex =
            VulkanTexture::from_create_info(Arc::clone(device), &srgb_info).expect("sRGB texture");
        let count = usize::try_from(w).expect("w") * usize::try_from(h).expect("h");
        let mid_gray = [128u8, 128, 128, 255].repeat(count);
        tex.upload(&mid_gray).expect("upload mid-gray");
        tex
    }

    #[test]
    fn effects_preserve_srgb_mid_gray_without_double_gamma_darkening() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let input = make_srgb_mid_gray(&device, 64, 64);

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

        let check_center = |name: &str, bytes: &[u8], w: usize, h: usize| {
            let off = ((h / 2) * w + (w / 2)) * 4;
            let px = &bytes[off..off + 4];
            for (ch, &v) in px[..3].iter().enumerate() {
                assert!(
                    (115..=140).contains(&v),
                    "{name}: sRGB mid-gray channel {ch} shifted to {v} (pixel={px:?})"
                );
            }
        };

        let mut fxaa = FxaaEffect::new(Arc::clone(&device)).expect("FXAA init");
        let fxaa_bytes = fxaa
            .run(&input)
            .expect("FXAA run")
            .download()
            .expect("FXAA readback");
        check_center("FXAA", &fxaa_bytes, 64, 64);

        let mut smaa = SmaaEffect::new(Arc::clone(&device), SmaaQuality::High).expect("SMAA init");
        let smaa_bytes = smaa
            .run(&input)
            .expect("SMAA run")
            .download()
            .expect("SMAA readback");
        check_center("SMAA", &smaa_bytes, 64, 64);

        let mut area = AreaScalingEffect::new(Arc::clone(&device)).expect("Area init");
        let area_bytes = area
            .run(&input, 128, 128, regions)
            .expect("Area run")
            .download()
            .expect("Area readback");
        check_center("Area", &area_bytes, 128, 128);

        let mut fsr = FsrScalingEffect::new(Arc::clone(&device), 80.0).expect("FSR init");
        let fsr_bytes = fsr
            .run(&input, 128, 128, regions)
            .expect("FSR run")
            .download()
            .expect("FSR readback");
        check_center("FSR", &fsr_bytes, 128, 128);
    }

    #[test]
    fn area_and_fsr_honor_vulkan_flip_y_orientation() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        // Top half bright red `[220, 20, 20, 255]`, bottom half bright blue `[20, 20, 220, 255]`.
        let (w, h) = (64u32, 64u32);
        let input = VulkanTexture::new(Arc::clone(&device), w, h).expect("input texture");
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            let color = if y < h / 2 {
                [220u8, 20, 20, 255]
            } else {
                [20u8, 20, 220, 255]
            };
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                pixels[off..off + 4].copy_from_slice(&color);
            }
        }
        input.upload(&pixels).expect("upload");

        let mut area = AreaScalingEffect::new(Arc::clone(&device)).expect("Area init");
        let mut fsr = FsrScalingEffect::new(Arc::clone(&device), 80.0).expect("FSR init");

        for flip_y in [false, true] {
            let regions = compute_present_regions(
                vk::Extent2D {
                    width: w,
                    height: h,
                },
                vk::Extent2D {
                    width: 128,
                    height: 128,
                },
                ImageCrop {
                    left: 0,
                    right: i32::try_from(w).expect("width fits i32"),
                    top: 0,
                    bottom: i32::try_from(h).expect("height fits i32"),
                    flip_x: false,
                    flip_y,
                    is_stretched: true,
                    aspect_ratio_x: 1.0,
                    aspect_ratio_y: 1.0,
                },
            );

            for (name, bytes) in [
                (
                    "Area",
                    area.run(&input, 128, 128, regions)
                        .expect("Area run")
                        .download()
                        .expect("Area readback"),
                ),
                (
                    "FSR",
                    fsr.run(&input, 128, 128, regions)
                        .expect("FSR run")
                        .download()
                        .expect("FSR readback"),
                ),
            ] {
                let top_off = ((32 * 128 + 64) * 4) as usize;
                let bot_off = ((96 * 128 + 64) * 4) as usize;
                let top = &bytes[top_off..top_off + 4];
                let bot = &bytes[bot_off..bot_off + 4];
                if flip_y {
                    assert!(
                        top[2] > 180 && top[0] < 60 && bot[0] > 180 && bot[2] < 60,
                        "{name} flip_y=true must put blue on top and red on bottom; got top={top:?} bot={bot:?}"
                    );
                } else {
                    assert!(
                        top[0] > 180 && top[2] < 60 && bot[2] > 180 && bot[0] < 60,
                        "{name} flip_y=false must keep red on top and blue on bottom; got top={top:?} bot={bot:?}"
                    );
                }
            }
        }
    }
}
