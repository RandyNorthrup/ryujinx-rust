// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Vulkan instance + device bring-up: the foundation of the Vulkan GAL backend.
//!
//! [`VulkanDevice`] loads the Vulkan loader, creates an instance, selects a
//! physical device (preferring a discrete GPU, but happily using a software
//! rasterizer such as Mesa `llvmpipe`), creates a logical device with a
//! graphics+compute queue, and owns the allocator for device memory.
//! Everything else in the backend (textures, buffers, pipelines, render passes)
//! is built on this.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char};
use std::sync::{Arc, Mutex};

use ash::vk::Handle as _;
use ash::{Device, Entry, Instance, vk};
use ryujinx_graphics_gal::{Capabilities, TargetApi};

use crate::cb_pool::{HoistedImageUpload, UploadImage};
use crate::checkpoints::{CheckpointKind, GpuCheckpoints};
use crate::compute_prewarm::{ComputePrewarmer, MAX_PREWARMED_LIVE_PIPELINES};
use crate::driver_cache::{DriverPipelineCache, PsoWork, SHARDS};
use crate::graphics_prewarm::{GraphicsGplPrewarmer, MAX_PREWARMED_LIVE_PROGRAMS};
use crate::memory::Allocator;
use crate::sparse_image::{RetiredSparseMemory, SparseImageState};
use crate::texture::ImageLayoutCell;

/// Identifying Vulkan physical device & driver properties used to detect stale
/// pipeline caches across GPU hardware or driver updates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanDriverFingerprint {
    /// PCI vendor ID (`VkPhysicalDeviceProperties::vendorID`).
    pub vendor_id: u32,
    /// PCI device ID (`VkPhysicalDeviceProperties::deviceID`).
    pub device_id: u32,
    /// Driver-reported version (`VkPhysicalDeviceProperties::driverVersion`).
    pub driver_version: u32,
    /// Driver-defined pipeline cache UUID (`VkPhysicalDeviceProperties::pipelineCacheUUID`).
    pub pipeline_cache_uuid: [u8; 16],
    /// Human-readable Vulkan physical device name.
    pub device_name: String,
    /// Whether `VK_EXT_graphics_pipeline_library` is supported and enabled on this device.
    pub gpl_supported: bool,
}

/// Snapshot of background compute and graphics pipeline pre-warming progress.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrewarmProgress {
    /// Compute pipelines compiled or matched in the driver cache.
    pub compute_done: usize,
    /// Compute pipelines queued or actively compiling.
    pub compute_pending: usize,
    /// Graphics GPL shader programs compiled or matched in the driver cache.
    pub graphics_done: usize,
    /// Graphics GPL shader programs queued or actively compiling.
    pub graphics_pending: usize,
    /// Number of driver pipeline compilations that failed across compute and graphics.
    pub failed: u32,
    /// Whether at least one prewarm worker is actively making progress (not sleeping on RAM).
    pub active_workers: bool,
    /// Total live background prewarm worker threads across compute and graphics.
    pub total_workers: usize,
}

/// Outcome of draining background compute and graphics pipeline pre-warmers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrewarmDrainOutcome {
    /// All queued jobs finished and all workers exited (check [`PrewarmProgress::failed`]).
    Completed(PrewarmProgress),
    /// Cancellation was requested and all workers exited cleanly within the stop timeout.
    CancelledClean(PrewarmProgress),
    /// Cancellation was requested, but at least one worker remained stuck inside a
    /// slow Vulkan driver compile past the stop timeout. Callers must NOT reuse or
    /// reset this device's pipeline caches.
    CancelledTimedOut(PrewarmProgress),
}

/// Stops both prewarmers with `timeout` and, only when every worker exited
/// cleanly, resets both prewarmers and `driver_cache` for the next batch title.
///
/// Returns `false` immediately on timeout without acquiring `Shard::in_use`
/// write locks so a wedged driver compile can never deadlock reset.
pub(crate) fn try_reset_after_stop(
    compute: &ComputePrewarmer,
    graphics: &GraphicsGplPrewarmer,
    driver_cache: &DriverPipelineCache,
    timeout: std::time::Duration,
) -> bool {
    let deadline = std::time::Instant::now() + timeout;
    compute.cancel();
    graphics.cancel();
    let compute_idle = compute.stop(timeout);
    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
    if !(graphics.stop(remaining) && compute_idle) {
        return false;
    }
    compute.reset_for_next_title();
    graphics.reset_for_next_title();
    driver_cache.reset_for_next_title();
    true
}

/// Errors from Vulkan bring-up.
#[derive(Debug, thiserror::Error)]
pub enum VulkanError {
    /// The Vulkan loader could not be found/loaded (no driver installed).
    #[error("failed to load the Vulkan loader: {0}")]
    Loader(String),
    /// A Vulkan API call failed.
    #[error("Vulkan error: {0:?}")]
    Vk(vk::Result),
    /// No physical device exposes a suitable queue family.
    #[error("no Vulkan device with a graphics+compute queue was found")]
    NoSuitableDevice,
    /// The device-memory allocator could not be created.
    #[error("allocator creation failed: {0}")]
    Allocator(String),
    /// The swapchain present path is unavailable (no surface/swapchain support,
    /// or the surface lacks a usable transfer-capable format).
    #[error("swapchain present is unsupported: {0}")]
    SwapchainUnsupported(String),
    /// A failure annotated with the step it occurred in plus that step's key
    /// parameters, so a GPU-thread failure identifies the exact Vulkan call
    /// (e.g. which create/submit failed in a multi-step draw) and its inputs.
    #[error("{step}: {source}")]
    Step {
        /// The failing step's name + key parameters.
        step: String,
        /// The underlying failure.
        #[source]
        source: Box<Self>,
    },
}

impl From<vk::Result> for VulkanError {
    fn from(value: vk::Result) -> Self {
        Self::Vk(value)
    }
}

/// Extension for attaching step context (step name + key parameters) to
/// fallible Vulkan operations; the context is production error reporting, not
/// debug scaffolding.
pub(crate) trait StepContext<T> {
    /// Wrap the error, if any, in [`VulkanError::Step`] with `step()`'s text.
    fn step_ctx(self, step: impl FnOnce() -> String) -> Result<T, VulkanError>;
}

impl<T, E: Into<VulkanError>> StepContext<T> for Result<T, E> {
    fn step_ctx(self, step: impl FnOnce() -> String) -> Result<T, VulkanError> {
        self.map_err(|e| VulkanError::Step {
            step: step(),
            source: Box::new(e.into()),
        })
    }
}

/// Fallback zero/black Vulkan resources bound to declared-but-unbound shader
/// descriptor slots and `is_zero` vertex attributes (mirrors C#
/// `DescriptorSetUpdater` dummy bindings + `PipelineBase` empty vertex buffer).
struct DummyResources {
    buffer: vk::Buffer,
    buffer_alloc: Option<crate::memory::Allocation>,
    buffer_view: vk::BufferView,
    image: vk::Image,
    image_alloc: Option<crate::memory::Allocation>,
    image_view: vk::ImageView,
    image_view_2d_array: vk::ImageView,
    image_view_cube: vk::ImageView,
    image_view_cube_array: Option<vk::ImageView>,
    image_1d: vk::Image,
    image_1d_alloc: Option<crate::memory::Allocation>,
    image_view_1d: vk::ImageView,
    image_view_1d_array: vk::ImageView,
    image_3d: vk::Image,
    image_3d_alloc: Option<crate::memory::Allocation>,
    image_view_3d: vk::ImageView,
    sampler: vk::Sampler,
}

impl DummyResources {
    /// Allocate the 64 KiB zeroed dummy buffer, texel buffer view, 1x1 black
    /// images + views for every Vulkan image view type (`1D`, `1D_ARRAY`, `2D`,
    /// `2D_ARRAY`, `3D`, `CUBE`, `CUBE_ARRAY`), and nearest sampler.
    fn new(
        device: &Device,
        allocator: &mut Allocator,
        supports_cube_array: bool,
    ) -> Result<Self, VulkanError> {
        use gpu_allocator::MemoryLocation;
        use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};

        let buf_size = 64 * 1024usize;
        let buf_usage = vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let buf_info = vk::BufferCreateInfo::default()
            .size(buf_size as u64)
            .usage(buf_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid create info; destroyed in `VulkanDevice::drop`.
        let buffer = unsafe { device.create_buffer(&buf_info, None) }?;
        // SAFETY: buffer belongs to `device`.
        let buf_reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let buffer_alloc = allocator
            .allocate(&AllocationCreateDesc {
                name: "dummy-buffer",
                requirements: buf_reqs,
                location: MemoryLocation::CpuToGpu,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| VulkanError::Allocator(e.to_string()))?;
        // SAFETY: allocation satisfies buffer requirements.
        unsafe { device.bind_buffer_memory(buffer, buffer_alloc.memory(), buffer_alloc.offset()) }?;
        if let Some(ptr) = buffer_alloc.mapped_ptr() {
            // SAFETY: mapped host-visible buffer covers `buf_size` bytes.
            unsafe { std::ptr::write_bytes(ptr.as_ptr().cast::<u8>(), 0, buf_size) };
        }

        let bv_info = vk::BufferViewCreateInfo::default()
            .buffer(buffer)
            .format(vk::Format::R8G8B8A8_UNORM)
            .offset(0)
            .range(4096);
        // SAFETY: `buffer` has UNIFORM_TEXEL_BUFFER and covers 4096 bytes.
        let buffer_view = unsafe { device.create_buffer_view(&bv_info, None) }?;

        let img_usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_DST;
        let alloc_dummy_image =
            |allocator: &mut Allocator,
             name: &'static str,
             ty: vk::ImageType,
             layers: u32,
             flags: vk::ImageCreateFlags|
             -> Result<(vk::Image, crate::memory::Allocation), VulkanError> {
                let info = vk::ImageCreateInfo::default()
                    .flags(flags)
                    .image_type(ty)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D {
                        width: 1,
                        height: 1,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(layers)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(img_usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED);
                // SAFETY: valid create info; destroyed in `VulkanDevice::drop`.
                let img = unsafe { device.create_image(&info, None) }?;
                // SAFETY: image belongs to `device`.
                let reqs = unsafe { device.get_image_memory_requirements(img) };
                let alloc = allocator
                    .allocate(&AllocationCreateDesc {
                        name,
                        requirements: reqs,
                        location: MemoryLocation::GpuOnly,
                        linear: false,
                        allocation_scheme: AllocationScheme::GpuAllocatorManaged,
                    })
                    .map_err(|e| VulkanError::Allocator(e.to_string()))?;
                // SAFETY: allocation satisfies image requirements.
                unsafe { device.bind_image_memory(img, alloc.memory(), alloc.offset()) }?;
                Ok((img, alloc))
            };
        let make_view = |img: vk::Image,
                         view_type: vk::ImageViewType,
                         layer_count: u32|
         -> Result<vk::ImageView, VulkanError> {
            let mut usage_info = vk::ImageViewUsageCreateInfo::default()
                .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE);
            let iv_info = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(view_type)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(layer_count),
                )
                .push_next(&mut usage_info);
            // SAFETY: `img` is live and bound to memory.
            unsafe { device.create_image_view(&iv_info, None) }.map_err(VulkanError::Vk)
        };

        let (image, image_alloc) = alloc_dummy_image(
            allocator,
            "dummy-image-2d-cube",
            vk::ImageType::TYPE_2D,
            6,
            vk::ImageCreateFlags::CUBE_COMPATIBLE,
        )?;
        let image_view = make_view(image, vk::ImageViewType::TYPE_2D, 1)?;
        let image_view_2d_array = make_view(image, vk::ImageViewType::TYPE_2D_ARRAY, 6)?;
        let image_view_cube = make_view(image, vk::ImageViewType::CUBE, 6)?;
        let image_view_cube_array = if supports_cube_array {
            Some(make_view(image, vk::ImageViewType::CUBE_ARRAY, 6)?)
        } else {
            None
        };

        let (image_1d, image_1d_alloc) = alloc_dummy_image(
            allocator,
            "dummy-image-1d",
            vk::ImageType::TYPE_1D,
            1,
            vk::ImageCreateFlags::empty(),
        )?;
        let image_view_1d = make_view(image_1d, vk::ImageViewType::TYPE_1D, 1)?;
        let image_view_1d_array = make_view(image_1d, vk::ImageViewType::TYPE_1D_ARRAY, 1)?;

        let (image_3d, image_3d_alloc) = alloc_dummy_image(
            allocator,
            "dummy-image-3d",
            vk::ImageType::TYPE_3D,
            1,
            vk::ImageCreateFlags::empty(),
        )?;
        let image_view_3d = make_view(image_3d, vk::ImageViewType::TYPE_3D, 1)?;

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: valid create info; destroyed in `VulkanDevice::drop`.
        let sampler = unsafe { device.create_sampler(&sampler_info, None) }?;

        Ok(Self {
            buffer,
            buffer_alloc: Some(buffer_alloc),
            buffer_view,
            image,
            image_alloc: Some(image_alloc),
            image_view,
            image_view_2d_array,
            image_view_cube,
            image_view_cube_array,
            image_1d,
            image_1d_alloc: Some(image_1d_alloc),
            image_view_1d,
            image_view_1d_array,
            image_3d,
            image_3d_alloc: Some(image_3d_alloc),
            image_view_3d,
            sampler,
        })
    }

    fn destroy(&mut self, device: &Device, allocator: &Mutex<Allocator>) {
        // SAFETY: device is idle during teardown; each object destroyed once.
        unsafe {
            device.destroy_sampler(self.sampler, None);
            device.destroy_image_view(self.image_view_3d, None);
            device.destroy_image(self.image_3d, None);
            device.destroy_image_view(self.image_view_1d_array, None);
            device.destroy_image_view(self.image_view_1d, None);
            device.destroy_image(self.image_1d, None);
            if let Some(ca) = self.image_view_cube_array {
                device.destroy_image_view(ca, None);
            }
            device.destroy_image_view(self.image_view_cube, None);
            device.destroy_image_view(self.image_view_2d_array, None);
            device.destroy_image_view(self.image_view, None);
            device.destroy_image(self.image, None);
            device.destroy_buffer_view(self.buffer_view, None);
            device.destroy_buffer(self.buffer, None);
        }
        let mut alloc = allocator.lock().expect("allocator lock");
        if let Some(a) = self.image_3d_alloc.take() {
            let _ = alloc.free(a);
        }
        if let Some(a) = self.image_1d_alloc.take() {
            let _ = alloc.free(a);
        }
        if let Some(a) = self.image_alloc.take() {
            let _ = alloc.free(a);
        }
        if let Some(a) = self.buffer_alloc.take() {
            let _ = alloc.free(a);
        }
    }
}

/// Tracks live `VkImageView`, `VkBufferView`, and `VkSampler` raw handles so
/// stale raw handles lingering in `PipelineState` after a texture or sampler
/// drops never reach `vkUpdateDescriptorSets` or `vkCreateFramebuffer`.
///
/// Drivers hand out the handle of a destroyed view again right away. Image and buffer
/// views therefore also get an ID that is never reused, which tells a view from an older
/// one with the same handle.
#[derive(Default)]
struct LiveDescriptorHandles {
    /// IDs of the live image views by raw handle.
    image_views: HashMap<u64, u64>,
    /// IDs of the live buffer views by raw handle.
    buffer_views: HashMap<u64, u64>,
    samplers: HashSet<u64>,
    /// ID of the newest view. No view has the ID `0`.
    last_view_id: u64,
}

impl LiveDescriptorHandles {
    const fn next_view_id(&mut self) -> u64 {
        self.last_view_id += 1;
        self.last_view_id
    }

    fn insert_image_view(&mut self, view: vk::ImageView) {
        let id = self.next_view_id();
        self.image_views.insert(view.as_raw(), id);
    }

    fn insert_buffer_view(&mut self, view: vk::BufferView) {
        let id = self.next_view_id();
        self.buffer_views.insert(view.as_raw(), id);
    }

    /// Whether `view` is live and the one that got `id`.
    fn is_image_view(&self, view: vk::ImageView, id: u64) -> bool {
        self.image_views.get(&view.as_raw()) == Some(&id)
    }

    /// Whether `view` is live and the one that got `id`.
    fn is_buffer_view(&self, view: vk::BufferView, id: u64) -> bool {
        self.buffer_views.get(&view.as_raw()) == Some(&id)
    }
}

/// Optional Vulkan device extensions enabled when supported by the physical
/// device.
#[allow(clippy::struct_excessive_bools)]
struct OptionalDeviceExtensions {
    ptrs: Vec<*const c_char>,
    swapchain: bool,
    transform_feedback: bool,
    depth_clip_control: bool,
    uint8_index: bool,
    robustness2: bool,
    custom_border_color: bool,
    primitive_topology_list_restart: bool,
    subgroup_size_control: bool,
    shader_stencil_export: bool,
    viewport_array2: bool,
    graphics_pipeline_library: bool,
    extended_dynamic_state: bool,
    extended_dynamic_state2: bool,
    extended_dynamic_state3: bool,
    vertex_input_dynamic_state: bool,
    dynamic_rendering_khr: bool,
    dynamic_rendering_unused_attachments: bool,
    memory_budget: bool,
    push_descriptor: bool,
    formats_4444: bool,
    vertex_attribute_divisor: bool,
    provoking_vertex: bool,
    line_rasterization: bool,
    conditional_rendering: bool,
    external_memory_host: bool,
    format_feature_flags2: bool,
    pipeline_creation_cache_control: bool,
    shader_demote_to_helper_invocation: bool,
    image_format_list: bool,
    diagnostic_checkpoints: bool,
    portability_subset: bool,
}

/// Whether the environment asks for GPU checkpoints.
fn checkpoints_requested() -> bool {
    crate::checkpoints::is_requested(std::env::var_os(crate::checkpoints::ENV_VAR).as_deref())
}

/// Whether native hardware ASTC decoding may be advertised for this Vulkan device.
///
/// - `RYUJINX_FORCE_NO_ASTC=1` disables native ASTC on any GPU (forces software decode).
/// - `RYUJINX_FORCE_NO_ASTC=0` explicitly allows native ASTC even on quirked drivers.
/// - Default: disabled on Intel Linux (`cfg!(target_os = "linux") && vendor_id == 0x8086`).
///   Only Intel Gen9/Gen9.5/Gen11 (Skylake–Comet Lake / Ice Lake) expose hardware
///   `textureCompressionASTC_LDR` on Mesa ANV (Gen12+ Iris Xe / Arc dropped HW ASTC),
///   and Mesa ANV 26.0.8 on Comet Lake (`CML GT2`) deterministically triggers
///   `VK_ERROR_DEVICE_LOST` on Switch ASTC workloads (e.g. `Donkey Kong Country:
///   Tropical Freeze`) unless ASTC falls back to the software decoder.
fn allow_native_astc(vendor_id: u32, requested: Option<&std::ffi::OsStr>) -> bool {
    match requested.and_then(std::ffi::OsStr::to_str) {
        Some("1") => false,
        Some("0") => true,
        _ => !(cfg!(target_os = "linux") && vendor_id == 0x8086),
    }
}

/// Cached result of `RYUJINX_FORCE_NO_ASTC` combined with the vendor quirk.
fn host_allows_native_astc(vendor_id: u32) -> bool {
    static ENV: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
    let requested = ENV
        .get_or_init(|| std::env::var_os("RYUJINX_FORCE_NO_ASTC"))
        .as_deref();
    allow_native_astc(vendor_id, requested)
}

/// Returns `Some(32)` when `VK_EXT_subgroup_size_control` (or Vulkan 1.3 core)
/// supports pinning compute shaders to Maxwell's 32-lane warp size with at least
/// 1024 invocations per workgroup.
///
/// Skips forcing 32-lane compute subgroups whenever the device's default
/// `subgroup_size` is not already 32 (e.g. Intel Xe SIMD8/SIMD16 on both Linux
/// Mesa ANV and Windows `igc64.dll`, or non-32-lane AMD GPUs): `device.rs`
/// passes `caps.shader_subgroup_size = self.subgroup_size` to the shader
/// translator, so forcing SIMD32 on a non-32-lane device both mismatches the
/// translated compute shader assumptions (`VK_ERROR_DEVICE_LOST` on Intel Linux
/// Mesa ANV) and triggers `STATUS_HEAP_CORRUPTION` (`0xC0000374`) inside Intel
/// Windows `igc64.dll`.
#[inline]
const fn select_compute_required_subgroup_size(
    ssc_feature_avail: bool,
    ssc_min_size: u32,
    ssc_max_size: u32,
    ssc_req_stages: vk::ShaderStageFlags,
    ssc_max_wg_subgroups: u32,
    subgroup_size: u32,
) -> Option<u32> {
    if subgroup_size != 32 {
        return None;
    }
    let supports_compute = (ssc_req_stages.as_raw() & vk::ShaderStageFlags::COMPUTE.as_raw()) != 0;
    if ssc_feature_avail
        && ssc_min_size <= 32
        && ssc_max_size >= 32
        && supports_compute
        && ssc_max_wg_subgroups.saturating_mul(32) >= 1024
    {
        Some(32)
    } else {
        None
    }
}

/// Whether `VK_EXT_graphics_pipeline_library` (+ `VK_KHR_pipeline_library`) may
/// be enabled on `VkDevice`. Defaults to `true`; `RYUJINX_VK_GPL=0` or
/// `RYUJINX_VK_GPL=false` (case-insensitive) skips enabling GPL so monolithic
/// pipelines can be A/B tested cleanly against GPL.
fn gpl_enabled_by_env(requested: Option<&std::ffi::OsStr>) -> bool {
    !requested
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|value| value == "0" || value.eq_ignore_ascii_case("false"))
}

/// Whether shaders are compiled by a driver that takes a lot of time and RAM for it: the
/// `igc64.dll` of Intel's Windows driver.
const fn has_slow_compiler(vendor_id: u32) -> bool {
    cfg!(target_os = "windows") && vendor_id == 0x8086
}

/// Whether graphics pipeline libraries are created one at a time, and no two pipelines of any
/// kind against the same cache at once. NVIDIA's driver (620.85.02, GTX 1650) was seen to crash
/// in threads that did so. `requested` is the value of `RYUJINX_VK_SERIALIZE_GPL`, where `1`
/// or `true` turns this on for any driver, and `0` or `false` off.
fn serializes_gpl(vendor_id: u32, requested: Option<&std::ffi::OsStr>) -> bool {
    match requested.and_then(std::ffi::OsStr::to_str) {
        Some("1" | "true") => true,
        Some("0" | "false") => false,
        _ => vendor_id == 0x10de,
    }
}

/// What the values of `RYUJINX_NO_DEMOTE` and `RYUJINX_FORCE_DEMOTE` ask for, if either
/// is `1`. The former takes precedence.
fn demote_override(
    no_demote: Option<&std::ffi::OsStr>,
    force_demote: Option<&std::ffi::OsStr>,
) -> Option<bool> {
    if no_demote.is_some_and(|value| value == "1") {
        Some(false)
    } else if force_demote.is_some_and(|value| value == "1") {
        Some(true)
    } else {
        None
    }
}

/// Whether shaders use `OpDemoteToHelperInvocation`. A slow compiler can hang for minutes
/// on it, so those only get it if `requested`.
const fn uses_demote(is_supported: bool, slow_compiler: bool, requested: Option<bool>) -> bool {
    let wanted = match requested {
        Some(requested) => requested,
        None => !slow_compiler,
    };
    is_supported && wanted
}

/// The gather bias precision in bits: the value of `RYUJINX_GATHER_BIAS_PRECISION`, where
/// 0 turns the bias off, or `default` if it is not set or not a number up to 255.
fn gather_bias_precision(requested: Option<&str>, default: i32) -> i32 {
    requested
        .and_then(|value| value.parse::<u8>().ok())
        .map_or(default, i32::from)
}

/// Whether images are limited to the view formats they need, so the GPU can keep them
/// losslessly compressed. `RYUJINX_VK_IMAGE_FORMAT_LIST=0` turns this off.
fn image_format_list_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("RYUJINX_VK_IMAGE_FORMAT_LIST").is_none_or(|value| value != "0")
    })
}

/// Whether images only get `STORAGE` usage once they are bound as a storage image, as it
/// can keep the GPU from compressing them. `RYUJINX_VK_SELECTIVE_STORAGE=0` turns this off.
pub(crate) fn selective_storage_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("RYUJINX_VK_SELECTIVE_STORAGE").is_none_or(|value| value != "0")
    })
}

/// Lowers the current worker thread's OS scheduling priority so background LTO
/// pipeline compilation never steals CPU time from `GPU.MainThread` or guest cores.
fn lower_current_thread_priority() {
    ryujinx_common::system_interop::lower_current_thread_priority();
}

/// Largest primary VRAM heap that counts as low on VRAM.
const LOW_VRAM_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Largest primary VRAM heap that has no room for anything but what is being drawn.
const VERY_LOW_VRAM_BYTES: u64 = 4608 * 1024 * 1024;

/// CPUs with up to this many hardware threads run one background pipeline compile at
/// a time, so the guest and the render thread keep the rest.
const SMALL_CPU_THREADS: usize = 6;

/// The gate for background pipeline compiles on a CPU with `threads` hardware threads, if
/// it needs one.
fn background_compile_gate(
    threads: usize,
    slow_compiler: bool,
) -> Option<crate::compile_gate::CompileGate> {
    use crate::compile_gate::CompileGate;

    if slow_compiler {
        Some(CompileGate::for_slow_compiler())
    } else {
        (threads <= SMALL_CPU_THREADS).then(CompileGate::new)
    }
}

/// Most RAM that a GPU without memory of its own leaves available, for the driver's
/// compiler and everything else that runs on the host.
const UNIFIED_RAM_RESERVE_MIB: u64 = 3 * 1024;

/// RAM that such a GPU never plans to use. With less than that available, its budget is
/// what it uses already.
const UNIFIED_RAM_EMERGENCY_MIB: u64 = 512;

/// Budget in MiB of a GPU that shares the RAM of the host and uses `used_mib` of it.
///
/// The `budget_mib` of the driver can be nearly all of the RAM, no matter how much the
/// rest of the system needs. So this ends where less than [`UNIFIED_RAM_RESERVE_MIB`] of
/// the `available_kib` would be left, if known. Hosts with little RAM have a small budget
/// to begin with, and keep 3/8 of that instead. Neither is ever more than half of what is
/// available, as a game that has just started must not find its budget used up while there
/// is RAM to spare. Only the last [`UNIFIED_RAM_EMERGENCY_MIB`] are off limits.
///
/// Like `budget_mib`, this is 0 only if the budget is unknown.
const fn unified_memory_budget_mib(
    used_mib: u64,
    budget_mib: u64,
    available_kib: Option<u64>,
) -> u64 {
    let Some(available_kib) = available_kib else {
        return budget_mib;
    };
    let free_mib = available_kib / 1024;
    let mut reserve = budget_mib / 8 * 3;
    if reserve > UNIFIED_RAM_RESERVE_MIB {
        reserve = UNIFIED_RAM_RESERVE_MIB;
    }
    if reserve > free_mib / 2 {
        reserve = free_mib / 2;
    }
    if reserve < UNIFIED_RAM_EMERGENCY_MIB {
        reserve = UNIFIED_RAM_EMERGENCY_MIB;
    }
    let usable = used_mib.saturating_add(free_mib.saturating_sub(reserve));
    if usable >= budget_mib {
        budget_mib
    } else if usable == 0 {
        1
    } else {
        usable
    }
}

/// Longest time to stay in the driver at once while waiting for the GPU.
const GPU_WAIT_SLICE_NS: u64 = 500_000_000;

/// How long the GPU may take before it is worth a warning.
const GPU_WAIT_WARNING: std::time::Duration = std::time::Duration::from_secs(5);

/// Headroom below which the last VRAM of a 4 GiB GPU is reserved for render targets.
const RT_RESERVE_MIB: u64 = 240;

/// Smallest sampled texture that is moved out of the way of the render target reserve.
const RT_RESERVE_MIN_TEXTURE_BYTES: u64 = 2 * 1024 * 1024;

/// Threshold above which a pure read-only sampled texture on a 4 GiB discrete GPU
/// is unconditionally routed to system memory whenever a VRAM budget is known.
const HUGE_SAMPLED_TEXTURE_BYTES: u64 = 64 * 1024 * 1024;

/// Secondary threshold above which a read-only sampled texture on a 4 GiB
/// discrete GPU is proactively routed to system memory once VRAM exceeds 75% of budget.
const MEDIUM_SAMPLED_TEXTURE_BYTES: u64 = 32 * 1024 * 1024;

/// Maximum share of usable VRAM (`35%`) that pure read-only sampled textures
/// (`name == "texture"` with `proactive_routable == true`) may consume on a
/// 4 GiB discrete GPU before subsequent `>= 128 KiB` sampled textures overflow
/// to system memory (after checking existing shared-block gaps first).
///
/// Enforced from the first allocation rather than waiting for high VRAM
/// occupancy so early texture loads cannot exhaust VRAM before render targets
/// allocate later in the same scene. Reserves `~65%` of VRAM for render
/// targets, depth buffers, storage/3D textures, 1-mip 2D-array atlases, sparse
/// slabs, buffers, and driver overhead (`1,172 MiB` cap on a `3,349 MiB`
/// budget / `1,180 MiB` on `3,372 MiB`).
const SAMPLED_VRAM_CAP_PCT: u64 = 35;

/// Smallest pure read-only sampled texture subject to [`SAMPLED_VRAM_CAP_PCT`].
const SAMPLED_VRAM_CAP_MIN_TEXTURE_BYTES: u64 = 128 * 1024;

/// `DEVICE_LOCAL` allocation size at or above which `vram_budget_cache` is
/// invalidated immediately so the next check queries fresh `VK_EXT_memory_budget`.
const VRAM_CACHE_INVALIDATE_BYTES: u64 = 16 * 1024 * 1024;

/// How many prewarmed but unused graphics programs may stay alive on a 4 GiB GPU. Enough
/// for the first draws of a scene, and destroyed as soon as VRAM gets tight.
const VERY_LOW_VRAM_LIVE_GRAPHICS_PROGRAMS: usize = 512;

/// How many prewarmed but unused graphics programs and compute pipelines may stay alive.
/// Each takes VRAM that a low-VRAM GPU needs for render targets. Without a separate
/// system-RAM heap (`non_device_local_type_mask == 0`), memory is not that scarce.
const fn prewarm_live_caps(
    primary_vram_bytes: u64,
    non_device_local_type_mask: u32,
) -> (usize, usize) {
    if non_device_local_type_mask == 0
        || primary_vram_bytes == 0
        || primary_vram_bytes > LOW_VRAM_BYTES
    {
        (MAX_PREWARMED_LIVE_PROGRAMS, MAX_PREWARMED_LIVE_PIPELINES)
    } else if primary_vram_bytes > VERY_LOW_VRAM_BYTES {
        (512, 128)
    } else {
        (VERY_LOW_VRAM_LIVE_GRAPHICS_PROGRAMS, 128)
    }
}

/// Sizes of the memory blocks that small resources share, in device-local and in
/// host-visible memory. A GPU low on VRAM gets smaller ones, as whatever is free in them
/// is lost to everything else, unless it allows too few of them.
const fn shared_block_sizes(
    primary_vram_bytes: u64,
    max_memory_allocation_count: u32,
) -> (u64, u64) {
    const MIB: u64 = 1024 * 1024;
    if primary_vram_bytes == 0 || primary_vram_bytes > LOW_VRAM_BYTES {
        (64 * MIB, 32 * MIB)
    } else if primary_vram_bytes <= VERY_LOW_VRAM_BYTES && max_memory_allocation_count >= 4096 {
        (8 * MIB, 8 * MIB)
    } else {
        (16 * MIB, 8 * MIB)
    }
}

/// Whether a GPU configuration is a `<= 4.5 GiB` discrete GPU with a separate
/// system-RAM overflow heap.
const fn is_very_low_vram_discrete_config(
    primary_vram_bytes: u64,
    non_device_local_type_mask: u32,
) -> bool {
    non_device_local_type_mask != 0
        && primary_vram_bytes > 0
        && primary_vram_bytes <= VERY_LOW_VRAM_BYTES
}

/// Whether a large read-only sampled texture on a 4 GiB discrete GPU should be
/// proactively routed to system memory.
///
/// Routes `>= 64 MiB` pure read-only sampled arrays unconditionally whenever a
/// VRAM budget is known (preventing early huge compressed BCn/ASTC arrays from
/// consuming VRAM needed later by 1440p/4K render targets) and routes
/// `>= 32 MiB` sampled textures once `used_mib + req_mib > (budget_mib * 3) / 4`.
const fn huge_sampled_prefers_system_memory(size: u64, used_mib: u64, budget_mib: u64) -> bool {
    if budget_mib == 0 {
        return false;
    }
    if size >= HUGE_SAMPLED_TEXTURE_BYTES {
        return true;
    }
    let req_mib = size / (1024 * 1024);
    if size >= MEDIUM_SAMPLED_TEXTURE_BYTES {
        return used_mib.saturating_add(req_mib) > budget_mib.saturating_mul(3) / 4;
    }
    false
}

/// Whether a sampled texture of `size` bytes has to leave the VRAM that is left to render
/// targets. Projects `used_mib + req_mib` so a single large allocation cannot overshoot
/// the reserve and push the driver into paging.
const fn rt_reserve_applies(size: u64, used_mib: u64, budget_mib: u64) -> bool {
    if budget_mib == 0 {
        return false;
    }
    if used_mib >= budget_mib {
        return true;
    }
    let req_mib = size / (1024 * 1024);
    size >= RT_RESERVE_MIN_TEXTURE_BYTES
        && used_mib
            .saturating_add(req_mib)
            .saturating_add(RT_RESERVE_MIB)
            > budget_mib
}

/// Whether a sampled image of `size` bytes should route out of device-local VRAM
/// under the RT reserve (`proactive_routable == true`) or only once VRAM is
/// genuinely at or over budget (`proactive_routable == false`, keeping 3D,
/// `STORAGE`, and attachment-capable images in VRAM until actual exhaustion).
const fn rt_reserve_applies_for_image(
    size: u64,
    used_mib: u64,
    budget_mib: u64,
    proactive_routable: bool,
) -> bool {
    if proactive_routable {
        rt_reserve_applies(size, used_mib, budget_mib)
    } else {
        budget_mib != 0 && used_mib >= budget_mib
    }
}

/// Whether a read-only sampled texture of `size` bytes would exceed the
/// [`SAMPLED_VRAM_CAP_PCT`] share of VRAM on a 4 GiB discrete GPU.
const fn sampled_vram_cap_applies(
    size: u64,
    live_sampled_bytes: u64,
    budget_mib: u64,
    proactive_routable: bool,
) -> bool {
    if !proactive_routable || budget_mib == 0 || size < SAMPLED_VRAM_CAP_MIN_TEXTURE_BYTES {
        return false;
    }
    let cap_bytes = budget_mib
        .saturating_mul(1024 * 1024)
        .saturating_mul(SAMPLED_VRAM_CAP_PCT)
        / 100;
    live_sampled_bytes.saturating_add(size) > cap_bytes
}

/// Name of the allocation for an image of `size` bytes: `texture_rt` for those the GPU
/// draws to, which are kept in VRAM, or `texture`. Guest textures can be drawn to
/// whenever their format allows it, so `COLOR_ATTACHMENT` alone says little: images with
/// more levels or layers than render targets have, and those created for a sampler
/// (`is_sampler_hint`), count as sampled ones.
const fn image_allocation_name(
    usage: vk::ImageUsageFlags,
    image_type: vk::ImageType,
    levels: u32,
    layers: u32,
    size: u64,
    is_sampler_hint: bool,
) -> &'static str {
    let is_depth = usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
    let is_color_rt = !is_sampler_hint
        && usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        && image_type.as_raw() == vk::ImageType::TYPE_2D.as_raw()
        && levels <= 3
        && layers <= 6;
    if is_depth || (is_color_rt && size >= RT_RESERVE_MIN_TEXTURE_BYTES) {
        "texture_rt"
    } else {
        "texture"
    }
}

/// Whether `(format, usage)` is an attachment-capable depth or HDR float RT
/// format (`D32Float`, `D16Unorm`, `D32FloatS8Uint`, `R16G16B16A16Float`,
/// `R11G11B10Float`) whose `>= 8 MiB` images on `> 6 GiB` GPUs should receive
/// dedicated `VkDeviceMemory` allocations even when `is_sampler_hint == true`,
/// so evicting or placeholder-stubbing them immediately calls `vkFreeMemory`
/// instead of pinning a 64-256 MiB suballocator slab.
const fn is_dedicated_rt_format(format: vk::Format, usage: vk::ImageUsageFlags) -> bool {
    if !usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        && !usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    {
        return false;
    }
    matches!(
        format,
        vk::Format::D32_SFLOAT
            | vk::Format::D16_UNORM
            | vk::Format::D32_SFLOAT_S8_UINT
            | vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::B10G11R11_UFLOAT_PACK32
    )
}

/// Classification selecting whether an image qualifies for the lowered `8 MiB`
/// dedicated allocation threshold on `> 6 GiB` GPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DedicatedThresholdClass {
    Standard,
    AttachmentRtFormat,
}

/// Dedicated `DEVICE_LOCAL` allocation threshold for an image or buffer.
const fn image_dedicated_threshold(
    is_low_vram: bool,
    max_memory_allocation_count: u32,
    is_rt_format: bool,
) -> u64 {
    const MIB: u64 = 1024 * 1024;
    if is_low_vram {
        if max_memory_allocation_count >= 4096 {
            4 * MIB
        } else {
            16 * MIB
        }
    } else if is_rt_format && max_memory_allocation_count >= 4096 {
        8 * MIB
    } else {
        32 * MIB
    }
}

/// Whether an image is a read-only sampled texture eligible for proactive
/// system-RAM routing on 4 GiB discrete GPUs before VRAM nears full.
///
/// Excludes 3D volumetric textures (lighting/fog LUTs), depth-stencil
/// attachments, and `STORAGE` images unconditionally. Compressed formats
/// (without `COLOR_ATTACHMENT`) are always eligible. For uncompressed
/// `COLOR_ATTACHMENT`-capable formats (which `select_image_format_and_usage`
/// marks attachable by default), requires mipmaps (`levels > 1`) so single-mip
/// render targets and 2D-array shadow/tile atlases (e.g. `1024x1024x256x1`)
/// stay in device-local VRAM, while mipmapped sampled assets (`levels > 3` or
/// `levels > 1 && (layers > 6 || is_sampler_hint)`) remain eligible.
const fn is_proactively_routable_sampled_image(
    usage: vk::ImageUsageFlags,
    image_type: vk::ImageType,
    levels: u32,
    layers: u32,
    is_sampler_hint: bool,
) -> bool {
    if image_type.as_raw() == vk::ImageType::TYPE_3D.as_raw()
        || usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        || usage.contains(vk::ImageUsageFlags::STORAGE)
    {
        return false;
    }
    if !usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        return true;
    }
    levels > 3 || (levels > 1 && (layers > 6 || is_sampler_hint))
}

/// How long a VRAM usage query stays valid. A few render targets use up what is left
/// within a frame or two once headroom is low.
const fn vram_usage_refresh(used_mib: u64, budget_mib: u64) -> std::time::Duration {
    if budget_mib.saturating_sub(used_mib) < 384 {
        std::time::Duration::from_millis(50)
    } else {
        std::time::Duration::from_millis(250)
    }
}

/// Tracks foreground `gal-render` pipeline compilations so background compute
/// pre-warming yields CPU cores, driver locks, and driver compiler memory to them.
pub(crate) struct ForegroundCompiles {
    /// Number of compilations currently in flight.
    active: std::sync::atomic::AtomicUsize,
    /// Microseconds since `epoch` when the latest compilation finished (`0` if none
    /// yet).
    last_end_us: std::sync::atomic::AtomicU64,
    /// Number of foreground threads that create or link graphics pipeline libraries, or wait
    /// for their turn to do so (`DriverPipelineCache::lock_gpl_compile`).
    foreground_gpl_waiters: std::sync::atomic::AtomicU32,
    epoch: std::time::Instant,
}

impl Default for ForegroundCompiles {
    fn default() -> Self {
        Self {
            active: std::sync::atomic::AtomicUsize::new(0),
            last_end_us: std::sync::atomic::AtomicU64::new(0),
            foreground_gpl_waiters: std::sync::atomic::AtomicU32::new(0),
            epoch: std::time::Instant::now(),
        }
    }
}

impl ForegroundCompiles {
    /// Cooldown after a compilation, so multi-PSO burst frames finish before
    /// background pre-warm resumes.
    const COOLDOWN_US: u64 = 200_000;

    /// How often a background thread checks whether the foreground is done with graphics
    /// pipeline libraries.
    const GPL_YIELD_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(1);

    pub(crate) fn begin(&self) {
        self.active
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    pub(crate) fn end(&self) {
        self.last_end_us
            .store(self.now_us().max(1), std::sync::atomic::Ordering::Release);
        self.active
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// Marks that the caller needs its turn to create or link graphics pipeline libraries,
    /// until the guard is dropped. Background threads let it go first. Linking is so fast that
    /// there is no cooldown afterwards.
    pub(crate) fn begin_gpl(&self) -> ForegroundGplGuard<'_> {
        self.foreground_gpl_waiters
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        ForegroundGplGuard { compiles: self }
    }

    fn has_gpl_waiters(&self) -> bool {
        self.foreground_gpl_waiters
            .load(std::sync::atomic::Ordering::SeqCst)
            > 0
    }

    /// The turn of a background thread to create a graphics pipeline library, which `lock`
    /// waits for, or `None` if that says that nobody takes turns. Every foreground thread goes
    /// first, even if it arrives while this one is in `lock`. `cancelled` ends the waiting.
    pub(crate) fn background_gpl_turn<T>(
        &self,
        lock: impl Fn() -> Option<T>,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Option<T> {
        let must_yield =
            || self.has_gpl_waiters() && !cancelled.load(std::sync::atomic::Ordering::Acquire);
        loop {
            let turn = lock()?;
            if !must_yield() {
                return Some(turn);
            }
            drop(turn);
            while must_yield() {
                std::thread::sleep(Self::GPL_YIELD_POLL_INTERVAL);
            }
        }
    }

    /// Whether a compilation is in flight or finished within the cooldown, or a foreground
    /// thread needs its turn to link one.
    pub(crate) fn is_busy(&self) -> bool {
        self.is_active()
            || self.has_gpl_waiters()
            || (self.last_end_us.load(std::sync::atomic::Ordering::Acquire) != 0
                && self.idle_us() < Self::COOLDOWN_US)
    }

    /// Clears the post-compile cooldown window for deterministic unit tests.
    #[cfg(test)]
    pub(crate) fn clear_cooldown(&self) {
        self.last_end_us
            .store(0, std::sync::atomic::Ordering::Release);
    }

    /// Whether a compilation is in flight.
    fn is_active(&self) -> bool {
        self.active.load(std::sync::atomic::Ordering::Acquire) > 0
    }

    /// Microseconds since the latest compilation finished, or since the device was
    /// created if there was none.
    fn idle_us(&self) -> u64 {
        self.now_us()
            .saturating_sub(self.last_end_us.load(std::sync::atomic::Ordering::Acquire))
    }

    fn now_us(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_micros()).unwrap_or(u64::MAX)
    }
}

/// RAII guard of a foreground thread that creates or links graphics pipeline libraries, see
/// [`ForegroundCompiles::begin_gpl`].
pub(crate) struct ForegroundGplGuard<'a> {
    compiles: &'a ForegroundCompiles,
}

impl Drop for ForegroundGplGuard<'_> {
    fn drop(&mut self) {
        self.compiles
            .foreground_gpl_waiters
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// RAII guard tracking an active synchronous pipeline compile on the device.
pub(crate) struct SyncPsoCompileGuard<'a> {
    counter: &'a std::sync::atomic::AtomicU64,
}

impl Drop for SyncPsoCompileGuard<'_> {
    fn drop(&mut self) {
        self.counter
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// RAII guard marking an active foreground `gal-render` pipeline compilation.
pub(crate) struct ForegroundPsoGuard<'a> {
    compiles: &'a ForegroundCompiles,
}

impl Drop for ForegroundPsoGuard<'_> {
    fn drop(&mut self) {
        self.compiles.end();
    }
}

/// Bounded background thread pool owned by [`VulkanDevice`] for async shader
/// work (`background_context_action`) and background GPL link-time optimization.
pub(crate) struct BackgroundWorkerPool {
    tx: Option<std::sync::mpsc::Sender<Box<dyn FnOnce() + Send>>>,
    workers: Vec<std::thread::JoinHandle<()>>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
}

impl BackgroundWorkerPool {
    fn new(num_threads: usize, lower_priority: bool, name_prefix: &str) -> Self {
        let count = num_threads.clamp(1, 2);
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send>>();
        let shared_rx = Arc::new(Mutex::new(rx));
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut workers = Vec::with_capacity(count);
        for idx in 0..count {
            let rx_clone = Arc::clone(&shared_rx);
            let cancel_clone = Arc::clone(&cancelled);
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("{name_prefix}{idx}"))
                .spawn(move || {
                    if lower_priority {
                        lower_current_thread_priority();
                    }
                    loop {
                        let job = {
                            let Ok(guard) = rx_clone.lock() else {
                                break;
                            };
                            guard.recv()
                        };
                        match job {
                            Ok(task) => {
                                if !cancel_clone.load(std::sync::atomic::Ordering::Acquire) {
                                    task();
                                }
                            }
                            Err(_) => break,
                        }
                    }
                })
            {
                workers.push(handle);
            }
        }
        Self {
            tx: Some(tx),
            workers,
            cancelled,
        }
    }

    /// Drop every job that has not started yet, and all later ones, without running
    /// them. Does not wait for the jobs that are running.
    fn cancel_queued(&self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn spawn(&self, job: Box<dyn FnOnce() + Send>) {
        if let Some(ref tx) = self.tx {
            let _ = tx.send(job);
        } else {
            job();
        }
    }

    fn shutdown(&mut self) {
        self.tx = None;
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

impl Drop for BackgroundWorkerPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Lock guard over [`VulkanDevice`]'s live descriptor/attachment handle sets,
/// allowing batched liveness validation with a single leaf mutex acquisition.
pub(crate) struct LiveHandlesGuard<'a> {
    guard: parking_lot::MutexGuard<'a, LiveDescriptorHandles>,
    dummy_buffer_view: vk::BufferView,
    dummy_sampler: vk::Sampler,
}

impl LiveHandlesGuard<'_> {
    /// Whether `view` is non-null and still live on this device.
    #[must_use]
    pub(crate) fn is_image_view_live(&self, view: vk::ImageView) -> bool {
        view != vk::ImageView::null() && self.guard.image_views.contains_key(&view.as_raw())
    }

    /// Return `view` if it is still the live view with the ID `id`, and not a newer one
    /// that got the same handle, otherwise `fallback`.
    #[must_use]
    pub(crate) fn identified_image_view_or(
        &self,
        view: vk::ImageView,
        id: u64,
        fallback: vk::ImageView,
    ) -> vk::ImageView {
        if self.guard.is_image_view(view, id) {
            view
        } else {
            fallback
        }
    }

    /// Return `view` if it is still the live view with the ID `id`, and not a newer one
    /// that got the same handle, otherwise the device dummy buffer view.
    #[must_use]
    pub(crate) fn identified_buffer_view_or_dummy(
        &self,
        view: vk::BufferView,
        id: u64,
    ) -> vk::BufferView {
        if self.guard.is_buffer_view(view, id) {
            view
        } else {
            self.dummy_buffer_view
        }
    }

    /// Return `view` if non-null and still live, otherwise `fallback`.
    #[must_use]
    pub(crate) fn image_view_or(
        &self,
        view: vk::ImageView,
        fallback: vk::ImageView,
    ) -> vk::ImageView {
        if self.is_image_view_live(view) {
            view
        } else {
            fallback
        }
    }

    /// Return `view` if non-null and still live, otherwise the device dummy buffer view.
    #[must_use]
    pub(crate) fn buffer_view_or_dummy(&self, view: vk::BufferView) -> vk::BufferView {
        if view != vk::BufferView::null() && self.guard.buffer_views.contains_key(&view.as_raw()) {
            view
        } else {
            self.dummy_buffer_view
        }
    }

    /// Return `sampler` if non-null and still live, otherwise the device dummy sampler.
    #[must_use]
    pub(crate) fn sampler_or_dummy(&self, sampler: vk::Sampler) -> vk::Sampler {
        if sampler != vk::Sampler::null() && self.guard.samplers.contains(&sampler.as_raw()) {
            sampler
        } else {
            self.dummy_sampler
        }
    }
}

/// Hashable value key for deduplicating identical `vk::Sampler` objects so
/// bindless sampler pools (up to 4,096 direct entries) never exceed Vulkan's
/// `maxSamplerAllocationCount` limit (4,000 on Intel GPUs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SamplerCacheKey {
    pub(crate) mag_filter: i32,
    pub(crate) min_filter: i32,
    pub(crate) mipmap_mode: i32,
    pub(crate) address_u: i32,
    pub(crate) address_v: i32,
    pub(crate) address_w: i32,
    pub(crate) mip_lod_bias_bits: u32,
    pub(crate) anisotropy_enable: bool,
    pub(crate) max_anisotropy_bits: u32,
    pub(crate) compare_enable: bool,
    pub(crate) compare_op: i32,
    pub(crate) min_lod_bits: u32,
    pub(crate) max_lod_bits: u32,
    pub(crate) border_color: i32,
    pub(crate) custom_border_bits: Option<[u32; 4]>,
}

/// Lock-free per-submission slot tracking the highest guest sync id recorded
/// on that submission so [`VulkanDevice::wait_sync`] can retire completed syncs
/// directly from `vkGetSemaphoreCounterValue` without locking `sync_sub_map` or
/// `recorder`.
#[derive(Default)]
struct SyncSubRingSlot {
    sub_before: std::sync::atomic::AtomicU64,
    max_sync_id: std::sync::atomic::AtomicU64,
    sub_after: std::sync::atomic::AtomicU64,
}

/// Counts its thread as blocked on a guest sync for as long as it lives. See
/// [`VulkanDevice::waiting_sync_threads_fast`].
pub(crate) struct SyncWaitGuard<'a> {
    waiting: &'a std::sync::atomic::AtomicU32,
}

impl<'a> SyncWaitGuard<'a> {
    fn new(waiting: &'a std::sync::atomic::AtomicU32) -> Self {
        waiting.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Self { waiting }
    }
}

impl Drop for SyncWaitGuard<'_> {
    fn drop(&mut self) {
        self.waiting
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// RAII guard preventing a concurrent `CommandRecorder::flush` from submitting
/// a BDA-using active command buffer while a Vulkan §6.9 direct host write
/// (`VulkanBuffer::write_idle`) is in progress.
pub(crate) struct BdaDirectWriteGuard<'a> {
    device: &'a VulkanDevice,
}

impl Drop for BdaDirectWriteGuard<'_> {
    fn drop(&mut self) {
        self.device
            .bda_direct_writes_in_flight
            .fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

/// Maximum number of `VkBufferView` handles cached device-wide on `>= 8 GiB` GPUs.
const MAX_CACHED_BUFFER_VIEWS: usize = 32_768;

/// Maximum number of `VkBufferView` handles cached device-wide on `~6 GiB` low-VRAM GPUs.
const MAX_CACHED_BUFFER_VIEWS_MID_VRAM: usize = 16_384;

/// Maximum number of `VkBufferView` handles cached device-wide on `<= 4.5 GiB` discrete GPUs.
const MAX_CACHED_BUFFER_VIEWS_LOW_VRAM: usize = 8_192;

/// Maximum number of `VkBufferView` handles cached per individual `VkBuffer` on `>= 8 GiB` GPUs.
const MAX_CACHED_BUFFER_VIEWS_PER_BUFFER: usize = 16_384;

/// Maximum number of `VkBufferView` handles cached per individual `VkBuffer` on
/// `~6 GiB` low-VRAM GPUs.
const MAX_CACHED_BUFFER_VIEWS_PER_BUFFER_MID_VRAM: usize = 4_096;

/// Maximum number of `VkBufferView` handles cached per individual `VkBuffer` on
/// `<= 4.5 GiB` discrete GPUs.
const MAX_CACHED_BUFFER_VIEWS_PER_BUFFER_LOW_VRAM: usize = 2_048;

/// Minimum frame age (`last_used_frame + 4 < cur_frame`) before a cached
/// `VkBufferView` is eligible for cold LRU eviction when [`BufferViewCache`] is full.
const BUFFER_VIEW_COLD_EVICT_FRAMES: u32 = 4;

/// Number of core Vulkan format IDs (`0..=256`) memoized lock-free for texel
/// buffer format feature queries on [`VulkanDevice`].
const TEXEL_FMT_CACHE_LEN: usize = 257;

/// Bit set in `VulkanDevice::texel_buffer_format_support` once a format entry
/// has been queried from the physical device.
const TEXEL_FMT_CACHE_KNOWN: u8 = 1 << 0;

/// Bit set when the format supports `VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT`.
const TEXEL_FMT_CACHE_UNIFORM: u8 = 1 << 1;

/// Bit set when the format supports `VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT`.
const TEXEL_FMT_CACHE_STORAGE: u8 = 1 << 2;

/// Effective `(global, per_buffer)` limits for [`BufferViewCache`].
#[inline]
const fn buffer_view_cache_limits(
    is_very_low_vram_discrete: bool,
    is_low_vram: bool,
) -> (usize, usize) {
    if is_very_low_vram_discrete {
        (
            MAX_CACHED_BUFFER_VIEWS_LOW_VRAM,
            MAX_CACHED_BUFFER_VIEWS_PER_BUFFER_LOW_VRAM,
        )
    } else if is_low_vram {
        (
            MAX_CACHED_BUFFER_VIEWS_MID_VRAM,
            MAX_CACHED_BUFFER_VIEWS_PER_BUFFER_MID_VRAM,
        )
    } else {
        (MAX_CACHED_BUFFER_VIEWS, MAX_CACHED_BUFFER_VIEWS_PER_BUFFER)
    }
}

/// Sub-key within one `VkBuffer` for [`BufferViewCache`]: `(format, offset, aligned_range)`.
type BufferViewSubKey = (vk::Format, vk::DeviceSize, vk::DeviceSize);

/// Device-level cache of `VkBufferView` handles grouped by owning `VkBuffer` raw handle.
///
/// Each entry stores `(view, last_used_frame)` so ring-buffer TBO workloads
/// that eventually saturate the cap evict bounded batches of cold views
/// (`last_used_frame + 4 < cur_frame`) via deferred drop instead of falling back
/// to permanent uncached `VkBufferView` churn.
#[derive(Default)]
struct BufferViewCache {
    by_buffer: std::collections::HashMap<
        u64,
        std::collections::HashMap<BufferViewSubKey, (vk::BufferView, u32)>,
    >,
    /// Active reference count of live `VulkanTexture` instances pinning each
    /// cached `VkBufferView` (`view.as_raw() -> count`). Pinned views are never
    /// evicted by [`Self::evict_cold`], so bound texel/bindless descriptors
    /// keep their live handles for the full lifetime of the texture.
    pins: std::collections::HashMap<u64, u32>,
    total_views: usize,
}

impl BufferViewCache {
    fn get_touch_pin(
        &mut self,
        buffer: vk::Buffer,
        key: BufferViewSubKey,
        cur_frame: u32,
    ) -> Option<vk::BufferView> {
        let (view, last_used) = self.by_buffer.get_mut(&buffer.as_raw())?.get_mut(&key)?;
        *last_used = cur_frame;
        let v = *view;
        let count = self.pins.entry(v.as_raw()).or_insert(0);
        *count = count.saturating_add(1);
        Some(v)
    }

    fn insert_pinned(
        &mut self,
        buffer: vk::Buffer,
        key: BufferViewSubKey,
        view: vk::BufferView,
        cur_frame: u32,
    ) {
        self.by_buffer
            .entry(buffer.as_raw())
            .or_default()
            .insert(key, (view, cur_frame));
        let count = self.pins.entry(view.as_raw()).or_insert(0);
        *count = count.saturating_add(1);
        self.total_views += 1;
    }

    fn unpin(&mut self, view: vk::BufferView) {
        let raw = view.as_raw();
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.pins.entry(raw) {
            let next = e.get().saturating_sub(1);
            if next == 0 {
                e.remove();
            } else {
                *e.get_mut() = next;
            }
        }
    }

    fn has_capacity_for(
        &self,
        buffer: vk::Buffer,
        is_very_low_vram_discrete: bool,
        is_low_vram: bool,
    ) -> bool {
        let (max_total, max_per_buffer) =
            buffer_view_cache_limits(is_very_low_vram_discrete, is_low_vram);
        self.total_views < max_total
            && self
                .by_buffer
                .get(&buffer.as_raw())
                .is_none_or(|per_buf| per_buf.len() < max_per_buffer)
    }

    /// Evicts a bounded batch of cold, unpinned cached `VkBufferView` handles
    /// whose `last_used_frame + 4 < cur_frame` when either the per-buffer or
    /// global cache cap is reached, returning the evicted handles for deferred
    /// drop. Views pinned by any live `VulkanTexture` are never evicted.
    fn evict_cold(
        &mut self,
        buffer: vk::Buffer,
        cur_frame: u32,
        is_very_low_vram_discrete: bool,
        is_low_vram: bool,
    ) -> Vec<vk::BufferView> {
        let (max_total, max_per_buffer) =
            buffer_view_cache_limits(is_very_low_vram_discrete, is_low_vram);
        let is_cold =
            |last_used: u32| cur_frame.saturating_sub(last_used) > BUFFER_VIEW_COLD_EVICT_FRAMES;
        let pins = &self.pins;
        let mut evicted = Vec::new();

        // 1. Evict cold unpinned views from `buffer` first if per-buffer cap is hit.
        let per_buf_target = (max_per_buffer / 8).clamp(64, 1024);
        if let Some(per_buf) = self
            .by_buffer
            .get_mut(&buffer.as_raw())
            .filter(|per_buf| per_buf.len() >= max_per_buffer)
        {
            let mut removed = 0usize;
            per_buf.retain(|_, &mut (view, last_used)| {
                if removed < per_buf_target
                    && is_cold(last_used)
                    && !pins.contains_key(&view.as_raw())
                {
                    evicted.push(view);
                    removed += 1;
                    false
                } else {
                    true
                }
            });
            self.total_views = self.total_views.saturating_sub(removed);
            if per_buf.is_empty() {
                self.by_buffer.remove(&buffer.as_raw());
            }
        }

        // 2. Evict cold unpinned views globally if the device-wide cap is still hit.
        if self.total_views >= max_total {
            let global_target = (max_total / 8).clamp(64, 2048);
            let mut removed = 0usize;
            self.by_buffer.retain(|_, per_buf| {
                if removed < global_target {
                    per_buf.retain(|_, &mut (view, last_used)| {
                        if removed < global_target
                            && is_cold(last_used)
                            && !pins.contains_key(&view.as_raw())
                        {
                            evicted.push(view);
                            removed += 1;
                            false
                        } else {
                            true
                        }
                    });
                }
                !per_buf.is_empty()
            });
            self.total_views = self.total_views.saturating_sub(removed);
        }

        evicted
    }

    fn take_for_buffer(&mut self, buffer: vk::Buffer) -> Vec<vk::BufferView> {
        let Some(views) = self.by_buffer.remove(&buffer.as_raw()) else {
            return Vec::new();
        };
        self.total_views = self.total_views.saturating_sub(views.len());
        views
            .into_values()
            .map(|(view, _)| {
                self.pins.remove(&view.as_raw());
                view
            })
            .collect()
    }

    fn drain_all(&mut self) -> Vec<vk::BufferView> {
        self.total_views = 0;
        self.pins.clear();
        self.by_buffer
            .drain()
            .flat_map(|(_, views)| views.into_values().map(|(view, _)| view))
            .collect()
    }
}

/// Lock-free readiness atomics shared between [`crate::queries::VulkanCounters`]
/// and [`VulkanDevice::has_ready_counters`] so producer threads can skip
/// enqueuing redundant `RenderCmd::UpdateCounters` messages and skip unchanged
/// `MemoryManager` counter writeback sweeps without locking the counter manager
/// or command recorder.
pub(crate) struct CounterReadyState {
    /// Bitmask of active hardware counters (`0` when no counter is active).
    pub(crate) active_mask: std::sync::atomic::AtomicU8,
    /// Earliest GPU submission ID among front pending spans (`u64::MAX` when empty).
    pub(crate) min_pending_sub: std::sync::atomic::AtomicU64,
    /// Highest retired GPU submission ID already reclaimed through
    /// `CommandRecorder::reclaim_nonblocking()`.
    pub(crate) last_reclaimed_sub: std::sync::atomic::AtomicU64,
    /// Monotonic counter bumped whenever any GPU counter span finishes resolving
    /// (or an immediate pre-resolved span becomes visible after `slot.set()`).
    pub(crate) resolved_counter_gen: std::sync::atomic::AtomicU64,
    /// Highest retired GPU submission ID for which a producer has already
    /// claimed an in-flight `RenderCmd::UpdateCounters`.
    pub(crate) enqueued_update_sub: std::sync::atomic::AtomicU64,
    /// Monotonic counter bumped by `VulkanCounters::report_async` AFTER
    /// publishing `min_pending_sub` for every newly queued unresolved span so
    /// already-retired spans (including `min_sub == 0`) always wake one claim
    /// even when `retired == enqueued_update_sub`.
    pub(crate) pending_span_gen: std::sync::atomic::AtomicU64,
    /// Highest `pending_span_gen` already claimed for an in-flight
    /// `RenderCmd::UpdateCounters`.
    pub(crate) enqueued_span_gen: std::sync::atomic::AtomicU64,
    /// Monotonic counter bumped by `VulkanCounters::report_async` when returning
    /// a pre-resolved span (`is_resolved() == true`), paired with
    /// `flushed_immediate_seq` on `gal-render` so `resolved_counter_gen` is
    /// guaranteed to advance strictly after `ThreadedCounterEvent::slot` is set.
    pub(crate) immediate_resolve_seq: std::sync::atomic::AtomicU64,
    /// Highest `immediate_resolve_seq` claimed by a producer thread.
    pub(crate) enqueued_immediate_seq: std::sync::atomic::AtomicU64,
    /// Highest `immediate_resolve_seq` observed by `VulkanCounters::update_counters`.
    pub(crate) flushed_immediate_seq: std::sync::atomic::AtomicU64,
    /// Microseconds since `epoch_instant` of the last 200 µs throttled timeline
    /// poll from `has_ready_counters` / `try_claim_counter_update`.
    pub(crate) last_counter_poll_us: std::sync::atomic::AtomicU64,
}

impl CounterReadyState {
    pub(crate) const fn new() -> Self {
        Self {
            active_mask: std::sync::atomic::AtomicU8::new(0),
            min_pending_sub: std::sync::atomic::AtomicU64::new(u64::MAX),
            last_reclaimed_sub: std::sync::atomic::AtomicU64::new(0),
            resolved_counter_gen: std::sync::atomic::AtomicU64::new(0),
            enqueued_update_sub: std::sync::atomic::AtomicU64::new(0),
            pending_span_gen: std::sync::atomic::AtomicU64::new(0),
            enqueued_span_gen: std::sync::atomic::AtomicU64::new(0),
            immediate_resolve_seq: std::sync::atomic::AtomicU64::new(0),
            enqueued_immediate_seq: std::sync::atomic::AtomicU64::new(0),
            flushed_immediate_seq: std::sync::atomic::AtomicU64::new(0),
            last_counter_poll_us: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Pure read-only check for whether any immediate resolve, pending counter
    /// span, or newly retired submission is ready for `update_counters()`.
    pub(crate) fn is_ready_for_retired(&self, retired: u64) -> bool {
        let imm_seq = self
            .immediate_resolve_seq
            .load(std::sync::atomic::Ordering::Acquire);
        if imm_seq
            > self
                .flushed_immediate_seq
                .load(std::sync::atomic::Ordering::Acquire)
        {
            return true;
        }
        let min_sub = self
            .min_pending_sub
            .load(std::sync::atomic::Ordering::Acquire);
        let last_reclaimed = self
            .last_reclaimed_sub
            .load(std::sync::atomic::Ordering::Acquire);
        (min_sub != u64::MAX && retired >= min_sub) || retired > last_reclaimed
    }

    /// Atomically claims at most one `RenderCmd::UpdateCounters` push per
    /// retired GPU submission, newly ready pending counter span (including
    /// `min_sub == 0` or `min_sub <= retired`), or immediate pre-resolved span.
    pub(crate) fn try_claim_for_retired(&self, retired: u64) -> bool {
        let imm_seq = self
            .immediate_resolve_seq
            .load(std::sync::atomic::Ordering::Acquire);
        if imm_seq
            > self
                .enqueued_immediate_seq
                .load(std::sync::atomic::Ordering::Acquire)
            && self
                .enqueued_immediate_seq
                .fetch_max(imm_seq, std::sync::atomic::Ordering::AcqRel)
                < imm_seq
        {
            return true;
        }
        // Load `pending_span_gen` BEFORE `min_pending_sub` (paired with
        // `publish_min_pending_sub` BEFORE `pending_span_gen.fetch_add` in
        // `VulkanCounters::report_async`).
        let span_gen = self
            .pending_span_gen
            .load(std::sync::atomic::Ordering::Acquire);
        let min_sub = self
            .min_pending_sub
            .load(std::sync::atomic::Ordering::Acquire);
        let last_reclaimed = self
            .last_reclaimed_sub
            .load(std::sync::atomic::Ordering::Acquire);
        let span_ready = min_sub != u64::MAX && retired >= min_sub;
        let sub_retired = retired > last_reclaimed;
        if !span_ready && !sub_retired {
            return false;
        }
        let claimed_sub = retired > 0
            && self
                .enqueued_update_sub
                .fetch_max(retired, std::sync::atomic::Ordering::AcqRel)
                < retired;
        let claimed_span = span_ready
            && self
                .enqueued_span_gen
                .fetch_max(span_gen, std::sync::atomic::Ordering::AcqRel)
                < span_gen;
        claimed_sub || claimed_span
    }
}

/// A live Vulkan context: instance, chosen device, queue, allocator, batched
/// command recorder, and pipeline/render-pass/layout caches.
///
/// Dropping it drains GPU work and tears down caches, resources, the allocator,
/// the device, and the instance in strict Vulkan dependency order.
#[allow(clippy::struct_excessive_bools)]
pub struct VulkanDevice {
    /// Batched command buffer pool, active render pass tracker, and sync manager.
    recorder: parking_lot::Mutex<crate::cb_pool::CommandRecorder>,
    /// Readback snapshots of `recorder`, which retire without locking it.
    readback_ring: Arc<parking_lot::Mutex<crate::cb_pool::ReadbackRing>>,
    /// Lock-free mirror of `CommandRecorder::current_submission_id` for zero-lock
    /// submission snapshots in draw/dispatch and buffer hazard fast paths.
    current_submission_atomic: std::sync::atomic::AtomicU64,
    /// Lock-free mirror of `CommandRecorder::retired_submission_id` for zero-lock
    /// buffer hazard fast-path checks in `BufferRegistry::set_data`.
    retired_submission_atomic: std::sync::atomic::AtomicU64,
    /// Lock-free mirror of `CommandRecorder::highest_retired_sync` for zero-lock
    /// `get_current_sync` and fast-path `wait_sync`.
    highest_retired_sync_atomic: std::sync::atomic::AtomicU64,
    /// Same, but without what only the lock-free paths found to be finished: the recorder
    /// has yet to destroy what was deleted before that.
    cleanup_sync_atomic: std::sync::atomic::AtomicU64,
    /// Lock-free 32-slot ring mapping recent `sub_id -> max guest sync_id` so
    /// `wait_sync` can confirm retirement from `timeline_sem` with zero locks.
    sync_sub_ring: [SyncSubRingSlot; 32],
    /// Leaf read-mostly mirror of `CommandRecorder::syncs` (`guest_sync_id -> sub_id`)
    /// so `wait_sync` can resolve submitted syncs and wait directly on `timeline_sem`
    /// without ever acquiring `self.recorder`. Lock order: ALWAYS `recorder -> sync_sub_map`.
    sync_sub_map: parking_lot::RwLock<std::collections::HashMap<u64, u64>>,
    /// Monotonic base instant for throttling repeated non-blocking fence polls.
    epoch_instant: std::time::Instant,
    /// Microseconds since `epoch_instant` of the last non-blocking fence poll
    /// (`0` = never polled or reset by a new submission/retirement).
    last_nonblocking_reclaim_us: std::sync::atomic::AtomicU64,
    /// Shared lock-free readiness atomics registered by the pipeline's primary
    /// [`crate::queries::VulkanCounters`] instance.
    primary_counters: std::sync::OnceLock<Arc<CounterReadyState>>,
    /// Highest submission id that executed a graphics draw or compute dispatch
    /// whose SPIR-V uses `PhysicalStorageBufferAddresses` (BDA), so
    /// `BufferRegistry::set_data` orders CPU updates to BDA-exposed buffers
    /// through GPU transfers instead of tearing live mapped memory.
    last_bda_submission_atomic: std::sync::atomic::AtomicU64,
    /// Highest already-submitted submission id (`vkQueueSubmit`) that executed
    /// a BDA shader. Distinct from `last_bda_submission_atomic`, which is
    /// recorded when encoding into the still-open command buffer: under
    /// Vulkan §6.9 Host Write Ordering, host-mapped writes that happen-before
    /// `vkQueueSubmit` of `current_sub` are automatically visible to
    /// `current_sub` when `last_submitted_bda_sub <= retired`.
    last_submitted_bda_sub: std::sync::atomic::AtomicU64,
    /// Count of in-progress Vulkan §6.9 direct host writes to BDA-exposed
    /// buffers, paired with `last_submitted_bda_sub` so a concurrent
    /// `vkQueueSubmit` of the active BDA command buffer waits until every
    /// in-flight `write_idle` completes.
    bda_direct_writes_in_flight: std::sync::atomic::AtomicU32,
    /// Monotonic epoch incremented each time `CommandRecorder::end_render_pass`
    /// flushes deferred mid-pass buffer mirror copies into canonical `VkBuffer`s.
    mirror_epoch_atomic: std::sync::atomic::AtomicU64,
    /// Lock-free flag indicating whether `CommandRecorder` currently holds
    /// queued mid-render-pass buffer mirror copies waiting to flush to canonical
    /// `VkBuffer`s (lets BDA draws skip closing open render passes when clean).
    has_deferred_mirrors: std::sync::atomic::AtomicBool,
    /// Lock-free bitmask packing the 5 hot per-draw recorder state flags
    /// (`strict_flush_pending`, `in_render_pass`, `has_pending_clear`,
    /// `active_slot_has_readbacks`, `has_bda_deferred_mirrors`) into a single
    /// cache-hot `AtomicU32` so draw/compute fast paths inspect multiple flags
    /// in one `Acquire` load.
    recorder_flags: std::sync::atomic::AtomicU32,
    /// Whether draws that only read through raw device addresses have to see the queued
    /// mirrors of `REC_FLAG_HAS_BDA_DEFERRED_MIRRORS`, rather than being allowed to miss
    /// them until the guest invalidates its shader caches.
    bda_mirrors_published: std::sync::atomic::AtomicBool,
    /// Bumped whenever the guest invalidates its shader data cache. Starts at 1.
    shader_data_inval_gen: std::sync::atomic::AtomicU64,
    /// Stays `true` after [`Self::bump_shader_data_inval_gen`] until a subsequent
    /// BDA draw/dispatch drains or observes zero queued mirrors, catching inline
    /// UBO writes that were uploaded lazily after the invalidation call.
    shader_data_inval_pending: std::sync::atomic::AtomicBool,
    /// `shader_data_inval_gen` as of the oldest queued mirror that holds an inline uniform
    /// buffer update of a `bda_exposed` buffer, or `0` without any. Those are not covered
    /// by `REC_FLAG_HAS_BDA_DEFERRED_MIRRORS`.
    ubo_inline_mirror_gen: std::sync::atomic::AtomicU64,
    /// Lock-free mirror of whether the open command buffer is worth submitting to an
    /// idle GPU without splitting a render pass or a clear waiting to fuse.
    idle_kick_eligible: std::sync::atomic::AtomicBool,
    /// Lock-free mirror of whether the open command buffer has enough commands to be
    /// worth submitting while a guest thread is blocked on a sync.
    active_slot_has_work: std::sync::atomic::AtomicBool,
    /// Threads blocked in [`Self::wait_sync`] until the GPU gets there.
    waiting_sync_threads: std::sync::atomic::AtomicU32,
    /// Presented frame number of the most recent guest sync/readback wait
    /// (`u32::MAX` when no wait has occurred yet).
    last_guest_sync_wait_frame: std::sync::atomic::AtomicU32,
    /// Highest unsubmitted submission id urgently awaited by a live `wait_sync` /
    /// `wait_or_flush_submission` caller (`0` = none). Checked lock-free by
    /// `CommandRecorder::note_command` so `gal-render` immediately submits the
    /// active command buffer instead of extending it across hundreds of draws.
    urgent_sync_sub: std::sync::atomic::AtomicU64,
    /// Microseconds since `epoch_instant` of the last timeline poll by
    /// [`Self::current_sync_fast`] (`0` = never polled).
    last_current_sync_poll_us: std::sync::atomic::AtomicU64,
    /// Monotonic generation bumped whenever a buffer mirror is drained or a
    /// buffer is deleted/cleared, allowing `VulkanPipeline::resolve_buffers_for_draw`
    /// to reuse resolved `(vk::Buffer, offset, len)` entries across draws in the same `sub_id`.
    buf_resolve_gen_atomic: std::sync::atomic::AtomicU64,
    /// Per-handle-bucket atomic mirror generation (`handle.0 & 63`) bumped when
    /// a mid-render-pass mirror is recorded on that buffer so mirroring UBO ring
    /// buffer A never evicts unrelated cached VBs/IB/UBOs in `ResolvedBindings`.
    mirror_bucket_gen: [std::sync::atomic::AtomicU64; 64],
    /// Global atomic seqlock counter bumped twice (entry + exit) whenever any
    /// buffer records a mid-pass mirror: EVEN (`>= 2`) = quiescent, ODD = writer
    /// in progress. Enables O(1) unchanged-binding fast-skip in `resolve_buffers_for_draw`.
    mirror_write_gen_atomic: std::sync::atomic::AtomicU64,
    /// Monotonic counter bumped only when a `VkBuffer` is actually deleted or
    /// the registry is cleared (never on mid-pass mirror flushes), allowing
    /// cross-frame persistent Set 1 (SSBO) descriptor sets to remain valid.
    buf_delete_gen_atomic: std::sync::atomic::AtomicU64,
    /// Optional Vulkan 1.2 timeline semaphore signaled monotonically with each
    /// submitted command buffer's `sub_id`, enabling lock-free cross-thread
    /// `wait_sync` / `wait_submission` without stalling `GPU.MainThread` on
    /// `self.recorder`.
    timeline_sem: vk::Semaphore,
    /// Dedicated Vulkan 1.2 timeline semaphore signaled asynchronously by
    /// `vkQueueBindSparse` and awaited by the next `vkQueueSubmit`, eliminating
    /// synchronous CPU fence stalls on sparse texture/buffer page binds.
    sparse_timeline_sem: vk::Semaphore,
    sparse_timeline_val: std::sync::atomic::AtomicU64,
    pending_sparse_wait_val: std::sync::atomic::AtomicU64,
    /// Value of `sparse_timeline_sem` after the last `vkQueueBindSparse` that waits for
    /// the GPU. The next ones must not overtake it.
    last_sparse_unbind_val: std::sync::atomic::AtomicU64,
    /// Sparse images that have memory to give back once the GPU is done with it.
    sparse_releases: parking_lot::Mutex<Vec<std::sync::Weak<parking_lot::Mutex<SparseImageState>>>>,
    /// Live `VkImageView`/`VkBufferView`/`VkSampler` registry (leaf lock).
    live_handles: parking_lot::Mutex<LiveDescriptorHandles>,
    /// Device-level `VkBufferView` cache grouped by owning `VkBuffer` (leaf lock).
    buffer_view_cache: parking_lot::Mutex<BufferViewCache>,
    /// Lock-free cache of `UNIFORM_TEXEL_BUFFER` / `STORAGE_TEXEL_BUFFER`
    /// support bits for standard Vulkan formats (`0..=256`).
    texel_buffer_format_support: [std::sync::atomic::AtomicU8; TEXEL_FMT_CACHE_LEN],
    /// Refcounted deduplication cache for `vk::Sampler` objects.
    sampler_cache:
        parking_lot::Mutex<std::collections::HashMap<SamplerCacheKey, (vk::Sampler, usize)>>,
    /// Cached render passes and framebuffers (with O(1) view invalidation).
    rp_cache: parking_lot::Mutex<crate::render_pass::RenderPassCache>,
    /// Cached descriptor set layouts and pipeline layouts.
    layout_cache: parking_lot::Mutex<crate::pipeline_cache::PipelineLayoutCache>,
    /// Application-level graphics and compute pipeline cache.
    pso_cache: parking_lot::Mutex<crate::pipeline_cache::PipelineCacheStore>,
    /// Lazy MSAA <-> Non-MSAA sample pack/unpack helper cache.
    msaa_copy: parking_lot::Mutex<Option<crate::msaa_copy::MsaaCopyCache>>,
    /// Fallback dummy resources for unbound shader bindings and zero vertex attrs.
    dummy: DummyResources,
    /// Device-memory allocator (dropped before the device).
    allocator: Option<Mutex<Allocator>>,
    /// Free bytes in the shared VRAM blocks of `allocator`, which keeps this up to date.
    vram_suballocator_free: Arc<std::sync::atomic::AtomicU64>,
    /// The cache of `driver_cache` for pipelines that do not belong to a program.
    pipeline_cache: vk::PipelineCache,
    /// The caches for everything that is compiled for a program, and their files. Destroyed
    /// in `Drop`.
    driver_cache: Arc<DriverPipelineCache>,
    /// Whether pipeline creation can be told to fail instead of compiling anything
    /// (`pipelineCreationCacheControl`).
    pipeline_creation_cache_control: bool,
    /// Compiles compute pipelines ahead of their first dispatch.
    compute_prewarm: Arc<ComputePrewarmer>,
    /// Compiles formatless graphics GPL shader libraries ahead of their first draw.
    graphics_prewarm: Arc<GraphicsGplPrewarmer>,
    /// Set once the session is over: rendering is skipped, resources are still freed.
    shutting_down: std::sync::atomic::AtomicBool,
    /// Set once a driver call reported the device as lost.
    device_lost: std::sync::atomic::AtomicBool,
    /// Compute pipeline a dispatch may be waiting for in `compute_prewarm`, so that
    /// [`Self::begin_shutdown`] can end the wait.
    claiming_compute: parking_lot::Mutex<Option<crate::pipeline_cache::ComputePipelineKey>>,
    /// Held while `driver_cache` is being saved; `true` once that has happened.
    cache_saved: Arc<parking_lot::Mutex<bool>>,
    /// Microseconds since `epoch_instant` of the last background save of
    /// `driver_cache` (`0` if none yet).
    last_cache_save_us: std::sync::atomic::AtomicU64,
    /// Microsecond timestamp (since `epoch_instant`) of the last background idle
    /// `DriverPipelineCache` shard eviction check.
    last_shard_evict_us: std::sync::atomic::AtomicU64,
    /// Logical device.
    device: Device,
    /// The graphics+compute queue.
    queue: vk::Queue,
    /// The queue family index `queue` was taken from.
    queue_family_index: u32,
    /// Queue for reading retired buffers back independently of `queue`, its family
    /// index, and the lock that synchronizes access to it.
    transfer_queue: Option<(vk::Queue, u32, parking_lot::Mutex<()>)>,
    /// Selected physical device.
    physical_device: vk::PhysicalDevice,
    /// Human-readable device name (for diagnostics).
    device_name: String,
    /// Whether `VK_KHR_swapchain` (+ `VK_KHR_surface`) is enabled, so the
    /// swapchain present path is available.
    swapchain_supported: bool,
    /// Whether `VK_EXT_headless_surface` is enabled (for headless swapchains).
    headless_surface_supported: bool,
    /// The `VK_EXT_transform_feedback` command loader, present iff the device
    /// supports transform feedback (capturing vertex-stage outputs).
    transform_feedback: Option<ash::ext::transform_feedback::Device>,
    /// The `VK_EXT_conditional_rendering` command loader, present iff the device
    /// supports GPU-side conditional rendering predicates (eliminates mid-frame
    /// occlusion-query CPU stalls in games like `BotW`).
    conditional_rendering: Option<ash::ext::conditional_rendering::Device>,
    /// Markers that tell where the GPU was when the device was lost, present iff
    /// `RYUJINX_GPU_CHECKPOINTS` asks for them and the device supports them.
    checkpoints: Option<GpuCheckpoints>,
    /// The `VK_EXT_extended_dynamic_state` command loader (dynamic cull/front/
    /// topology/depth/stencil), eliminating 5x-10x PSO permutations.
    extended_dynamic_state: Option<ash::ext::extended_dynamic_state::Device>,
    /// The `VK_EXT_extended_dynamic_state2` command loader (dynamic depth-bias
    /// enable, primitive-restart enable, rasterizer discard, logic op, patch control points).
    extended_dynamic_state2: Option<ash::ext::extended_dynamic_state2::Device>,
    /// The `VK_EXT_extended_dynamic_state3` command loader (per-bit dynamic
    /// polygon mode, depth clamp, depth clip range, logic-op enable, blend, alpha-to-coverage/one).
    extended_dynamic_state3: Option<ash::ext::extended_dynamic_state3::Device>,
    /// The `VK_EXT_vertex_input_dynamic_state` command loader (eliminates vertex
    /// layout PSO & GPL vertex-input library permutations).
    vertex_input_dynamic_state: Option<ash::ext::vertex_input_dynamic_state::Device>,
    /// True when Vulkan 1.3 core `dynamicRendering` is enabled (uses `self.device.cmd_*_rendering`).
    dynamic_rendering_core: bool,
    /// Vulkan 1.2 `VK_KHR_dynamic_rendering` loader when core 1.3 is unavailable.
    dynamic_rendering_khr: Option<ash::khr::dynamic_rendering::Device>,
    /// Per-feature subset of `VK_EXT_extended_dynamic_state3` enabled on this device.
    eds3_features: Eds3Features,
    /// The `VK_KHR_push_descriptor` command loader (eliminates per-draw Set 0
    /// `vkAllocateDescriptorSets` + `vkUpdateDescriptorSets` churn).
    push_descriptor: Option<ash::khr::push_descriptor::Device>,
    /// Physical device `maxPushDescriptors` limit (`0` when unsupported).
    max_push_descriptors: u32,
    /// Optional `VK_EXT_external_memory_host` loader for zero-copy GPU BDA import
    /// of guest DRAM slabs without duplicating memory or CPU->GPU copies.
    external_memory_host: Option<ash::ext::external_memory_host::Device>,
    /// Required host-pointer & byte-length alignment for `VK_EXT_external_memory_host` (`0` if unsupported).
    min_imported_host_pointer_alignment: u64,
    /// Cached `(last_sample_instant, used_mib, budget_mib)` for `VK_EXT_memory_budget`
    /// so HUD and VRAM eviction checks stay zero-overhead per frame.
    vram_budget_cache: parking_lot::Mutex<(std::time::Instant, u64, u64)>,
    /// Cached static `VkPhysicalDeviceMemoryProperties` queried once at device
    /// creation so per-slab host-memory imports and heap lookups avoid repeated
    /// driver queries.
    mem_props: vk::PhysicalDeviceMemoryProperties,
    /// Index of the primary (largest) `DEVICE_LOCAL` Vulkan memory heap.
    /// Tracking only the primary heap avoids double-counting small 256 MiB
    /// host-visible `PCIe` BAR apertures on discrete NVIDIA/AMD GPUs.
    primary_vram_heap_index: Option<usize>,
    /// Physical byte size of the primary `DEVICE_LOCAL` VRAM heap.
    primary_vram_bytes: u64,
    /// Bitmask of Vulkan memory type indices that are NOT `DEVICE_LOCAL`
    /// (e.g., NVIDIA's `memoryTypes[0]` GPU-accessible system RAM heap used as
    /// a zero-crash overflow fallback for `IMAGE_TILING_OPTIMAL` textures on
    /// 4 GiB discrete GPUs).
    non_device_local_type_mask: u32,
    /// Microseconds since `epoch_instant` of the last blocking OOM flush+wait,
    /// throttling repeated pipeline stalls when spilling overflow textures.
    last_oom_reclaim_us: std::sync::atomic::AtomicU64,
    /// Number of `GpuOnly` / sparse allocations spilled into non-`DEVICE_LOCAL`
    /// system memory after VRAM exhaustion.
    vram_spill_count: std::sync::atomic::AtomicU64,
    /// Cumulative bytes spilled into non-`DEVICE_LOCAL` system memory (diagnostics).
    vram_spill_bytes: std::sync::atomic::AtomicU64,
    /// Currently live bytes spilled into non-`DEVICE_LOCAL` system memory
    /// (decremented on `destroy_image_alloc` / `destroy_buffer_alloc`).
    vram_spill_live_bytes: std::sync::atomic::AtomicU64,
    /// Number of huge sampled-only textures proactively routed directly to
    /// system memory via Tier A (kept separate from `vram_spill_*` so
    /// `TextureCache` does not convert proactive routing into eviction debt).
    vram_routed_count: std::sync::atomic::AtomicU64,
    /// Currently live bytes of Tier-A proactively routed huge sampled-only
    /// textures (decremented on `destroy_image_alloc` / `destroy_buffer_alloc`).
    vram_routed_live_bytes: std::sync::atomic::AtomicU64,
    /// Tracks `(VkDeviceMemory, offset) -> byte size` for live Tier-A routed
    /// allocations so destruction decrements `vram_routed_live_bytes`.
    vram_routed_allocs: parking_lot::Mutex<std::collections::HashMap<(u64, u64), u64>>,
    /// Currently live `DEVICE_LOCAL` bytes consumed by sampled textures
    /// (`name == "texture"`), decremented on destruction when
    /// `Allocation::is_sampled_vram()` is set.
    vram_sampled_texture_bytes: std::sync::atomic::AtomicU64,
    /// Currently live bytes of raw `DEVICE_LOCAL` sparse image backing slabs
    /// allocated via [`Self::allocate_sparse_memory_resilient`].
    sparse_vram_live_bytes: std::sync::atomic::AtomicU64,
    /// Tracks raw `VkDeviceMemory` -> byte size for live `DEVICE_LOCAL` sparse
    /// slabs so [`Self::free_sparse_memory`] decrements `sparse_vram_live_bytes`.
    sparse_slab_sizes: parking_lot::Mutex<std::collections::HashMap<u64, u64>>,
    /// Foreground `gal-render` PSO compilations, which `compute_prewarm` yields to.
    foreground_compiles: Arc<ForegroundCompiles>,
    /// Hardware-counter query capabilities (precise occlusion, pipeline
    /// statistics, and transform-feedback-stream queries).
    counter_caps: CounterCapabilities,
    /// Optional pipeline-state device features that were enabled (gated on device
    /// support), so a draw may use the state requiring them.
    features: DeviceFeatures,
    /// Clamped physical-device sampler limits (`maxSamplerAnisotropy`, `maxSamplerLodBias`).
    max_sampler_anisotropy: f32,
    max_sampler_lod_bias: f32,
    /// Nanoseconds per GPU timestamp tick (`limits.timestamp_period`; `0.0` if unsupported).
    timestamp_period_ns: f32,
    /// Physical-device texel buffer, storage buffer, and memory-coherency limits.
    vk_api_version: u32,
    min_texel_buffer_offset_alignment: u64,
    max_texel_buffer_elements: u32,
    max_storage_buffer_range: u64,
    max_memory_allocation_count: u32,
    max_vertex_attrib_divisor: u32,
    max_vertex_input_binding_stride: u32,
    /// Minimum vertex input binding stride alignment required by
    /// `VK_KHR_portability_subset` (`1` on conformant Vulkan and Apple Silicon;
    /// `4` on non-Apple macOS Metal GPUs like AMD Polaris and Intel Macs).
    min_vb_stride_alignment: u32,
    /// Whether `VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN` is supported natively
    /// (`true` on conformant Vulkan; queried from
    /// `VkPhysicalDevicePortabilitySubsetFeaturesKHR::triangleFans` on
    /// `VK_KHR_portability_subset` devices such as `MoltenVK`).
    supports_triangle_fan: bool,
    /// Whether `VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT` is supported
    /// for creating uncompressed raw-texel views over compressed 2D block images.
    block_texel_view_compatible_supported: bool,
    max_tessellation_patch_size: u32,
    non_coherent_atom_size: u64,
    /// Global `UPDATE_AFTER_BIND` descriptor pool budget (`maxUpdateAfterBindDescriptorsInAllPools`).
    max_uab_descriptors_in_all_pools: u64,
    /// Hardware non-`UPDATE_AFTER_BIND` per-set/per-stage descriptor limits used
    /// to keep inline Set 0..3 layouts in standard persistent descriptor pools.
    non_uab_descriptor_limits: crate::pipeline_cache::NonUabDescriptorLimits,
    /// Native physical-device subgroup size (`VkPhysicalDeviceSubgroupProperties::subgroupSize`).
    subgroup_size: u32,
    /// Whether fragment shaders can use subgroup quad operations.
    fragment_quad_ops: bool,
    /// Whether compute and fragment shaders can use subgroup arithmetic.
    subgroup_arithmetic: bool,
    /// Required subgroup size pinned on compute pipelines via `VK_EXT_subgroup_size_control`
    /// (`Some(32)` to match Maxwell's 32-lane warp on variable-width GPUs like Intel Gen12+).
    compute_required_subgroup_size: Option<u32>,
    /// Maximum workgroup subgroups when `computeFullSubgroups` is supported alongside
    /// `compute_required_subgroup_size`, used lock-free by compute prewarmers.
    compute_full_subgroups_max_subgroups: Option<u32>,
    /// True when persistently-mapped `VulkanBuffer`s and staging chunks should
    /// allocate from `MemoryLocation::GpuToCpu` (`HOST_VISIBLE | HOST_COHERENT |
    /// HOST_CACHED`): always true on unified-LLC iGPUs, and true on discrete GPUs
    /// with a small non-ReBAR `PCIe` BAR (`<= 512 MiB`) or `<= 6 GiB` VRAM to
    /// avoid BAR OOM stalls, preserve physical VRAM for textures, and eliminate
    /// uncached write-combined (WC) CPU reads.
    prefer_cached_host_buffers: bool,
    /// True when GPU-heavy guest buffers belong in `DEVICE_LOCAL` memory the CPU
    /// does not map: discrete GPUs, where every access to host memory crosses
    /// `PCIe`. Unified memory is already local to both sides.
    guest_buffers_in_vram: bool,
    /// True on high-VRAM discrete GPUs with full Resizable BAR (`> 6 GiB` VRAM
    /// and a `DEVICE_LOCAL | HOST_VISIBLE` heap covering at least half of primary
    /// VRAM), allowing `BufferAccess::DEFAULT` VRAM buffers to be direct-mapped
    /// for zero-staging idle CPU writes while keeping `is_host_cached == false`.
    full_rebar_vram: bool,
    /// Whether this is an Intel GPU, whose drivers need a few workarounds.
    is_intel: bool,
    /// Bytes of guest buffers currently placed in VRAM.
    vram_buffer_bytes: std::sync::atomic::AtomicU64,
    /// Part of `vram_buffer_bytes` that the cached driver usage in
    /// `vram_budget_cache` does not include yet.
    vram_buffer_bytes_unseen: std::sync::atomic::AtomicU64,
    /// `DEVICE_LOCAL` allocation bytes (dedicated allocations, new shared
    /// blocks, sparse slabs) recorded since the last `vram_budget_cache` refresh.
    vram_alloc_bytes_unseen: std::sync::atomic::AtomicU64,
    /// Bumped by every draw or dispatch that may write through raw device
    /// addresses, which leaves no trace on the buffers it writes.
    bda_write_gen: std::sync::atomic::AtomicU64,
    /// Set once a sparse buffer exists, since two buffer handles can then name the
    /// same memory.
    has_sparse_buffers: std::sync::atomic::AtomicBool,
    /// Reusable objects for [`Self::read_retired_buffer`].
    buffer_readback: parking_lot::Mutex<Option<BufferReadback>>,
    /// Reusable staging buffer for image downloads, with its size.
    image_readback_staging:
        parking_lot::Mutex<Option<(vk::Buffer, crate::memory::Allocation, usize)>>,
    /// Lock-free cached GAL [`Format`] -> host-supported `VERTEX_BUFFER` `VkFormat`
    /// mapping (`i32::MIN` = uncached).
    vertex_format_cache: Box<[std::sync::atomic::AtomicI32; 256]>,
    /// Lock-free cache for `COLOR_ATTACHMENT_BLEND` optimal-tiling support on
    /// core `VkFormat` values `0..256` (`0` = uncached, `1` = false, `2` = true).
    format_blend_cache: Box<[std::sync::atomic::AtomicU8; 256]>,
    /// Monotonic generation bumped whenever an attachment `VkImageView` is
    /// unregistered or invalidated, allowing `VulkanPipeline` to skip per-draw
    /// `live_handles` / `rp_cache` lock acquisitions when render targets are unchanged.
    live_handles_gen: std::sync::atomic::AtomicU64,
    /// Monotonic frame/present counter incremented on swapchain present (or
    /// headless present flush) for frame-aged persistent descriptor cold sweeps.
    frame_number: std::sync::atomic::AtomicU32,
    /// Set once [`Self::submit_present_pass`] runs so [`Self::flush`] does not
    /// double-count frames on swapchain paths that flush before acquire.
    has_seen_present_pass: std::sync::atomic::AtomicBool,
    /// Monotonic generation bumped whenever cached graphics pipelines are evicted
    /// from `pso_cache`, allowing `VulkanPipeline` to reuse its last bound
    /// `VkPipeline` without re-hashing or locking `pso_cache` on consecutive draws.
    pso_evict_gen: std::sync::atomic::AtomicU64,
    /// Coalesced invalidation epoch bumped whenever any slow graphics-draw
    /// invalidation generation (`live_handles_gen`, `pso_evict_gen`,
    /// `buf_delete_gen_atomic`, or `lto_swap_gen`) advances, so the hot
    /// `try_execute_draw_fast` gate checks one atomic instead of four.
    draw_inval_epoch: std::sync::atomic::AtomicU64,
    /// Intersection of physical-device color, depth, and stencil sample counts.
    supported_sample_counts: vk::SampleCountFlags,
    /// Toggle for async/GPL fast-link pipeline compilation (configurable per game).
    async_pipeline_compile: std::sync::atomic::AtomicBool,
    /// Optional async skip-draw toggle: skip drawing for 1 frame
    /// while a brand-new GPL shader library compiles off the GPU thread.
    skip_draw_while_compiling: std::sync::atomic::AtomicBool,
    /// Number of background pipeline/LTO compile jobs currently running.
    compiling_pipelines: Arc<std::sync::atomic::AtomicU64>,
    /// Number of synchronous foreground `vkCreate*Pipelines` (or blocking
    /// compute-prewarm claim) calls currently active.
    sync_compiling_pipelines: std::sync::atomic::AtomicU64,
    /// Number of pipelines created via `VK_EXT_graphics_pipeline_library` fast-link.
    gpl_fast_links: std::sync::atomic::AtomicU64,
    /// Bounded worker pool for async shader & GPL LTO tasks (joined first in `Drop`).
    worker_pool: Option<BackgroundWorkerPool>,
    /// Dedicated normal-priority single-thread worker for parallel synchronous
    /// GPL pre-rasterization + fragment shader compilation (zero LTO backlog).
    sync_gpl_worker: Option<BackgroundWorkerPool>,
    /// Vulkan instance.
    instance: Instance,
    /// The Vulkan loader entry (kept alive for the instance's lifetime).
    entry: Entry,
}

/// VRAM that unhinted guest buffers must leave free, so textures and render targets
/// never run out because of them.
const VRAM_BUFFER_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;

/// Smaller VRAM reserve kept for buffers explicitly requesting
/// `BufferAccess::DEVICE_MEMORY` (such as GPU-private mesh scratch buffers), so they
/// still land in VRAM even when textures have consumed most of a 4 GiB card.
const VRAM_DEVICE_MEMORY_HEADROOM_BYTES: u64 = 256 * 1024 * 1024;

/// How long teardown waits for prewarm pipelines that are being compiled, so that the last
/// save has them.
const PREWARM_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(8);

/// Largest staging buffer kept between [`VulkanDevice::read_retired_buffer`] calls, and
/// between image downloads.
const MAX_RETAINED_READBACK_BYTES: usize = 4 * 1024 * 1024;

/// Command buffer, fence, and staging memory for copying device-local buffers
/// back to the CPU outside the batched command recorder.
struct BufferReadback {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// Mapped staging buffer and its size.
    staging: Option<(vk::Buffer, crate::memory::Allocation, usize)>,
}

impl BufferReadback {
    fn new(device: &Device, queue_family_index: u32) -> Result<Self, VulkanError> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        // SAFETY: valid create info; destroyed in `VulkanDevice::drop`.
        let pool = unsafe { device.create_command_pool(&pool_info, None) }?;
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `pool` was just created on this device.
        let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }.map(|cmds| cmds[0]);
        // SAFETY: valid create info; destroyed in `VulkanDevice::drop`.
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) };
        match (cmd, fence) {
            (Ok(cmd), Ok(fence)) => Ok(Self {
                pool,
                cmd,
                fence,
                staging: None,
            }),
            (cmd, fence) => {
                // SAFETY: neither object has been used.
                unsafe {
                    if let Ok(fence) = fence {
                        device.destroy_fence(fence, None);
                    }
                    device.destroy_command_pool(pool, None);
                }
                let err = cmd.err().or_else(|| fence.err());
                Err(VulkanError::Vk(
                    err.unwrap_or(vk::Result::ERROR_INITIALIZATION_FAILED),
                ))
            }
        }
    }
}

/// Pick the `(family index, queue index)` of a queue for buffer readbacks other than
/// queue 0 of the family `graphics`: one of a family for nothing but transfers, else a
/// second queue of `graphics`.
fn select_transfer_queue(
    families: &[vk::QueueFamilyProperties],
    graphics: u32,
) -> Option<(u32, u32)> {
    // Video and optical flow engines can also copy, but slowly.
    let other_engines = vk::QueueFlags::GRAPHICS
        | vk::QueueFlags::COMPUTE
        | vk::QueueFlags::VIDEO_DECODE_KHR
        | vk::QueueFlags::VIDEO_ENCODE_KHR
        | vk::QueueFlags::OPTICAL_FLOW_NV;
    let dedicated = families.iter().position(|family| {
        family.queue_count > 0
            && family.queue_flags.contains(vk::QueueFlags::TRANSFER)
            && !family.queue_flags.intersects(other_engines)
    });
    if let Some(family) = dedicated.and_then(|family| u32::try_from(family).ok()) {
        return Some((family, 0));
    }
    families
        .get(graphics as usize)
        .is_some_and(|family| family.queue_count >= 2)
        .then_some((graphics, 1))
}

bitflags::bitflags! {
    /// Per-feature subset of `VK_EXT_extended_dynamic_state3` enabled on this device.
    ///
    /// Intel Gen12 Win11 and NVIDIA Turing Linux expose different subsets of the
    /// 30 EDS3 feature bits, so every EDS3 state must be gated individually.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct Eds3Features: u32 {
        /// `extendedDynamicState3PolygonMode`.
        const POLYGON_MODE = 1 << 0;
        /// `extendedDynamicState3DepthClampEnable`.
        const DEPTH_CLAMP_ENABLE = 1 << 1;
        /// `extendedDynamicState3DepthClipNegativeOneToOne` (also requires `VK_EXT_depth_clip_control`).
        const DEPTH_CLIP_NEGATIVE_ONE_TO_ONE = 1 << 2;
        /// `extendedDynamicState3LogicOpEnable`.
        const LOGIC_OP_ENABLE = 1 << 3;
        /// `extendedDynamicState3ColorBlendEnable`.
        const COLOR_BLEND_ENABLE = 1 << 4;
        /// `extendedDynamicState3ColorBlendEquation`.
        const COLOR_BLEND_EQUATION = 1 << 5;
        /// `extendedDynamicState3ColorWriteMask`.
        const COLOR_WRITE_MASK = 1 << 6;
        /// `extendedDynamicState3AlphaToCoverageEnable`.
        const ALPHA_TO_COVERAGE_ENABLE = 1 << 7;
        /// `extendedDynamicState3AlphaToOneEnable` (also requires core `alphaToOne`).
        const ALPHA_TO_ONE_ENABLE = 1 << 8;
    }
}

impl Default for Eds3Features {
    fn default() -> Self {
        Self::empty()
    }
}

/// Bundled dynamic-state & core raster/blend capabilities queried from
/// [`VulkanDevice`] for pipeline key canonicalization and draw-time emission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct DynamicStateCaps {
    /// `VK_EXT_extended_dynamic_state` (EDS1).
    pub(crate) eds1: bool,
    /// `VK_EXT_extended_dynamic_state2` (EDS2 base).
    pub(crate) eds2: bool,
    /// EDS2 `extendedDynamicState2LogicOp`.
    pub(crate) eds2_logic_op: bool,
    /// EDS2 `extendedDynamicState2PatchControlPoints`.
    pub(crate) eds2_patch_control_points: bool,
    /// `VK_EXT_vertex_input_dynamic_state` (VIDS).
    pub(crate) vids: bool,
    /// EDS3 `dynamicPrimitiveTopologyUnrestricted` property.
    pub(crate) dynamic_topology_unrestricted: bool,
    /// Per-feature subset of `VK_EXT_extended_dynamic_state3`.
    pub(crate) eds3: Eds3Features,
    /// Core `wideLines` feature.
    pub(crate) wide_lines: bool,
    /// Core `depthClamp` feature.
    pub(crate) depth_clamp: bool,
    /// `VK_EXT_depth_clip_control` feature.
    pub(crate) depth_clip_control: bool,
    /// Core `logicOp` feature.
    pub(crate) logic_op: bool,
    /// Core `alphaToOne` feature.
    pub(crate) alpha_to_one: bool,
    /// Core `independentBlend` feature.
    pub(crate) independent_blend: bool,
    /// Core `dualSrcBlend` feature.
    pub(crate) dual_src_blend: bool,
}

bitflags::bitflags! {
    /// Optional device features the render core enables when the device supports
    /// them, gating the per-draw pipeline state that needs them.
    #[derive(Clone, Copy)]
    struct DeviceFeatures: u64 {
        /// `depthClamp` — a pipeline may set `depthClampEnable` (`set_depth_clamp`).
        const DEPTH_CLAMP = 1 << 0;
        /// `logicOp` — a pipeline may set `logicOpEnable`/`logicOp` (`set_logic_op_state`).
        const LOGIC_OP = 1 << 1;
        /// `fillModeNonSolid` — a pipeline may select a `LINE`/`POINT` polygon mode
        /// (`set_polygon_mode`).
        const FILL_MODE_NON_SOLID = 1 << 2;
        /// `wideLines` — a pipeline may set a line width greater than 1
        /// (`set_line_parameters`).
        const WIDE_LINES = 1 << 3;
        /// `VK_EXT_depth_clip_control` — a pipeline may select the `[-1, 1]` clip
        /// depth range via `PipelineViewportDepthClipControlCreateInfoEXT`
        /// (`set_depth_mode`).
        const DEPTH_CLIP_CONTROL = 1 << 4;
        /// `samplerAnisotropy` — a sampler may set `anisotropyEnable` with a
        /// `maxAnisotropy` greater than 1.
        const SAMPLER_ANISOTROPY = 1 << 5;
        /// `independentBlend` — per-attachment blend states in MRT rendering.
        const INDEPENDENT_BLEND = 1 << 6;
        /// `VK_KHR_index_type_uint8` / `VK_EXT_index_type_uint8` — 8-bit unsigned index buffers (`UINT8_KHR`).
        const INDEX_TYPE_UINT8 = 1 << 7;
        /// Vulkan 1.2 `drawIndirectCount` (`vkCmdDrawIndirectCount` / `Indexed`).
        const DRAW_INDIRECT_COUNT = 1 << 8;
        /// Vulkan 1.2 `shaderSampledImageArrayNonUniformIndexing` +
        /// `shaderStorageImageArrayNonUniformIndexing`.
        const SHADER_NON_UNIFORM_INDEXING = 1 << 9;
        /// Vulkan 1.2 `samplerMirrorClampToEdge`.
        const SAMPLER_MIRROR_CLAMP_TO_EDGE = 1 << 10;
        /// Vulkan 1.2 `descriptorIndexing` + sampled/storage image `UpdateAfterBind`.
        const DESCRIPTOR_UPDATE_AFTER_BIND = 1 << 11;
        /// Vulkan 1.2 `descriptorBindingPartiallyBound`.
        const DESCRIPTOR_PARTIALLY_BOUND = 1 << 12;
        /// `VK_EXT_custom_border_color` (`customBorderColors` + `customBorderColorWithoutFormat`).
        const CUSTOM_BORDER_COLOR = 1 << 13;
        /// `VK_EXT_primitive_topology_list_restart` (`primitiveTopologyListRestart`).
        const PRIMITIVE_TOPOLOGY_LIST_RESTART = 1 << 14;
        /// `VK_EXT_primitive_topology_list_restart` (`primitiveTopologyPatchListRestart`).
        const PRIMITIVE_TOPOLOGY_PATCH_LIST_RESTART = 1 << 15;
        /// `alphaToOne` — a pipeline may set `alphaToOneEnable` (`set_multisample_state`).
        const ALPHA_TO_ONE = 1 << 16;
        /// Vulkan 1.2 `shaderOutputLayer` (vertex/tessellation `gl_Layer` output).
        const SHADER_OUTPUT_LAYER = 1 << 17;
        /// Vulkan 1.2 `shaderOutputViewportIndex` (vertex/tessellation `gl_ViewportIndex`).
        const SHADER_OUTPUT_VIEWPORT_INDEX = 1 << 18;
        /// `VK_EXT_shader_stencil_export` (fragment `gl_FragStencilRefARB` output).
        const SHADER_STENCIL_EXPORT = 1 << 19;
        /// `VK_EXT_graphics_pipeline_library` + `VK_KHR_pipeline_library`.
        const GRAPHICS_PIPELINE_LIBRARY = 1 << 20;
        /// Driver guarantees fast linking for GPL libraries (`graphicsPipelineLibraryFastLinking`).
        const GPL_FAST_LINKING = 1 << 21;
        /// `VK_EXT_extended_dynamic_state` (EDS1).
        const EXTENDED_DYNAMIC_STATE = 1 << 22;
        /// `VK_EXT_extended_dynamic_state2` (EDS2).
        const EXTENDED_DYNAMIC_STATE2 = 1 << 23;
        /// `VK_EXT_memory_budget` (real-time per-heap VRAM usage & budget).
        const MEMORY_BUDGET = 1 << 24;
        /// `VK_EXT_4444_formats` (`formatA4B4G4R4`).
        const FORMAT_A4B4G4R4 = 1 << 25;
        /// `VK_EXT_vertex_attribute_divisor` (`vertexAttributeInstanceRateDivisor`).
        const VERTEX_ATTRIBUTE_DIVISOR = 1 << 26;
        /// `VK_EXT_vertex_attribute_divisor` (`vertexAttributeInstanceRateZeroDivisor`).
        const VERTEX_ATTRIBUTE_ZERO_DIVISOR = 1 << 27;
        /// Core `depthBounds` test (`depthBoundsTestEnable`).
        const DEPTH_BOUNDS = 1 << 28;
        /// Vulkan 1.2 `samplerFilterMinmax` (Min/Max reduction filter).
        const SAMPLER_FILTER_MINMAX = 1 << 29;
        /// `VK_EXT_line_rasterization` (`smoothLines`).
        const LINE_SMOOTH = 1 << 30;
        /// `VK_EXT_provoking_vertex` (`provokingVertexLast`).
        const PROVOKING_VERTEX_LAST = 1 << 31;
        /// Vulkan 1.2 `shaderFloat16` (native 16-bit floating-point arithmetic in SPIR-V).
        const SHADER_FLOAT16 = 1 << 32;
        /// Vulkan 1.2 `bufferDeviceAddress` (64-bit GPU device pointers / `PhysicalStorageBuffer`).
        const BUFFER_DEVICE_ADDRESS = 1 << 33;
        /// Native `vkQueueBindSparse` sparse buffers with <= 64 KiB page granularity.
        const SPARSE_BUFFER = 1 << 34;
        /// Native `vkQueueBindSparse` 2D sparse virtual images (`sparseResidencyImage2D`).
        const SPARSE_IMAGE_2D = 1 << 35;
        /// Vulkan 1.2 `descriptorBindingVariableDescriptorCount` + `runtimeDescriptorArray`.
        const DESCRIPTOR_VARIABLE_COUNT = 1 << 36;
        /// Core `dualSrcBlend` (dual-source color/alpha blending for subpixel text & UI).
        const DUAL_SRC_BLEND = 1 << 37;
        /// Core `shaderStorageImageWriteWithoutFormat` (formatless compute `imageStore`).
        const SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT = 1 << 38;
        /// `VK_NV_viewport_array2` (`gl_ViewportMaskNV` output when `multiViewport` is enabled).
        const VIEWPORT_ARRAY2 = 1 << 39;
        /// Vulkan 1.3 core or `VK_KHR_format_feature_flags2` (`VkFormatProperties3`).
        const FORMAT_FEATURE_FLAGS2 = 1 << 40;
        /// `VK_EXT_vertex_input_dynamic_state` (`vertexInputDynamicState`).
        const VERTEX_INPUT_DYNAMIC_STATE = 1 << 41;
        /// `VK_EXT_extended_dynamic_state2` (`extendedDynamicState2LogicOp`).
        const EDS2_LOGIC_OP = 1 << 42;
        /// `VK_EXT_extended_dynamic_state2` (`extendedDynamicState2PatchControlPoints`).
        const EDS2_PATCH_CONTROL_POINTS = 1 << 43;
        /// `VK_EXT_extended_dynamic_state3` property `dynamicPrimitiveTopologyUnrestricted`.
        const DYNAMIC_PRIMITIVE_TOPOLOGY_UNRESTRICTED = 1 << 44;
        /// Vulkan 1.3 core `dynamicRendering` or `VK_KHR_dynamic_rendering`.
        const DYNAMIC_RENDERING = 1 << 45;
        /// `VK_EXT_dynamic_rendering_unused_attachments`.
        const DYNAMIC_RENDERING_UNUSED_ATTACHMENTS = 1 << 46;
        /// Vulkan 1.3 core `synchronization2`.
        const SYNCHRONIZATION2 = 1 << 47;
        /// Vulkan 1.3 core `shaderDemoteToHelperInvocation` or
        /// `VK_EXT_shader_demote_to_helper_invocation`.
        const SHADER_DEMOTE_TO_HELPER_INVOCATION = 1 << 48;
        /// Vulkan 1.2 core or `VK_KHR_image_format_list` (`VkImageFormatListCreateInfo`).
        const IMAGE_FORMAT_LIST = 1 << 49;
        /// Core `shaderStorageImageMultisample` (multisampled `VK_IMAGE_USAGE_STORAGE_BIT`).
        const SHADER_STORAGE_IMAGE_MULTISAMPLE = 1 << 50;
    }
}

impl DeviceFeatures {
    /// Read which optional features were enabled: the core `features` struct (the
    /// truth of what was turned on at device creation) plus extension features.
    #[allow(clippy::fn_params_excessive_bools, clippy::too_many_arguments)]
    fn from_enabled(
        features: &vk::PhysicalDeviceFeatures,
        depth_clip_control: bool,
        index_type_uint8: bool,
        draw_indirect_count: bool,
        shader_non_uniform_indexing: bool,
        sampler_mirror_clamp_to_edge: bool,
        descriptor_update_after_bind: bool,
        descriptor_partially_bound: bool,
        custom_border_color: bool,
        primitive_topology_list_restart: bool,
        primitive_topology_patch_list_restart: bool,
        shader_output_layer: bool,
        shader_output_viewport_index: bool,
        shader_stencil_export: bool,
        viewport_array2: bool,
        graphics_pipeline_library: bool,
        gpl_fast_linking: bool,
        extended_dynamic_state: bool,
        extended_dynamic_state2: bool,
        memory_budget: bool,
        format_a4b4g4r4: bool,
        vertex_attribute_divisor: bool,
        vertex_attribute_zero_divisor: bool,
        sampler_filter_minmax: bool,
        line_smooth: bool,
        provoking_vertex_last: bool,
        shader_float16: bool,
        buffer_device_address: bool,
        sparse_buffer: bool,
        sparse_image_2d: bool,
        descriptor_variable_count: bool,
        format_feature_flags2: bool,
        vertex_input_dynamic_state: bool,
        eds2_logic_op: bool,
        eds2_patch_control_points: bool,
        dynamic_topology_unrestricted: bool,
        dynamic_rendering: bool,
        dynamic_rendering_unused_attachments: bool,
        synchronization2: bool,
        shader_demote_to_helper_invocation: bool,
        image_format_list: bool,
    ) -> Self {
        let mut set = Self::empty();
        set.set(Self::DEPTH_CLAMP, features.depth_clamp != 0);
        set.set(Self::LOGIC_OP, features.logic_op != 0);
        set.set(Self::ALPHA_TO_ONE, features.alpha_to_one != 0);
        set.set(Self::FILL_MODE_NON_SOLID, features.fill_mode_non_solid != 0);
        set.set(Self::WIDE_LINES, features.wide_lines != 0);
        set.set(Self::DEPTH_CLIP_CONTROL, depth_clip_control);
        set.set(Self::SAMPLER_ANISOTROPY, features.sampler_anisotropy != 0);
        set.set(Self::INDEPENDENT_BLEND, features.independent_blend != 0);
        set.set(Self::DUAL_SRC_BLEND, features.dual_src_blend != 0);
        set.set(
            Self::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
            features.shader_storage_image_write_without_format != 0,
        );
        set.set(
            Self::SHADER_STORAGE_IMAGE_MULTISAMPLE,
            features.shader_storage_image_multisample != 0,
        );
        set.set(Self::INDEX_TYPE_UINT8, index_type_uint8);
        set.set(Self::DRAW_INDIRECT_COUNT, draw_indirect_count);
        set.set(
            Self::SHADER_NON_UNIFORM_INDEXING,
            shader_non_uniform_indexing,
        );
        set.set(
            Self::SAMPLER_MIRROR_CLAMP_TO_EDGE,
            sampler_mirror_clamp_to_edge,
        );
        set.set(
            Self::DESCRIPTOR_UPDATE_AFTER_BIND,
            descriptor_update_after_bind,
        );
        set.set(Self::DESCRIPTOR_PARTIALLY_BOUND, descriptor_partially_bound);
        set.set(Self::CUSTOM_BORDER_COLOR, custom_border_color);
        set.set(
            Self::PRIMITIVE_TOPOLOGY_LIST_RESTART,
            primitive_topology_list_restart,
        );
        set.set(
            Self::PRIMITIVE_TOPOLOGY_PATCH_LIST_RESTART,
            primitive_topology_patch_list_restart,
        );
        set.set(Self::SHADER_OUTPUT_LAYER, shader_output_layer);
        set.set(
            Self::SHADER_OUTPUT_VIEWPORT_INDEX,
            shader_output_viewport_index,
        );
        set.set(Self::SHADER_STENCIL_EXPORT, shader_stencil_export);
        set.set(Self::VIEWPORT_ARRAY2, viewport_array2);
        set.set(Self::GRAPHICS_PIPELINE_LIBRARY, graphics_pipeline_library);
        set.set(Self::GPL_FAST_LINKING, gpl_fast_linking);
        set.set(Self::EXTENDED_DYNAMIC_STATE, extended_dynamic_state);
        set.set(Self::EXTENDED_DYNAMIC_STATE2, extended_dynamic_state2);
        set.set(Self::MEMORY_BUDGET, memory_budget);
        set.set(Self::FORMAT_A4B4G4R4, format_a4b4g4r4);
        set.set(Self::VERTEX_ATTRIBUTE_DIVISOR, vertex_attribute_divisor);
        set.set(
            Self::VERTEX_ATTRIBUTE_ZERO_DIVISOR,
            vertex_attribute_zero_divisor,
        );
        set.set(Self::DEPTH_BOUNDS, features.depth_bounds != 0);
        set.set(Self::SAMPLER_FILTER_MINMAX, sampler_filter_minmax);
        set.set(Self::LINE_SMOOTH, line_smooth);
        set.set(Self::PROVOKING_VERTEX_LAST, provoking_vertex_last);
        set.set(Self::SHADER_FLOAT16, shader_float16);
        set.set(Self::BUFFER_DEVICE_ADDRESS, buffer_device_address);
        set.set(Self::SPARSE_BUFFER, sparse_buffer);
        set.set(Self::SPARSE_IMAGE_2D, sparse_image_2d);
        set.set(Self::DESCRIPTOR_VARIABLE_COUNT, descriptor_variable_count);
        set.set(Self::FORMAT_FEATURE_FLAGS2, format_feature_flags2);
        set.set(Self::VERTEX_INPUT_DYNAMIC_STATE, vertex_input_dynamic_state);
        set.set(Self::EDS2_LOGIC_OP, eds2_logic_op);
        set.set(Self::EDS2_PATCH_CONTROL_POINTS, eds2_patch_control_points);
        set.set(
            Self::DYNAMIC_PRIMITIVE_TOPOLOGY_UNRESTRICTED,
            dynamic_topology_unrestricted,
        );
        set.set(Self::DYNAMIC_RENDERING, dynamic_rendering);
        set.set(
            Self::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS,
            dynamic_rendering_unused_attachments,
        );
        set.set(Self::SYNCHRONIZATION2, synchronization2);
        set.set(
            Self::SHADER_DEMOTE_TO_HELPER_INVOCATION,
            shader_demote_to_helper_invocation,
        );
        set.set(Self::IMAGE_FORMAT_LIST, image_format_list);
        set
    }
}

/// The device's hardware-counter query capabilities, gated on device support.
struct CounterCapabilities {
    /// `pipelineStatisticsQuery` enabled (the `PrimitivesGenerated` counter).
    pipeline_statistics: bool,
    /// `occlusionQueryPrecise` enabled (exact occlusion sample counts).
    occlusion_precise: bool,
    /// `transformFeedbackQueries` supported (the `TransformFeedbackPrimitivesWritten`
    /// counter -- a transform-feedback-stream indexed query).
    transform_feedback_queries: bool,
}

impl VulkanDevice {
    /// Bring up a Vulkan context, selecting the best available device
    /// (preferring a discrete GPU).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if the loader is missing, instance/device
    /// creation fails, or no device exposes a graphics+compute queue.
    pub fn new() -> Result<Self, VulkanError> {
        Self::create(false, checkpoints_requested())
    }

    /// Bring up a Vulkan context, preferring a device whose graphics queue can
    /// present to a headless surface (so the swapchain present path is usable),
    /// falling back to the default selection otherwise.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn new_present_capable() -> Result<Self, VulkanError> {
        Self::create(true, checkpoints_requested())
    }

    fn load_vulkan_entry() -> Result<Entry, VulkanError> {
        // SAFETY: `Entry::load` dynamically loads the system Vulkan loader.
        match unsafe { Entry::load() } {
            Ok(entry) => Ok(entry),
            Err(first_err) => {
                #[cfg(target_os = "macos")]
                {
                    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
                    if let Ok(exe) = std::env::current_exe()
                        && let Some(dir) = exe.parent()
                    {
                        candidates.push(dir.join("libvulkan.1.dylib"));
                        candidates.push(dir.join("libvulkan.dylib"));
                        candidates.push(dir.join("libMoltenVK.dylib"));
                        candidates.push(dir.join("../Frameworks/libvulkan.1.dylib"));
                        candidates.push(dir.join("../Frameworks/libMoltenVK.dylib"));
                    }
                    for path in [
                        "/opt/homebrew/lib/libvulkan.1.dylib",
                        "/opt/homebrew/lib/libvulkan.dylib",
                        "/usr/local/lib/libvulkan.1.dylib",
                        "/usr/local/lib/libvulkan.dylib",
                        "/opt/homebrew/lib/libMoltenVK.dylib",
                        "/usr/local/lib/libMoltenVK.dylib",
                    ] {
                        candidates.push(std::path::PathBuf::from(path));
                    }
                    for path in candidates {
                        // SAFETY: `path` is a known Vulkan loader or MoltenVK dylib path.
                        if path.is_file()
                            && let Ok(entry) = unsafe { Entry::load_from(&path) }
                        {
                            tracing::info!(
                                path = %path.display(),
                                "loaded Vulkan loader via macOS fallback path"
                            );
                            return Ok(entry);
                        }
                    }
                }
                Err(VulkanError::Loader(first_err.to_string()))
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn create(prefer_present: bool, want_checkpoints: bool) -> Result<Self, VulkanError> {
        #[cfg(target_os = "macos")]
        {
            static MVK_ARG_BUFFERS_INIT: std::sync::Once = std::sync::Once::new();
            MVK_ARG_BUFFERS_INIT.call_once(|| {
                if std::env::var_os("MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS").is_none() {
                    // SAFETY: runs once before `Entry::load()` initializes MoltenVK so it picks up
                    // Metal Argument Buffers by default unless overridden by the user. Argument
                    // buffers collapse descriptor bindings and prevent non-Apple Metal GPUs (e.g.
                    // AMD Polaris) from colliding on raw `[[buffer(k)]]` slots with auxiliary
                    // SPIRV-Cross buffers such as `spvEmulatedReversedDepthViewportMask`.
                    unsafe {
                        std::env::set_var("MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS", "1");
                    }
                }
                if std::env::var_os("VK_DRIVER_FILES").is_none()
                    && std::env::var_os("VK_ICD_FILENAMES").is_none()
                {
                    for icd in [
                        "/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json",
                        "/usr/local/etc/vulkan/icd.d/MoltenVK_icd.json",
                        "/opt/homebrew/share/vulkan/icd.d/MoltenVK_icd.json",
                        "/usr/local/share/vulkan/icd.d/MoltenVK_icd.json",
                    ] {
                        if std::path::Path::new(icd).is_file() {
                            // SAFETY: runs once before `Entry::load()` initializes the Vulkan loader.
                            unsafe {
                                std::env::set_var("VK_DRIVER_FILES", icd);
                            }
                            break;
                        }
                    }
                }
            });
        }

        // SAFETY: `Entry::load` dynamically loads the system Vulkan loader; it is
        // unsafe only because it runs the loader's initialization. We hold the
        // returned `Entry` for the whole context lifetime.
        let entry = Self::load_vulkan_entry()?;

        // Probe loader instance API version and request Vulkan 1.3 when
        // supported (unlocking core `VkFormatProperties3` / `STORAGE_READ_WITHOUT_FORMAT`
        // queries on Intel Iris Xe Win11); otherwise stay on Vulkan 1.2 +
        // `VK_KHR_format_feature_flags2` when advertised.
        // SAFETY: freshly-loaded entry.
        let loader_api_version = unsafe { entry.try_enumerate_instance_version() }
            .ok()
            .flatten()
            .unwrap_or(vk::API_VERSION_1_0);
        let instance_api_version = if loader_api_version >= vk::API_VERSION_1_3 {
            vk::API_VERSION_1_3
        } else {
            vk::API_VERSION_1_2
        };
        let app_info = vk::ApplicationInfo::default()
            .api_version(instance_api_version)
            .application_name(c"SwitchEmu")
            .engine_name(c"SwitchEmu");

        // Enable `VK_KHR_surface`, `VK_EXT_headless_surface` (CI/headless), and
        // any supported OS window-system surface extensions so the same device
        // can present to either a live winit window or a headless surface.
        // SAFETY: a freshly-loaded entry; the returned list is owned here.
        let instance_exts =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let surface_supported = has_extension(&instance_exts, ash::khr::surface::NAME);
        let headless_supported =
            surface_supported && has_extension(&instance_exts, ash::ext::headless_surface::NAME);
        let mut instance_ext_ptrs: Vec<*const c_char> = Vec::new();
        if surface_supported {
            instance_ext_ptrs.push(ash::khr::surface::NAME.as_ptr());
            if headless_supported {
                instance_ext_ptrs.push(ash::ext::headless_surface::NAME.as_ptr());
            }
            #[cfg(all(unix, not(target_os = "macos")))]
            {
                for ext in [
                    ash::khr::xlib_surface::NAME,
                    ash::khr::xcb_surface::NAME,
                    ash::khr::wayland_surface::NAME,
                ] {
                    if has_extension(&instance_exts, ext) {
                        instance_ext_ptrs.push(ext.as_ptr());
                    }
                }
            }
            #[cfg(target_os = "windows")]
            {
                if has_extension(&instance_exts, ash::khr::win32_surface::NAME) {
                    instance_ext_ptrs.push(ash::khr::win32_surface::NAME.as_ptr());
                }
            }
            #[cfg(target_os = "macos")]
            {
                if has_extension(&instance_exts, ash::ext::metal_surface::NAME) {
                    instance_ext_ptrs.push(ash::ext::metal_surface::NAME.as_ptr());
                }
            }
        }
        let portability_enum = has_extension(&instance_exts, c"VK_KHR_portability_enumeration");
        if portability_enum {
            instance_ext_ptrs.push(c"VK_KHR_portability_enumeration".as_ptr());
        }
        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&instance_ext_ptrs);
        if portability_enum {
            instance_info = instance_info.flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }

        // SAFETY: `instance_info` is valid and outlives the call; we own and
        // later destroy the returned instance.
        let instance = unsafe { entry.create_instance(&instance_info, None) }?;

        // Probe headless surface support against a throwaway headless surface.
        // On Linux NVIDIA proprietary drivers, the Vulkan loader/layers may
        // advertise `VK_EXT_headless_surface` at the instance level even when
        // the selected physical device's graphics queue cannot present to it;
        // probing `get_physical_device_surface_support` ensures headless
        // presentation uses the direct download/flush fallback instead of
        // failing every frame with `SwapchainUnsupported`.
        let surface_fn =
            headless_supported.then(|| ash::khr::surface::Instance::new(&entry, &instance));
        let probe_surface = surface_fn.as_ref().and_then(|_| {
            let headless = ash::ext::headless_surface::Instance::new(&entry, &instance);
            // SAFETY: valid (empty) create info; destroyed just below.
            unsafe {
                headless.create_headless_surface(&vk::HeadlessSurfaceCreateInfoEXT::default(), None)
            }
            .ok()
        });
        let headless_probe = surface_fn.as_ref().zip(probe_surface);
        let present_probe = if prefer_present { headless_probe } else { None };

        let selection = Self::select_device(&instance, present_probe);

        let headless_surface_supported = match (&selection, headless_probe) {
            (Ok((pdevice, qfi, _)), Some((sf, surface))) => {
                // SAFETY: `pdevice`/`surface` belong to this instance.
                let supported =
                    unsafe { sf.get_physical_device_surface_support(*pdevice, *qfi, surface) }
                        .unwrap_or(false);
                supported
                    && unsafe { sf.get_physical_device_surface_formats(*pdevice, surface) }
                        .is_ok_and(|fmts| !fmts.is_empty())
            }
            _ => false,
        };

        // Destroy the throwaway probe surface (the swapchain makes its own).
        if let Some((sf, surface)) = headless_probe {
            // SAFETY: `surface` was created above; no swapchain references it.
            unsafe { sf.destroy_surface(surface, None) };
        }

        let (physical_device, queue_family_index, device_name) = match selection {
            Ok(selection) => selection,
            Err(e) => {
                // SAFETY: the instance was created above and not yet used to
                // create a device.
                unsafe { instance.destroy_instance(None) };
                return Err(e);
            }
        };

        // Check physical device API version to decide whether core Vulkan 1.3
        // `VkFormatProperties3` is available or `VK_KHR_format_feature_flags2`
        // should be enabled as a device extension.
        // SAFETY: `physical_device` came from `instance`.
        let phys_api_version = unsafe {
            instance
                .get_physical_device_properties(physical_device)
                .api_version
        };
        let vk_api_version = instance_api_version.min(phys_api_version);
        let device_api_1_3 =
            instance_api_version >= vk::API_VERSION_1_3 && phys_api_version >= vk::API_VERSION_1_3;

        // Optional device extensions enabled when supported (gated so devices
        // lacking them still create): swapchain (present path), transform feedback,
        // depth-clip control (the `[-1, 1]` clip depth range for `set_depth_mode`),
        // uint8 index buffers (`VK_EXT_index_type_uint8`), and robustness2
        // (`VK_EXT_robustness2` for out-of-bounds buffer/image access safety).
        let exts = Self::select_device_extensions(
            &instance,
            physical_device,
            surface_supported,
            device_api_1_3,
            phys_api_version >= vk::API_VERSION_1_2,
            want_checkpoints,
        );
        let format_feature_flags2_supported = device_api_1_3 || exts.format_feature_flags2;
        let swapchain_supported = exts.swapchain;
        let tf_supported = exts.transform_feedback;
        let depth_clip_supported = exts.depth_clip_control;
        let uint8_idx_ext = exts.uint8_index;
        let robustness2_supported = exts.robustness2;
        let custom_border_ext = exts.custom_border_color;
        let list_restart_ext = exts.primitive_topology_list_restart;
        let subgroup_size_control_ext = exts.subgroup_size_control;
        let shader_stencil_export_ext = exts.shader_stencil_export;
        let viewport_array2_ext = exts.viewport_array2;
        let gpl_ext = exts.graphics_pipeline_library;
        let eds1_ext = exts.extended_dynamic_state;
        let eds2_ext = exts.extended_dynamic_state2;
        let eds3_ext = exts.extended_dynamic_state3;
        let vids_ext = exts.vertex_input_dynamic_state;
        let dynamic_rendering_khr_ext = exts.dynamic_rendering_khr;
        let dyn_rendering_unused_ext = exts.dynamic_rendering_unused_attachments;
        let memory_budget_ext = exts.memory_budget;
        let push_descriptor_ext = exts.push_descriptor;
        let formats_4444_ext = exts.formats_4444;
        let vtx_divisor_ext = exts.vertex_attribute_divisor;
        let provoking_vertex_ext = exts.provoking_vertex;
        let line_rast_ext = exts.line_rasterization;
        let cond_render_ext = exts.conditional_rendering;
        let external_memory_host_ext = exts.external_memory_host;
        let cache_control_ext = exts.pipeline_creation_cache_control;
        let demote_ext = exts.shader_demote_to_helper_invocation;
        let image_format_list_supported =
            phys_api_version >= vk::API_VERSION_1_2 || exts.image_format_list;
        let portability_subset_ext = exts.portability_subset;

        // SAFETY: `physical_device` belongs to `instance`.
        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let transfer_queue_location = select_transfer_queue(&queue_families, queue_family_index);
        // The second priority is for a transfer queue of the graphics family.
        let priorities = [1.0f32, 0.5];
        let shares_family =
            transfer_queue_location.is_some_and(|(family, _)| family == queue_family_index);
        let mut queue_infos = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&priorities[..if shares_family { 2 } else { 1 }]),
        ];
        if let Some((family, _)) = transfer_queue_location.filter(|_| !shares_family) {
            queue_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities[..1]),
            );
        }
        let mut depth_clip_features =
            vk::PhysicalDeviceDepthClipControlFeaturesEXT::default().depth_clip_control(true);
        let mut uint8_idx_query = vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default();

        // Query Vulkan 1.1, 1.2, and (when supported) 1.3 core features plus
        // optional extension features.
        // CRITICAL `VUID-VkDeviceCreateInfo-pNext-06532`: when `device_api_1_3`
        // chains `PhysicalDeviceVulkan13Features`, NEVER also chain the promoted
        // extension structs (`SubgroupSizeControlFeaturesEXT`,
        // `DynamicRenderingFeaturesKHR`, `PipelineCreationCacheControlFeaturesEXT` or
        // `ShaderDemoteToHelperInvocationFeaturesEXT`).
        let mut vk11_supported = vk::PhysicalDeviceVulkan11Features::default();
        let mut vk12_supported = vk::PhysicalDeviceVulkan12Features::default();
        let mut vk13_supported = vk::PhysicalDeviceVulkan13Features::default();
        let mut tf_query = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default();
        let mut robustness2_query = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut custom_border_query = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        let mut list_restart_query =
            vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default();
        let mut subgroup_size_ctrl_query =
            vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default();
        let mut dyn_rendering_khr_query = vk::PhysicalDeviceDynamicRenderingFeaturesKHR::default();
        let mut cache_control_query =
            vk::PhysicalDevicePipelineCreationCacheControlFeaturesEXT::default();
        let mut demote_query =
            vk::PhysicalDeviceShaderDemoteToHelperInvocationFeaturesEXT::default();
        let mut dyn_rendering_unused_query =
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
        let mut gpl_features_query =
            vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut eds1_query = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
        let mut eds2_query = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
        let mut eds3_query = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
        let mut vids_query = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default();
        let mut formats_4444_query = vk::PhysicalDevice4444FormatsFeaturesEXT::default();
        let mut vtx_divisor_query = vk::PhysicalDeviceVertexAttributeDivisorFeaturesEXT::default();
        let mut provoking_vtx_query = vk::PhysicalDeviceProvokingVertexFeaturesEXT::default();
        let mut line_rast_query = vk::PhysicalDeviceLineRasterizationFeaturesEXT::default();
        let mut cond_render_query = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
        let mut portability_subset_query =
            vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
        let mut feats2_query = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut vk11_supported)
            .push_next(&mut vk12_supported);
        if device_api_1_3 {
            feats2_query = feats2_query.push_next(&mut vk13_supported);
        } else {
            if subgroup_size_control_ext {
                feats2_query = feats2_query.push_next(&mut subgroup_size_ctrl_query);
            }
            if dynamic_rendering_khr_ext {
                feats2_query = feats2_query.push_next(&mut dyn_rendering_khr_query);
            }
            if cache_control_ext {
                feats2_query = feats2_query.push_next(&mut cache_control_query);
            }
            if demote_ext {
                feats2_query = feats2_query.push_next(&mut demote_query);
            }
        }
        if dyn_rendering_unused_ext {
            feats2_query = feats2_query.push_next(&mut dyn_rendering_unused_query);
        }
        if tf_supported {
            feats2_query = feats2_query.push_next(&mut tf_query);
        }
        if robustness2_supported {
            feats2_query = feats2_query.push_next(&mut robustness2_query);
        }
        if custom_border_ext {
            feats2_query = feats2_query.push_next(&mut custom_border_query);
        }
        if list_restart_ext {
            feats2_query = feats2_query.push_next(&mut list_restart_query);
        }
        if gpl_ext {
            feats2_query = feats2_query.push_next(&mut gpl_features_query);
        }
        if eds1_ext {
            feats2_query = feats2_query.push_next(&mut eds1_query);
        }
        if eds2_ext {
            feats2_query = feats2_query.push_next(&mut eds2_query);
        }
        if eds3_ext {
            feats2_query = feats2_query.push_next(&mut eds3_query);
        }
        if vids_ext {
            feats2_query = feats2_query.push_next(&mut vids_query);
        }
        if formats_4444_ext {
            feats2_query = feats2_query.push_next(&mut formats_4444_query);
        }
        if vtx_divisor_ext {
            feats2_query = feats2_query.push_next(&mut vtx_divisor_query);
        }
        if provoking_vertex_ext {
            feats2_query = feats2_query.push_next(&mut provoking_vtx_query);
        }
        if line_rast_ext {
            feats2_query = feats2_query.push_next(&mut line_rast_query);
        }
        if cond_render_ext {
            feats2_query = feats2_query.push_next(&mut cond_render_query);
        }
        if uint8_idx_ext {
            feats2_query = feats2_query.push_next(&mut uint8_idx_query);
        }
        if portability_subset_ext {
            feats2_query = feats2_query.push_next(&mut portability_subset_query);
        }
        // SAFETY: `physical_device` came from `instance`.
        unsafe { instance.get_physical_device_features2(physical_device, &mut feats2_query) };
        let uint8_idx = uint8_idx_ext && uint8_idx_query.index_type_uint8 != 0;
        let mut uint8_idx_features =
            vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default().index_type_uint8(true);
        let mut tf_features = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default()
            .transform_feedback(tf_query.transform_feedback != 0)
            .geometry_streams(tf_query.geometry_streams != 0);
        // Query subgroup properties & optional extension properties up front.
        // On Vulkan 1.3, subgroup size control properties live inside
        // `PhysicalDeviceVulkan13Properties` instead of the EXT struct.
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut subgroup_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT::default();
        let mut vk13_props = vk::PhysicalDeviceVulkan13Properties::default();
        let mut eds3_props = vk::PhysicalDeviceExtendedDynamicState3PropertiesEXT::default();
        let mut gpl_props = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut push_desc_props = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
        let mut ext_host_mem_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut vtx_divisor_props =
            vk::PhysicalDeviceVertexAttributeDivisorPropertiesEXT::default();
        let mut portability_subset_props =
            vk::PhysicalDevicePortabilitySubsetPropertiesKHR::default();
        let mut vk12_props = vk::PhysicalDeviceVulkan12Properties::default();
        let mut props2_pre = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut vk12_props)
            .push_next(&mut subgroup_props);
        if device_api_1_3 {
            props2_pre = props2_pre.push_next(&mut vk13_props);
        } else if subgroup_size_control_ext {
            props2_pre = props2_pre.push_next(&mut subgroup_ctrl_props);
        }
        if eds3_ext {
            props2_pre = props2_pre.push_next(&mut eds3_props);
        }
        if gpl_ext {
            props2_pre = props2_pre.push_next(&mut gpl_props);
        }
        if push_descriptor_ext {
            props2_pre = props2_pre.push_next(&mut push_desc_props);
        }
        if external_memory_host_ext {
            props2_pre = props2_pre.push_next(&mut ext_host_mem_props);
        }
        if vtx_divisor_ext {
            props2_pre = props2_pre.push_next(&mut vtx_divisor_props);
        }
        if portability_subset_ext {
            props2_pre = props2_pre.push_next(&mut portability_subset_props);
        }
        // SAFETY: `physical_device` came from `instance`.
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2_pre) };
        let is_intel_vendor = props2_pre.properties.vendor_id == 0x8086;
        let slow_compiler = has_slow_compiler(props2_pre.properties.vendor_id);
        let min_vb_stride_alignment = if portability_subset_ext {
            portability_subset_props
                .min_vertex_input_binding_stride_alignment
                .max(1)
        } else {
            1
        };
        let supports_triangle_fan =
            !portability_subset_ext || portability_subset_query.triangle_fans != 0;
        // Probe `VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT` on compressed
        // 2D images (unsupported on non-Apple macOS Metal GPUs like AMD Polaris).
        // SAFETY: `physical_device` came from `instance`.
        let block_texel_view_compatible_supported = unsafe {
            instance.get_physical_device_image_format_properties(
                physical_device,
                vk::Format::BC1_RGBA_UNORM_BLOCK,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageCreateFlags::MUTABLE_FORMAT
                    | vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE,
            )
        }
        .is_ok();
        let max_push_descriptors = if push_descriptor_ext {
            push_desc_props.max_push_descriptors
        } else {
            0
        };
        let min_imported_host_pointer_alignment = if external_memory_host_ext {
            ext_host_mem_props.min_imported_host_pointer_alignment
        } else {
            0
        };
        let format_a4b4g4r4_supported = formats_4444_ext && formats_4444_query.format_a4b4g4r4 != 0;
        let vtx_divisor_supported =
            vtx_divisor_ext && vtx_divisor_query.vertex_attribute_instance_rate_divisor != 0;
        let vtx_zero_divisor_supported = vtx_divisor_supported
            && vtx_divisor_query.vertex_attribute_instance_rate_zero_divisor != 0;
        let max_vertex_attrib_divisor = if vtx_divisor_supported {
            vtx_divisor_props.max_vertex_attrib_divisor.max(1)
        } else {
            1
        };
        let provoking_vertex_last_supported =
            provoking_vertex_ext && provoking_vtx_query.provoking_vertex_last != 0;
        let line_smooth_supported = line_rast_ext && line_rast_query.smooth_lines != 0;
        let cond_render_supported = cond_render_ext && cond_render_query.conditional_rendering != 0;
        let gpl_supported = gpl_ext && gpl_features_query.graphics_pipeline_library != 0;
        let gpl_fast_linking =
            gpl_supported && gpl_props.graphics_pipeline_library_fast_linking != 0;
        let eds1_supported = eds1_ext && eds1_query.extended_dynamic_state != 0;
        let eds2_supported = eds2_ext && eds2_query.extended_dynamic_state2 != 0;
        let eds2_logic_op_supported =
            eds2_supported && eds2_query.extended_dynamic_state2_logic_op != 0;
        let eds2_patch_control_points_supported =
            eds2_supported && eds2_query.extended_dynamic_state2_patch_control_points != 0;
        let vids_supported = vids_ext && vids_query.vertex_input_dynamic_state != 0;
        let dynamic_topology_unrestricted =
            eds3_ext && eds3_props.dynamic_primitive_topology_unrestricted != 0;
        let subgroup_size = subgroup_props.subgroup_size.max(1);
        // `quadOperationsInAllStages` only matters for stages other than fragment and compute.
        let fragment_quad_ops = subgroup_props
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::QUAD)
            && subgroup_props
                .supported_stages
                .contains(vk::ShaderStageFlags::FRAGMENT);
        let subgroup_arithmetic = subgroup_props
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::ARITHMETIC)
            && subgroup_props
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT);
        let (
            ssc_feature_avail,
            compute_full_subgroups_avail,
            ssc_min_size,
            ssc_max_size,
            ssc_req_stages,
            ssc_max_wg_subgroups,
        ) = if device_api_1_3 {
            (
                vk13_supported.subgroup_size_control != 0,
                vk13_supported.compute_full_subgroups != 0,
                vk13_props.min_subgroup_size,
                vk13_props.max_subgroup_size,
                vk13_props.required_subgroup_size_stages,
                vk13_props.max_compute_workgroup_subgroups,
            )
        } else {
            (
                subgroup_size_control_ext && subgroup_size_ctrl_query.subgroup_size_control != 0,
                subgroup_size_control_ext && subgroup_size_ctrl_query.compute_full_subgroups != 0,
                subgroup_ctrl_props.min_subgroup_size,
                subgroup_ctrl_props.max_subgroup_size,
                subgroup_ctrl_props.required_subgroup_size_stages,
                subgroup_ctrl_props.max_compute_workgroup_subgroups,
            )
        };
        // Pin compute subgroup size to 32 whenever `VK_EXT_subgroup_size_control`
        // (or Vulkan 1.3 core) supports 32-lane compute subgroups with at least
        // 1024 invocations/workgroup and the device's default `subgroup_size` is
        // already 32 (matching `caps.shader_subgroup_size` passed to the shader
        // translator and avoiding `VK_ERROR_DEVICE_LOST` on Intel Linux Mesa ANV
        // and heap corruption in Intel Windows `igc64.dll`).
        let compute_required_subgroup_size = select_compute_required_subgroup_size(
            ssc_feature_avail,
            ssc_min_size,
            ssc_max_size,
            ssc_req_stages,
            ssc_max_wg_subgroups,
            subgroup_size,
        );
        let subgroup_size_ctrl_supported = compute_required_subgroup_size.is_some();
        let compute_full_subgroups_supported =
            subgroup_size_ctrl_supported && compute_full_subgroups_avail;
        let compute_full_subgroups_max_subgroups = (compute_full_subgroups_supported
            && ssc_max_wg_subgroups > 0)
            .then_some(ssc_max_wg_subgroups);
        let dynamic_rendering_supported = if device_api_1_3 {
            vk13_supported.dynamic_rendering != 0
        } else {
            dynamic_rendering_khr_ext && dyn_rendering_khr_query.dynamic_rendering != 0
        };
        let cache_control_supported = if device_api_1_3 {
            vk13_supported.pipeline_creation_cache_control != 0
        } else {
            cache_control_ext && cache_control_query.pipeline_creation_cache_control != 0
        };
        let demote_supported = if device_api_1_3 {
            vk13_supported.shader_demote_to_helper_invocation != 0
        } else {
            demote_ext && demote_query.shader_demote_to_helper_invocation != 0
        };
        let dynamic_rendering_unused_attachments_supported = dynamic_rendering_supported
            && dyn_rendering_unused_ext
            && dyn_rendering_unused_query.dynamic_rendering_unused_attachments != 0;
        let synchronization2_supported = device_api_1_3 && vk13_supported.synchronization2 != 0;
        let maintenance4_supported = device_api_1_3 && vk13_supported.maintenance4 != 0;
        let custom_border_color = custom_border_ext
            && custom_border_query.custom_border_colors != 0
            && custom_border_query.custom_border_color_without_format != 0;
        let list_restart_supported =
            list_restart_ext && list_restart_query.primitive_topology_list_restart != 0;
        let patch_list_restart_supported =
            list_restart_ext && list_restart_query.primitive_topology_patch_list_restart != 0;
        let mut vk11_enabled = vk::PhysicalDeviceVulkan11Features::default()
            .shader_draw_parameters(vk11_supported.shader_draw_parameters != 0)
            .storage_buffer16_bit_access(vk11_supported.storage_buffer16_bit_access != 0)
            .uniform_and_storage_buffer16_bit_access(
                vk11_supported.uniform_and_storage_buffer16_bit_access != 0,
            );
        let draw_indirect_count = vk12_supported.draw_indirect_count != 0;
        let sampled_non_uniform =
            vk12_supported.shader_sampled_image_array_non_uniform_indexing != 0;
        let storage_non_uniform =
            vk12_supported.shader_storage_image_array_non_uniform_indexing != 0;
        let shader_non_uniform_indexing = sampled_non_uniform && storage_non_uniform;
        let sampler_mirror_clamp_to_edge = vk12_supported.sampler_mirror_clamp_to_edge != 0;
        let descriptor_indexing = vk12_supported.descriptor_indexing != 0;
        let ubo_uab = vk12_supported.descriptor_binding_uniform_buffer_update_after_bind != 0;
        let ssbo_uab = vk12_supported.descriptor_binding_storage_buffer_update_after_bind != 0;
        let sampled_uab = vk12_supported.descriptor_binding_sampled_image_update_after_bind != 0;
        let storage_uab = vk12_supported.descriptor_binding_storage_image_update_after_bind != 0;
        let uniform_tb_uab =
            vk12_supported.descriptor_binding_uniform_texel_buffer_update_after_bind != 0;
        let storage_tb_uab =
            vk12_supported.descriptor_binding_storage_texel_buffer_update_after_bind != 0;
        let descriptor_update_after_bind = descriptor_indexing && sampled_uab && storage_uab;
        let descriptor_partially_bound =
            descriptor_indexing && vk12_supported.descriptor_binding_partially_bound != 0;
        let sampler_filter_minmax = vk12_supported.sampler_filter_minmax != 0;
        let timeline_semaphore = vk12_supported.timeline_semaphore != 0;
        let buffer_device_address_supported = vk12_supported.buffer_device_address != 0;
        let mut vk12_enabled = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(timeline_semaphore)
            .buffer_device_address(buffer_device_address_supported)
            .descriptor_indexing(descriptor_indexing)
            .draw_indirect_count(draw_indirect_count)
            .sampler_mirror_clamp_to_edge(sampler_mirror_clamp_to_edge)
            .sampler_filter_minmax(sampler_filter_minmax)
            .shader_float16(vk12_supported.shader_float16 != 0)
            .shader_int8(vk12_supported.shader_int8 != 0)
            .storage_buffer8_bit_access(vk12_supported.storage_buffer8_bit_access != 0)
            .shader_output_layer(vk12_supported.shader_output_layer != 0)
            .shader_output_viewport_index(vk12_supported.shader_output_viewport_index != 0)
            .shader_sampled_image_array_non_uniform_indexing(sampled_non_uniform)
            .shader_storage_image_array_non_uniform_indexing(storage_non_uniform)
            .shader_uniform_texel_buffer_array_non_uniform_indexing(
                vk12_supported.shader_uniform_texel_buffer_array_non_uniform_indexing != 0,
            )
            .shader_storage_texel_buffer_array_non_uniform_indexing(
                vk12_supported.shader_storage_texel_buffer_array_non_uniform_indexing != 0,
            )
            .runtime_descriptor_array(vk12_supported.runtime_descriptor_array != 0)
            .descriptor_binding_uniform_buffer_update_after_bind(ubo_uab)
            .descriptor_binding_storage_buffer_update_after_bind(ssbo_uab)
            .descriptor_binding_sampled_image_update_after_bind(sampled_uab)
            .descriptor_binding_storage_image_update_after_bind(storage_uab)
            .descriptor_binding_uniform_texel_buffer_update_after_bind(uniform_tb_uab)
            .descriptor_binding_storage_texel_buffer_update_after_bind(storage_tb_uab)
            .descriptor_binding_update_unused_while_pending(
                vk12_supported.descriptor_binding_update_unused_while_pending != 0,
            )
            .descriptor_binding_partially_bound(descriptor_partially_bound)
            .descriptor_binding_variable_descriptor_count(
                vk12_supported.descriptor_binding_variable_descriptor_count != 0,
            );
        let mut vk13_enabled = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(dynamic_rendering_supported)
            .synchronization2(synchronization2_supported)
            .subgroup_size_control(subgroup_size_ctrl_supported)
            .compute_full_subgroups(compute_full_subgroups_supported)
            .pipeline_creation_cache_control(cache_control_supported)
            .shader_demote_to_helper_invocation(demote_supported)
            .maintenance4(maintenance4_supported);
        let mut robustness2_enabled = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .robust_buffer_access2(robustness2_query.robust_buffer_access2 != 0)
            .robust_image_access2(robustness2_query.robust_image_access2 != 0);
        let mut custom_border_enabled = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default()
            .custom_border_colors(true)
            .custom_border_color_without_format(true);
        let mut list_restart_enabled =
            vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default()
                .primitive_topology_list_restart(list_restart_supported)
                .primitive_topology_patch_list_restart(patch_list_restart_supported);
        let mut subgroup_size_ctrl_enabled =
            vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default()
                .subgroup_size_control(subgroup_size_ctrl_supported)
                .compute_full_subgroups(compute_full_subgroups_supported);
        let mut dyn_rendering_khr_enabled =
            vk::PhysicalDeviceDynamicRenderingFeaturesKHR::default()
                .dynamic_rendering(dynamic_rendering_supported);
        let mut cache_control_enabled =
            vk::PhysicalDevicePipelineCreationCacheControlFeaturesEXT::default()
                .pipeline_creation_cache_control(cache_control_supported);
        let mut demote_enabled =
            vk::PhysicalDeviceShaderDemoteToHelperInvocationFeaturesEXT::default()
                .shader_demote_to_helper_invocation(demote_supported);
        let mut dyn_rendering_unused_enabled =
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default()
                .dynamic_rendering_unused_attachments(
                    dynamic_rendering_unused_attachments_supported,
                );
        let mut gpl_enabled = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
            .graphics_pipeline_library(gpl_supported);
        let mut eds1_enabled = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default()
            .extended_dynamic_state(eds1_supported);
        let mut eds2_enabled = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default()
            .extended_dynamic_state2(eds2_supported)
            .extended_dynamic_state2_logic_op(eds2_logic_op_supported)
            .extended_dynamic_state2_patch_control_points(eds2_patch_control_points_supported);
        let mut vids_enabled = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default()
            .vertex_input_dynamic_state(vids_supported);
        let mut formats_4444_enabled = vk::PhysicalDevice4444FormatsFeaturesEXT::default()
            .format_a4b4g4r4(format_a4b4g4r4_supported);
        let mut vtx_divisor_enabled =
            vk::PhysicalDeviceVertexAttributeDivisorFeaturesEXT::default()
                .vertex_attribute_instance_rate_divisor(vtx_divisor_supported)
                .vertex_attribute_instance_rate_zero_divisor(vtx_zero_divisor_supported);
        let mut provoking_vtx_enabled = vk::PhysicalDeviceProvokingVertexFeaturesEXT::default()
            .provoking_vertex_last(provoking_vertex_last_supported);
        let mut line_rast_enabled = vk::PhysicalDeviceLineRasterizationFeaturesEXT::default()
            .smooth_lines(line_smooth_supported);
        let mut cond_render_enabled = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default()
            .conditional_rendering(cond_render_supported);
        let mut portability_subset_enabled = vk::PhysicalDevicePortabilitySubsetFeaturesKHR {
            p_next: std::ptr::null_mut(),
            ..portability_subset_query
        };

        // Counter-query + core graphics features gated on device support.
        let queue_can_sparse = queue_families
            .get(queue_family_index as usize)
            .is_some_and(|p| p.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING));
        let (enabled_features, counter_caps) = Self::counter_query_features(
            &instance,
            physical_device,
            tf_supported,
            queue_can_sparse,
        );
        let mut eds3_features = Eds3Features::empty();
        if eds3_ext {
            eds3_features.set(
                Eds3Features::POLYGON_MODE,
                eds3_query.extended_dynamic_state3_polygon_mode != 0,
            );
            eds3_features.set(
                Eds3Features::DEPTH_CLAMP_ENABLE,
                eds3_query.extended_dynamic_state3_depth_clamp_enable != 0,
            );
            // Intel Windows Vulkan ICD (igvk64.dll 101.7088) silently ignores
            // `vkCmdSetDepthClipNegativeOneToOneEXT(cmd, true)` and clips z < 0.
            // Fall back to static `PipelineViewportDepthClipControlCreateInfoEXT`
            // on Intel Windows while keeping it dynamic on NVIDIA/AMD/Linux.
            let intel_win_depth_clip_quirk = cfg!(target_os = "windows") && is_intel_vendor;
            eds3_features.set(
                Eds3Features::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE,
                eds3_query.extended_dynamic_state3_depth_clip_negative_one_to_one != 0
                    && depth_clip_supported
                    && !intel_win_depth_clip_quirk,
            );
            eds3_features.set(
                Eds3Features::LOGIC_OP_ENABLE,
                eds3_query.extended_dynamic_state3_logic_op_enable != 0,
            );
            eds3_features.set(
                Eds3Features::COLOR_BLEND_ENABLE,
                eds3_query.extended_dynamic_state3_color_blend_enable != 0,
            );
            eds3_features.set(
                Eds3Features::COLOR_BLEND_EQUATION,
                eds3_query.extended_dynamic_state3_color_blend_equation != 0,
            );
            eds3_features.set(
                Eds3Features::COLOR_WRITE_MASK,
                eds3_query.extended_dynamic_state3_color_write_mask != 0,
            );
            eds3_features.set(
                Eds3Features::ALPHA_TO_COVERAGE_ENABLE,
                eds3_query.extended_dynamic_state3_alpha_to_coverage_enable != 0,
            );
            eds3_features.set(
                Eds3Features::ALPHA_TO_ONE_ENABLE,
                eds3_query.extended_dynamic_state3_alpha_to_one_enable != 0
                    && enabled_features.alpha_to_one != 0,
            );
        }
        let mut eds3_enabled = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
            .extended_dynamic_state3_polygon_mode(
                eds3_features.contains(Eds3Features::POLYGON_MODE),
            )
            .extended_dynamic_state3_depth_clamp_enable(
                eds3_features.contains(Eds3Features::DEPTH_CLAMP_ENABLE),
            )
            .extended_dynamic_state3_depth_clip_negative_one_to_one(
                eds3_features.contains(Eds3Features::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE),
            )
            .extended_dynamic_state3_logic_op_enable(
                eds3_features.contains(Eds3Features::LOGIC_OP_ENABLE),
            )
            .extended_dynamic_state3_color_blend_enable(
                eds3_features.contains(Eds3Features::COLOR_BLEND_ENABLE),
            )
            .extended_dynamic_state3_color_blend_equation(
                eds3_features.contains(Eds3Features::COLOR_BLEND_EQUATION),
            )
            .extended_dynamic_state3_color_write_mask(
                eds3_features.contains(Eds3Features::COLOR_WRITE_MASK),
            )
            .extended_dynamic_state3_alpha_to_coverage_enable(
                eds3_features.contains(Eds3Features::ALPHA_TO_COVERAGE_ENABLE),
            )
            .extended_dynamic_state3_alpha_to_one_enable(
                eds3_features.contains(Eds3Features::ALPHA_TO_ONE_ENABLE),
            );
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&exts.ptrs)
            .enabled_features(&enabled_features)
            .push_next(&mut vk11_enabled)
            .push_next(&mut vk12_enabled);
        if device_api_1_3 {
            device_info = device_info.push_next(&mut vk13_enabled);
        } else {
            if subgroup_size_ctrl_supported {
                device_info = device_info.push_next(&mut subgroup_size_ctrl_enabled);
            }
            if dynamic_rendering_supported {
                device_info = device_info.push_next(&mut dyn_rendering_khr_enabled);
            }
            if cache_control_supported {
                device_info = device_info.push_next(&mut cache_control_enabled);
            }
            if demote_supported {
                device_info = device_info.push_next(&mut demote_enabled);
            }
        }
        if dynamic_rendering_unused_attachments_supported {
            device_info = device_info.push_next(&mut dyn_rendering_unused_enabled);
        }
        if tf_supported {
            device_info = device_info.push_next(&mut tf_features);
        }
        if depth_clip_supported {
            device_info = device_info.push_next(&mut depth_clip_features);
        }
        if uint8_idx {
            device_info = device_info.push_next(&mut uint8_idx_features);
        }
        if robustness2_supported {
            device_info = device_info.push_next(&mut robustness2_enabled);
        }
        if custom_border_color {
            device_info = device_info.push_next(&mut custom_border_enabled);
        }
        if list_restart_supported || patch_list_restart_supported {
            device_info = device_info.push_next(&mut list_restart_enabled);
        }
        if gpl_supported {
            device_info = device_info.push_next(&mut gpl_enabled);
        }
        if eds1_supported {
            device_info = device_info.push_next(&mut eds1_enabled);
        }
        if eds2_supported {
            device_info = device_info.push_next(&mut eds2_enabled);
        }
        if !eds3_features.is_empty() {
            device_info = device_info.push_next(&mut eds3_enabled);
        }
        if vids_supported {
            device_info = device_info.push_next(&mut vids_enabled);
        }
        if format_a4b4g4r4_supported {
            device_info = device_info.push_next(&mut formats_4444_enabled);
        }
        if vtx_divisor_supported {
            device_info = device_info.push_next(&mut vtx_divisor_enabled);
        }
        if provoking_vertex_last_supported {
            device_info = device_info.push_next(&mut provoking_vtx_enabled);
        }
        if line_smooth_supported {
            device_info = device_info.push_next(&mut line_rast_enabled);
        }
        if cond_render_supported {
            device_info = device_info.push_next(&mut cond_render_enabled);
        }
        if portability_subset_ext {
            device_info = device_info.push_next(&mut portability_subset_enabled);
        }

        // SAFETY: the create info is valid and outlives the call; the device is
        // owned and destroyed on drop.
        let device = match unsafe { instance.create_device(physical_device, &device_info, None) } {
            Ok(device) => device,
            Err(e) => {
                // SAFETY: instance valid, no device created.
                unsafe { instance.destroy_instance(None) };
                return Err(e.into());
            }
        };

        // The transform-feedback, dynamic rendering, and extended dynamic state
        // command loaders (present iff each extension was enabled above).
        let transform_feedback =
            tf_supported.then(|| ash::ext::transform_feedback::Device::new(&instance, &device));
        let checkpoints = want_checkpoints.then(|| {
            GpuCheckpoints::new(
                &instance,
                physical_device,
                &device,
                exts.diagnostic_checkpoints,
            )
        });
        if checkpoints.is_some() {
            if exts.diagnostic_checkpoints {
                tracing::info!(
                    "Recording GPU checkpoints (host progress buffer + VK_NV_device_diagnostic_checkpoints)."
                );
            } else {
                tracing::info!(
                    "Recording GPU checkpoints (host progress buffer; VK_NV_device_diagnostic_checkpoints unsupported)."
                );
            }
        }
        let conditional_rendering = cond_render_supported
            .then(|| ash::ext::conditional_rendering::Device::new(&instance, &device));
        let extended_dynamic_state = eds1_supported
            .then(|| ash::ext::extended_dynamic_state::Device::new(&instance, &device));
        let extended_dynamic_state2 = eds2_supported
            .then(|| ash::ext::extended_dynamic_state2::Device::new(&instance, &device));
        let extended_dynamic_state3 = (!eds3_features.is_empty())
            .then(|| ash::ext::extended_dynamic_state3::Device::new(&instance, &device));
        let vertex_input_dynamic_state = vids_supported
            .then(|| ash::ext::vertex_input_dynamic_state::Device::new(&instance, &device));
        let dynamic_rendering_core = device_api_1_3 && dynamic_rendering_supported;
        let dynamic_rendering_khr = (!device_api_1_3 && dynamic_rendering_supported)
            .then(|| ash::khr::dynamic_rendering::Device::new(&instance, &device));
        let push_descriptor = (push_descriptor_ext && max_push_descriptors > 0)
            .then(|| ash::khr::push_descriptor::Device::new(&instance, &device));
        let external_memory_host = (external_memory_host_ext
            && min_imported_host_pointer_alignment > 0)
            .then(|| ash::ext::external_memory_host::Device::new(&instance, &device));

        // SAFETY: `queue_family_index` was validated by `select_device` and
        // requested above; index 0 always exists for a created queue.
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        let transfer_queue = transfer_queue_location.map(|(family, index)| {
            // SAFETY: this queue was requested above.
            let queue = unsafe { device.get_device_queue(family, index) };
            (queue, family, parking_lot::Mutex::new(()))
        });

        // Inspect physical device memory heaps and types once so the allocator,
        // `VK_EXT_memory_budget` queries, and overflow spill fallback know the
        // exact primary VRAM heap (without double-counting discrete 256 MiB
        // PCIe BAR apertures) and which memory types reside in system RAM.
        // SAFETY: `physical_device` came from `instance`.
        let phys_mem_props =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let heap_count =
            (phys_mem_props.memory_heap_count as usize).min(phys_mem_props.memory_heaps.len());
        let (primary_vram_heap_index, primary_vram_bytes) = phys_mem_props.memory_heaps
            [..heap_count]
            .iter()
            .enumerate()
            .filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|(_, h)| h.size)
            .map_or((None, 0), |(idx, h)| (Some(idx), h.size));
        let mt_count =
            (phys_mem_props.memory_type_count as usize).min(phys_mem_props.memory_types.len());
        let mut non_device_local_type_mask = 0u32;
        let mut unified_host_cached = false;
        let mut host_coherent_cached = false;
        let mut max_device_local_host_visible_heap_bytes = 0u64;
        let want_unified = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let want_host_cached = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let want_bar =
            vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
        for (i, mt) in phys_mem_props.memory_types[..mt_count].iter().enumerate() {
            if !mt
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && i < 32
            {
                non_device_local_type_mask |= 1u32 << i;
            }
            if mt.property_flags.contains(want_unified) {
                unified_host_cached = true;
            }
            if mt.property_flags.contains(want_host_cached) {
                host_coherent_cached = true;
            }
            if mt.property_flags.contains(want_bar) {
                let heap_idx = mt.heap_index as usize;
                if heap_idx < heap_count {
                    max_device_local_host_visible_heap_bytes =
                        max_device_local_host_visible_heap_bytes
                            .max(phys_mem_props.memory_heaps[heap_idx].size);
                }
            }
        }
        let small_pcie_bar = max_device_local_host_visible_heap_bytes > 0
            && max_device_local_host_visible_heap_bytes <= 512 * 1024 * 1024;
        let low_vram_vdev = primary_vram_bytes > 0 && primary_vram_bytes <= 6 * 1024 * 1024 * 1024;
        let prefer_cached_host_buffers =
            unified_host_cached || (host_coherent_cached && (small_pcie_bar || low_vram_vdev));
        let full_rebar_vram = !unified_host_cached
            && !low_vram_vdev
            && primary_vram_bytes > 0
            && max_device_local_host_visible_heap_bytes >= primary_vram_bytes / 2;

        // SAFETY: `physical_device` came from `instance`.
        let phys_props = unsafe { instance.get_physical_device_properties(physical_device) };
        let max_memory_allocation_count = phys_props.limits.max_memory_allocation_count;
        let (device_block, host_block) =
            shared_block_sizes(primary_vram_bytes, max_memory_allocation_count);
        let mut allocator = Allocator::new(
            &instance,
            &device,
            physical_device,
            buffer_device_address_supported,
            device_block,
            host_block,
            primary_vram_heap_index,
        );
        let dummy = DummyResources::new(
            &device,
            &mut allocator,
            enabled_features.image_cube_array == vk::TRUE,
        )?;
        let recorder = crate::cb_pool::CommandRecorder::new(&device, queue_family_index)?;

        // Probe exact sparse-buffer alignment so `supports_sparse_buffer` is only
        // advertised when hardware granularity fits within `SPARSE_BUFFER_ALIGNMENT_SIZE` (64 KiB).
        let sparse_buffer_supported = if enabled_features.sparse_binding != 0
            && enabled_features.sparse_residency_buffer != 0
            && enabled_features.sparse_residency_aliased != 0
            && queue_can_sparse
        {
            let probe_info = vk::BufferCreateInfo::default()
                .flags(
                    vk::BufferCreateFlags::SPARSE_BINDING
                        | vk::BufferCreateFlags::SPARSE_RESIDENCY
                        | vk::BufferCreateFlags::SPARSE_ALIASED,
                )
                .size(65_536)
                .usage(
                    vk::BufferUsageFlags::VERTEX_BUFFER
                        | vk::BufferUsageFlags::INDEX_BUFFER
                        | vk::BufferUsageFlags::UNIFORM_BUFFER
                        | vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            // SAFETY: valid probe create info; buffer destroyed immediately below.
            unsafe { device.create_buffer(&probe_info, None) }.is_ok_and(|probe_buf| {
                let reqs = unsafe { device.get_buffer_memory_requirements(probe_buf) };
                unsafe { device.destroy_buffer(probe_buf, None) };
                reqs.alignment > 0 && reqs.alignment <= 65_536 && (65_536 % reqs.alignment) == 0
            })
        } else {
            false
        };

        let sparse_image_2d_supported = enabled_features.sparse_binding != 0
            && enabled_features.sparse_residency_image2_d != 0
            && queue_can_sparse;

        // Destroyed in `Drop` before the device.
        let serialize_gpl = serializes_gpl(
            phys_props.vendor_id,
            std::env::var_os("RYUJINX_VK_SERIALIZE_GPL").as_deref(),
        );
        let driver_cache = Arc::new(DriverPipelineCache::new_with_options(
            device.clone(),
            SHARDS,
            serialize_gpl,
        ));
        let pipeline_cache = driver_cache.primary();
        let foreground_compiles = Arc::new(ForegroundCompiles::default());
        let (max_live_graphics, max_live_compute) =
            prewarm_live_caps(primary_vram_bytes, non_device_local_type_mask);
        let bg_compile_gate = background_compile_gate(
            std::thread::available_parallelism().map_or(usize::MAX, usize::from),
            slow_compiler,
        )
        .map(Arc::new);
        let compute_prewarm = Arc::new(ComputePrewarmer::new(
            device.clone(),
            Arc::clone(&driver_cache),
            Arc::clone(&foreground_compiles),
            max_live_compute,
            bg_compile_gate.clone(),
        ));
        let initial_dynamic_caps = DynamicStateCaps {
            eds1: eds1_supported,
            eds2: eds2_supported,
            eds2_logic_op: eds2_logic_op_supported,
            eds2_patch_control_points: eds2_patch_control_points_supported,
            vids: vids_supported,
            dynamic_topology_unrestricted,
            eds3: eds3_features,
            wide_lines: enabled_features.wide_lines != 0,
            depth_clamp: enabled_features.depth_clamp != 0,
            depth_clip_control: depth_clip_supported,
            logic_op: enabled_features.logic_op != 0,
            alpha_to_one: enabled_features.alpha_to_one != 0,
            independent_blend: enabled_features.independent_blend != 0,
            dual_src_blend: enabled_features.dual_src_blend != 0,
        };
        let graphics_prewarm = Arc::new(GraphicsGplPrewarmer::new(
            device.clone(),
            Arc::clone(&driver_cache),
            Arc::clone(&foreground_compiles),
            initial_dynamic_caps,
            enabled_features.fill_mode_non_solid != 0,
            dynamic_rendering_supported && gpl_supported,
            max_live_graphics,
            bg_compile_gate,
        ));

        let mut initial_live = LiveDescriptorHandles::default();
        initial_live.insert_image_view(dummy.image_view);
        initial_live.insert_image_view(dummy.image_view_2d_array);
        initial_live.insert_image_view(dummy.image_view_cube);
        if let Some(ca) = dummy.image_view_cube_array {
            initial_live.insert_image_view(ca);
        }
        initial_live.insert_image_view(dummy.image_view_1d);
        initial_live.insert_image_view(dummy.image_view_1d_array);
        initial_live.insert_image_view(dummy.image_view_3d);
        initial_live.insert_buffer_view(dummy.buffer_view);
        initial_live.samplers.insert(dummy.sampler.as_raw());

        let max_uab_descriptors_in_all_pools =
            if vk12_props.max_update_after_bind_descriptors_in_all_pools > 0 {
                u64::from(vk12_props.max_update_after_bind_descriptors_in_all_pools)
            } else {
                1_048_576
            };
        let non_uab_descriptor_limits =
            crate::pipeline_cache::NonUabDescriptorLimits::from_vk_limits(&phys_props.limits);
        let max_sampler_anisotropy = phys_props.limits.max_sampler_anisotropy.max(1.0);
        let max_sampler_lod_bias = phys_props.limits.max_sampler_lod_bias.max(0.0);
        let timestamp_period_ns = phys_props.limits.timestamp_period.max(0.0);
        let min_texel_buffer_offset_alignment =
            phys_props.limits.min_texel_buffer_offset_alignment.max(1);
        let max_texel_buffer_elements = phys_props.limits.max_texel_buffer_elements.max(65_536);
        let max_storage_buffer_range =
            u64::from(phys_props.limits.max_storage_buffer_range).max(65_536);
        let max_vertex_input_binding_stride = phys_props.limits.max_vertex_input_binding_stride;
        let max_tessellation_patch_size = phys_props.limits.max_tessellation_patch_size.max(1);
        let non_coherent_atom_size = phys_props.limits.non_coherent_atom_size.max(1);
        let supported_sample_counts = (phys_props.limits.framebuffer_color_sample_counts
            & phys_props.limits.framebuffer_depth_sample_counts
            & phys_props.limits.framebuffer_stencil_sample_counts)
            | vk::SampleCountFlags::TYPE_1;

        let guest_buffers_in_vram =
            !unified_host_cached && phys_props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;

        let timeline_sem = if timeline_semaphore {
            let mut type_info = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
            // SAFETY: `device` is live and Vulkan 1.2 `timelineSemaphore` was enabled.
            unsafe { device.create_semaphore(&sem_info, None) }.unwrap_or(vk::Semaphore::null())
        } else {
            vk::Semaphore::null()
        };
        let sparse_timeline_sem = if timeline_semaphore {
            let mut type_info = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
            // SAFETY: `device` is live and Vulkan 1.2 `timelineSemaphore` was enabled.
            unsafe { device.create_semaphore(&sem_info, None) }.unwrap_or(vk::Semaphore::null())
        } else {
            vk::Semaphore::null()
        };

        let is_intel = phys_props.vendor_id == 0x8086;
        let result = Self {
            readback_ring: recorder.readback_ring(),
            recorder: parking_lot::Mutex::new(recorder),
            current_submission_atomic: std::sync::atomic::AtomicU64::new(1),
            retired_submission_atomic: std::sync::atomic::AtomicU64::new(0),
            highest_retired_sync_atomic: std::sync::atomic::AtomicU64::new(0),
            cleanup_sync_atomic: std::sync::atomic::AtomicU64::new(0),
            sync_sub_ring: std::array::from_fn(|_| SyncSubRingSlot::default()),
            sync_sub_map: parking_lot::RwLock::new(std::collections::HashMap::new()),
            epoch_instant: std::time::Instant::now(),
            last_nonblocking_reclaim_us: std::sync::atomic::AtomicU64::new(0),
            primary_counters: std::sync::OnceLock::new(),
            last_bda_submission_atomic: std::sync::atomic::AtomicU64::new(0),
            last_submitted_bda_sub: std::sync::atomic::AtomicU64::new(0),
            bda_direct_writes_in_flight: std::sync::atomic::AtomicU32::new(0),
            mirror_epoch_atomic: std::sync::atomic::AtomicU64::new(1),
            has_deferred_mirrors: std::sync::atomic::AtomicBool::new(false),
            recorder_flags: std::sync::atomic::AtomicU32::new(0),
            bda_mirrors_published: std::sync::atomic::AtomicBool::new(false),
            shader_data_inval_gen: std::sync::atomic::AtomicU64::new(1),
            shader_data_inval_pending: std::sync::atomic::AtomicBool::new(false),
            ubo_inline_mirror_gen: std::sync::atomic::AtomicU64::new(0),
            idle_kick_eligible: std::sync::atomic::AtomicBool::new(false),
            active_slot_has_work: std::sync::atomic::AtomicBool::new(false),
            waiting_sync_threads: std::sync::atomic::AtomicU32::new(0),
            last_guest_sync_wait_frame: std::sync::atomic::AtomicU32::new(u32::MAX),
            urgent_sync_sub: std::sync::atomic::AtomicU64::new(0),
            last_current_sync_poll_us: std::sync::atomic::AtomicU64::new(0),
            buf_resolve_gen_atomic: std::sync::atomic::AtomicU64::new(1),
            mirror_bucket_gen: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(1)),
            // EVEN (`>= 2`) = quiescent; `bump_mirror_bucket_gen` increments
            // once on entry (ODD) and once on exit (EVEN).
            mirror_write_gen_atomic: std::sync::atomic::AtomicU64::new(2),
            buf_delete_gen_atomic: std::sync::atomic::AtomicU64::new(1),
            timeline_sem,
            sparse_timeline_sem,
            sparse_timeline_val: std::sync::atomic::AtomicU64::new(0),
            pending_sparse_wait_val: std::sync::atomic::AtomicU64::new(0),
            last_sparse_unbind_val: std::sync::atomic::AtomicU64::new(0),
            sparse_releases: parking_lot::Mutex::new(Vec::new()),
            live_handles: parking_lot::Mutex::new(initial_live),
            buffer_view_cache: parking_lot::Mutex::new(BufferViewCache::default()),
            texel_buffer_format_support: std::array::from_fn(|_| {
                std::sync::atomic::AtomicU8::new(0)
            }),
            sampler_cache: parking_lot::Mutex::new(std::collections::HashMap::new()),
            rp_cache: parking_lot::Mutex::new(crate::render_pass::RenderPassCache::new(is_intel)),
            layout_cache: parking_lot::Mutex::new(crate::pipeline_cache::PipelineLayoutCache::new(
                vk_api_version >= vk::API_VERSION_1_1,
            )),
            pso_cache: parking_lot::Mutex::new(crate::pipeline_cache::PipelineCacheStore::default()),
            msaa_copy: parking_lot::Mutex::new(None),
            dummy,
            vram_suballocator_free: allocator.free_vram(),
            allocator: Some(Mutex::new(allocator)),
            pipeline_cache,
            driver_cache,
            pipeline_creation_cache_control: cache_control_supported,
            compute_prewarm,
            graphics_prewarm,
            shutting_down: std::sync::atomic::AtomicBool::new(false),
            device_lost: std::sync::atomic::AtomicBool::new(false),
            claiming_compute: parking_lot::Mutex::new(None),
            cache_saved: Arc::new(parking_lot::Mutex::new(false)),
            last_cache_save_us: std::sync::atomic::AtomicU64::new(0),
            last_shard_evict_us: std::sync::atomic::AtomicU64::new(0),
            device,
            queue,
            queue_family_index,
            transfer_queue,
            physical_device,
            device_name,
            swapchain_supported,
            headless_surface_supported,
            transform_feedback,
            conditional_rendering,
            checkpoints,
            extended_dynamic_state,
            extended_dynamic_state2,
            extended_dynamic_state3,
            vertex_input_dynamic_state,
            dynamic_rendering_core,
            dynamic_rendering_khr,
            eds3_features,
            push_descriptor,
            max_push_descriptors,
            external_memory_host,
            min_imported_host_pointer_alignment,
            vram_budget_cache: parking_lot::Mutex::new((
                std::time::Instant::now()
                    .checked_sub(std::time::Duration::from_secs(1))
                    .unwrap_or_else(std::time::Instant::now),
                0,
                0,
            )),
            mem_props: phys_mem_props,
            primary_vram_heap_index,
            primary_vram_bytes,
            non_device_local_type_mask,
            last_oom_reclaim_us: std::sync::atomic::AtomicU64::new(0),
            vram_spill_count: std::sync::atomic::AtomicU64::new(0),
            vram_spill_bytes: std::sync::atomic::AtomicU64::new(0),
            vram_spill_live_bytes: std::sync::atomic::AtomicU64::new(0),
            vram_routed_count: std::sync::atomic::AtomicU64::new(0),
            vram_routed_live_bytes: std::sync::atomic::AtomicU64::new(0),
            vram_routed_allocs: parking_lot::Mutex::new(std::collections::HashMap::new()),
            vram_sampled_texture_bytes: std::sync::atomic::AtomicU64::new(0),
            sparse_vram_live_bytes: std::sync::atomic::AtomicU64::new(0),
            sparse_slab_sizes: parking_lot::Mutex::new(std::collections::HashMap::new()),
            foreground_compiles,
            counter_caps,
            features: DeviceFeatures::from_enabled(
                &enabled_features,
                depth_clip_supported,
                uint8_idx,
                draw_indirect_count,
                shader_non_uniform_indexing,
                sampler_mirror_clamp_to_edge,
                descriptor_update_after_bind,
                descriptor_partially_bound,
                custom_border_color,
                list_restart_supported,
                patch_list_restart_supported,
                vk12_supported.shader_output_layer != 0,
                vk12_supported.shader_output_viewport_index != 0,
                shader_stencil_export_ext,
                viewport_array2_ext && enabled_features.multi_viewport != 0,
                gpl_supported,
                gpl_fast_linking,
                eds1_supported,
                eds2_supported,
                memory_budget_ext,
                format_a4b4g4r4_supported,
                vtx_divisor_supported,
                vtx_zero_divisor_supported,
                sampler_filter_minmax,
                line_smooth_supported,
                provoking_vertex_last_supported,
                vk12_supported.shader_float16 != 0,
                buffer_device_address_supported,
                sparse_buffer_supported,
                sparse_image_2d_supported,
                vk12_supported.descriptor_binding_variable_descriptor_count != 0
                    && vk12_supported.runtime_descriptor_array != 0,
                format_feature_flags2_supported,
                vids_supported,
                eds2_logic_op_supported,
                eds2_patch_control_points_supported,
                dynamic_topology_unrestricted,
                dynamic_rendering_supported,
                dynamic_rendering_unused_attachments_supported,
                synchronization2_supported,
                demote_supported,
                image_format_list_supported,
            ),
            max_sampler_anisotropy,
            max_sampler_lod_bias,
            timestamp_period_ns,
            vk_api_version,
            min_texel_buffer_offset_alignment,
            max_texel_buffer_elements,
            max_storage_buffer_range,
            max_memory_allocation_count,
            max_vertex_attrib_divisor,
            max_vertex_input_binding_stride,
            min_vb_stride_alignment,
            supports_triangle_fan,
            block_texel_view_compatible_supported,
            max_tessellation_patch_size,
            non_coherent_atom_size,
            max_uab_descriptors_in_all_pools,
            non_uab_descriptor_limits,
            subgroup_size,
            fragment_quad_ops,
            subgroup_arithmetic,
            compute_required_subgroup_size,
            compute_full_subgroups_max_subgroups,
            prefer_cached_host_buffers,
            guest_buffers_in_vram,
            full_rebar_vram,
            is_intel,
            vram_buffer_bytes: std::sync::atomic::AtomicU64::new(0),
            vram_buffer_bytes_unseen: std::sync::atomic::AtomicU64::new(0),
            vram_alloc_bytes_unseen: std::sync::atomic::AtomicU64::new(0),
            bda_write_gen: std::sync::atomic::AtomicU64::new(0),
            has_sparse_buffers: std::sync::atomic::AtomicBool::new(false),
            buffer_readback: parking_lot::Mutex::new(None),
            image_readback_staging: parking_lot::Mutex::new(None),
            vertex_format_cache: Box::new(std::array::from_fn(|_| {
                std::sync::atomic::AtomicI32::new(i32::MIN)
            })),
            format_blend_cache: Box::new(std::array::from_fn(|_| {
                std::sync::atomic::AtomicU8::new(0)
            })),
            live_handles_gen: std::sync::atomic::AtomicU64::new(1),
            frame_number: std::sync::atomic::AtomicU32::new(0),
            has_seen_present_pass: std::sync::atomic::AtomicBool::new(false),
            pso_evict_gen: std::sync::atomic::AtomicU64::new(1),
            draw_inval_epoch: std::sync::atomic::AtomicU64::new(1),
            supported_sample_counts,
            async_pipeline_compile: std::sync::atomic::AtomicBool::new(true),
            skip_draw_while_compiling: std::sync::atomic::AtomicBool::new(false),
            compiling_pipelines: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            sync_compiling_pipelines: std::sync::atomic::AtomicU64::new(0),
            gpl_fast_links: std::sync::atomic::AtomicU64::new(0),
            worker_pool: Some(BackgroundWorkerPool::new(
                std::thread::available_parallelism().map_or(1, |n| (n.get() / 8).clamp(1, 2)),
                true,
                "Ryujinx.VkWorker",
            )),
            sync_gpl_worker: Some(BackgroundWorkerPool::new(1, false, "Ryujinx.VkGplSync")),
            instance,
            entry,
        };
        // Transition all 1x1 dummy images (2D/Cube, 1D, 3D) to GENERAL and clear
        // them to black so unbound shader image/sampler slots always read zeros.
        let dummy_imgs = [
            (result.dummy.image, 6u32),
            (result.dummy.image_1d, 1u32),
            (result.dummy.image_3d, 1u32),
        ];
        let _ = result.record_batched(|cmd| {
            let clear = vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 0.0],
            };
            for (img, layers) in dummy_imgs {
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(layers);
                let barrier = vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(
                        vk::AccessFlags::TRANSFER_WRITE
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                    )
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(img)
                    .subresource_range(range);
                // SAFETY: `cmd` is recording; `img` has TRANSFER_DST usage.
                unsafe {
                    cmd_barrier(&result.device, cmd, &barrier);
                    result.device.cmd_clear_color_image(
                        cmd,
                        img,
                        vk::ImageLayout::GENERAL,
                        &clear,
                        &[range],
                    );
                }
            }
        });
        Ok(result)
    }

    /// Selects the optional device extensions to enable, gated on support, and
    /// returns their name pointers plus feature flags for swapchain, transform
    /// feedback, depth-clip control, uint8 index buffers, and robustness2.
    #[allow(clippy::too_many_lines, clippy::fn_params_excessive_bools)]
    fn select_device_extensions(
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
        headless_supported: bool,
        device_api_1_3: bool,
        device_api_1_2_plus: bool,
        want_checkpoints: bool,
    ) -> OptionalDeviceExtensions {
        // SAFETY: `physical_device` came from `instance`.
        let device_exts =
            unsafe { instance.enumerate_device_extension_properties(physical_device) }
                .unwrap_or_default();
        let swapchain =
            headless_supported && has_extension(&device_exts, ash::khr::swapchain::NAME);
        let transform_feedback = has_extension(&device_exts, ash::ext::transform_feedback::NAME);
        let depth_clip_control = has_extension(&device_exts, ash::ext::depth_clip_control::NAME);
        let uint8_index_khr = has_extension(&device_exts, ash::khr::index_type_uint8::NAME);
        let uint8_index_ext =
            !uint8_index_khr && has_extension(&device_exts, ash::ext::index_type_uint8::NAME);
        let uint8_index = uint8_index_khr || uint8_index_ext;
        let robustness2 = has_extension(&device_exts, ash::ext::robustness2::NAME);
        let custom_border_color = has_extension(&device_exts, ash::ext::custom_border_color::NAME);
        let primitive_topology_list_restart = has_extension(
            &device_exts,
            ash::ext::primitive_topology_list_restart::NAME,
        );
        let subgroup_size_control =
            !device_api_1_3 && has_extension(&device_exts, ash::ext::subgroup_size_control::NAME);
        let shader_stencil_export =
            has_extension(&device_exts, ash::ext::shader_stencil_export::NAME);
        let viewport_array2 = has_extension(&device_exts, ash::nv::viewport_array2::NAME);
        let gpl_env_allowed = gpl_enabled_by_env(std::env::var_os("RYUJINX_VK_GPL").as_deref());
        let gpl_device_exts = has_extension(&device_exts, ash::khr::pipeline_library::NAME)
            && has_extension(&device_exts, ash::ext::graphics_pipeline_library::NAME);
        if gpl_device_exts && !gpl_env_allowed {
            tracing::info!("VK_EXT_graphics_pipeline_library disabled via RYUJINX_VK_GPL");
        }
        let graphics_pipeline_library = gpl_env_allowed && gpl_device_exts;
        let extended_dynamic_state =
            has_extension(&device_exts, ash::ext::extended_dynamic_state::NAME);
        let extended_dynamic_state2 =
            has_extension(&device_exts, ash::ext::extended_dynamic_state2::NAME);
        let extended_dynamic_state3 =
            has_extension(&device_exts, ash::ext::extended_dynamic_state3::NAME);
        let vertex_input_dynamic_state =
            has_extension(&device_exts, ash::ext::vertex_input_dynamic_state::NAME);
        let dynamic_rendering_khr = !device_api_1_3
            && device_api_1_2_plus
            && has_extension(&device_exts, ash::khr::dynamic_rendering::NAME);
        let dynamic_rendering_unused_attachments = has_extension(
            &device_exts,
            vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME,
        );
        let memory_budget = has_extension(&device_exts, ash::ext::memory_budget::NAME);
        // Disable `VK_KHR_push_descriptor` on macOS/MoltenVK so Set 0 uses a
        // standard `VkDescriptorSet` backed by Metal Argument Buffers (collapsing
        // 15-32 raw `[[buffer(k)]]` slots into 1 argument buffer slot and preventing
        // SPIRV-Cross auxiliary buffers like `spvEmulatedReversedDepthViewportMask`
        // from colliding with UBO bindings on non-Apple GPUs like AMD Polaris).
        let push_descriptor = !cfg!(target_os = "macos")
            && has_extension(&device_exts, ash::khr::push_descriptor::NAME);
        let formats_4444 = has_extension(&device_exts, c"VK_EXT_4444_formats");
        let vertex_attribute_divisor =
            has_extension(&device_exts, c"VK_EXT_vertex_attribute_divisor");
        let provoking_vertex = has_extension(&device_exts, c"VK_EXT_provoking_vertex");
        let line_rasterization = has_extension(&device_exts, c"VK_EXT_line_rasterization");
        let conditional_rendering =
            has_extension(&device_exts, ash::ext::conditional_rendering::NAME);
        let diagnostic_checkpoints = want_checkpoints
            && has_extension(&device_exts, ash::nv::device_diagnostic_checkpoints::NAME);
        let external_memory_host =
            has_extension(&device_exts, ash::ext::external_memory_host::NAME);
        let format_feature_flags2 =
            !device_api_1_3 && has_extension(&device_exts, c"VK_KHR_format_feature_flags2");
        let pipeline_creation_cache_control = !device_api_1_3
            && has_extension(
                &device_exts,
                ash::ext::pipeline_creation_cache_control::NAME,
            );
        let shader_demote_to_helper_invocation = !device_api_1_3
            && has_extension(
                &device_exts,
                ash::ext::shader_demote_to_helper_invocation::NAME,
            );
        let image_format_list =
            !device_api_1_2_plus && has_extension(&device_exts, ash::khr::image_format_list::NAME);
        // VUID-VkDeviceCreateInfo-pProperties-04451: if `VK_KHR_portability_subset`
        // is advertised by the physical device, it must be enabled at device creation.
        let portability_subset = has_extension(&device_exts, ash::khr::portability_subset::NAME);
        let mut ptrs = Vec::new();
        if swapchain {
            ptrs.push(ash::khr::swapchain::NAME.as_ptr());
        }
        if transform_feedback {
            ptrs.push(ash::ext::transform_feedback::NAME.as_ptr());
        }
        if depth_clip_control {
            ptrs.push(ash::ext::depth_clip_control::NAME.as_ptr());
        }
        if uint8_index_khr {
            ptrs.push(ash::khr::index_type_uint8::NAME.as_ptr());
        } else if uint8_index_ext {
            ptrs.push(ash::ext::index_type_uint8::NAME.as_ptr());
        }
        if robustness2 {
            ptrs.push(ash::ext::robustness2::NAME.as_ptr());
        }
        if custom_border_color {
            ptrs.push(ash::ext::custom_border_color::NAME.as_ptr());
        }
        if primitive_topology_list_restart {
            ptrs.push(ash::ext::primitive_topology_list_restart::NAME.as_ptr());
        }
        if subgroup_size_control {
            ptrs.push(ash::ext::subgroup_size_control::NAME.as_ptr());
        }
        if shader_stencil_export {
            ptrs.push(ash::ext::shader_stencil_export::NAME.as_ptr());
        }
        if viewport_array2 {
            ptrs.push(ash::nv::viewport_array2::NAME.as_ptr());
        }
        if graphics_pipeline_library {
            ptrs.push(ash::khr::pipeline_library::NAME.as_ptr());
            ptrs.push(ash::ext::graphics_pipeline_library::NAME.as_ptr());
        }
        if extended_dynamic_state {
            ptrs.push(ash::ext::extended_dynamic_state::NAME.as_ptr());
        }
        if extended_dynamic_state2 {
            ptrs.push(ash::ext::extended_dynamic_state2::NAME.as_ptr());
        }
        if extended_dynamic_state3 {
            ptrs.push(ash::ext::extended_dynamic_state3::NAME.as_ptr());
        }
        if vertex_input_dynamic_state {
            ptrs.push(ash::ext::vertex_input_dynamic_state::NAME.as_ptr());
        }
        if dynamic_rendering_khr {
            ptrs.push(ash::khr::dynamic_rendering::NAME.as_ptr());
        }
        if dynamic_rendering_unused_attachments {
            ptrs.push(vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME.as_ptr());
        }
        if memory_budget {
            ptrs.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        if push_descriptor {
            ptrs.push(ash::khr::push_descriptor::NAME.as_ptr());
        }
        if formats_4444 {
            ptrs.push(c"VK_EXT_4444_formats".as_ptr());
        }
        if vertex_attribute_divisor {
            ptrs.push(c"VK_EXT_vertex_attribute_divisor".as_ptr());
        }
        if provoking_vertex {
            ptrs.push(c"VK_EXT_provoking_vertex".as_ptr());
        }
        if line_rasterization {
            ptrs.push(c"VK_EXT_line_rasterization".as_ptr());
        }
        if diagnostic_checkpoints {
            ptrs.push(ash::nv::device_diagnostic_checkpoints::NAME.as_ptr());
        }
        if conditional_rendering {
            ptrs.push(ash::ext::conditional_rendering::NAME.as_ptr());
        }
        if external_memory_host {
            ptrs.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        if format_feature_flags2 {
            ptrs.push(c"VK_KHR_format_feature_flags2".as_ptr());
        }
        if pipeline_creation_cache_control {
            ptrs.push(ash::ext::pipeline_creation_cache_control::NAME.as_ptr());
        }
        if shader_demote_to_helper_invocation {
            ptrs.push(ash::ext::shader_demote_to_helper_invocation::NAME.as_ptr());
        }
        if image_format_list {
            ptrs.push(ash::khr::image_format_list::NAME.as_ptr());
        }
        if portability_subset {
            ptrs.push(ash::khr::portability_subset::NAME.as_ptr());
        }
        OptionalDeviceExtensions {
            ptrs,
            swapchain,
            transform_feedback,
            depth_clip_control,
            uint8_index,
            robustness2,
            custom_border_color,
            primitive_topology_list_restart,
            subgroup_size_control,
            shader_stencil_export,
            viewport_array2,
            graphics_pipeline_library,
            extended_dynamic_state,
            extended_dynamic_state2,
            extended_dynamic_state3,
            vertex_input_dynamic_state,
            dynamic_rendering_khr,
            dynamic_rendering_unused_attachments,
            memory_budget,
            push_descriptor,
            formats_4444,
            vertex_attribute_divisor,
            provoking_vertex,
            line_rasterization,
            conditional_rendering,
            external_memory_host,
            format_feature_flags2,
            pipeline_creation_cache_control,
            shader_demote_to_helper_invocation,
            image_format_list,
            diagnostic_checkpoints,
            portability_subset,
        }
    }

    /// Builds the enabled `PhysicalDeviceFeatures` for the counter-query pools
    /// and core graphics features (independent blend, geometry/tessellation,
    /// multi-viewport, compressed formats, storage images/atomics, indirect draws),
    /// gated on physical-device support.
    fn counter_query_features(
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
        tf_supported: bool,
        queue_can_sparse: bool,
    ) -> (vk::PhysicalDeviceFeatures, CounterCapabilities) {
        // SAFETY: `physical_device` came from `instance`.
        let supported = unsafe { instance.get_physical_device_features(physical_device) };
        let pipeline_statistics = supported.pipeline_statistics_query != 0;
        let occlusion_precise = supported.occlusion_query_precise != 0;
        let transform_feedback_queries =
            tf_supported && Self::probe_transform_feedback_queries(instance, physical_device);
        let enable_sparse_binding = queue_can_sparse && supported.sparse_binding != 0;
        let enable_sparse_buf = enable_sparse_binding
            && supported.sparse_residency_buffer != 0
            && supported.sparse_residency_aliased != 0;
        let enable_sparse_img2d = enable_sparse_binding && supported.sparse_residency_image2_d != 0;
        let enable_sparse_aliased =
            enable_sparse_binding && supported.sparse_residency_aliased != 0;
        let features = vk::PhysicalDeviceFeatures::default()
            .sparse_binding(enable_sparse_buf || enable_sparse_img2d)
            .sparse_residency_buffer(enable_sparse_buf)
            .sparse_residency_image2_d(enable_sparse_img2d)
            .sparse_residency_aliased(enable_sparse_aliased)
            .robust_buffer_access(supported.robust_buffer_access != 0)
            .occlusion_query_precise(occlusion_precise)
            .pipeline_statistics_query(pipeline_statistics)
            .independent_blend(supported.independent_blend != 0)
            .geometry_shader(supported.geometry_shader != 0)
            .tessellation_shader(supported.tessellation_shader != 0)
            .multi_viewport(supported.multi_viewport != 0)
            .dual_src_blend(supported.dual_src_blend != 0)
            .image_cube_array(supported.image_cube_array != 0)
            .sample_rate_shading(supported.sample_rate_shading != 0)
            .multi_draw_indirect(supported.multi_draw_indirect != 0)
            .draw_indirect_first_instance(supported.draw_indirect_first_instance != 0)
            .full_draw_index_uint32(supported.full_draw_index_uint32 != 0)
            .fragment_stores_and_atomics(supported.fragment_stores_and_atomics != 0)
            .vertex_pipeline_stores_and_atomics(supported.vertex_pipeline_stores_and_atomics != 0)
            .shader_storage_image_extended_formats(
                supported.shader_storage_image_extended_formats != 0,
            )
            .shader_storage_image_read_without_format(
                supported.shader_storage_image_read_without_format != 0,
            )
            .shader_storage_image_write_without_format(
                supported.shader_storage_image_write_without_format != 0,
            )
            .shader_image_gather_extended(supported.shader_image_gather_extended != 0)
            .shader_clip_distance(supported.shader_clip_distance != 0)
            .shader_cull_distance(supported.shader_cull_distance != 0)
            .shader_float64(supported.shader_float64 != 0)
            .shader_int64(supported.shader_int64 != 0)
            .shader_int16(supported.shader_int16 != 0)
            .depth_bounds(supported.depth_bounds != 0)
            .shader_tessellation_and_geometry_point_size(
                supported.shader_tessellation_and_geometry_point_size != 0,
            )
            .shader_storage_image_multisample(supported.shader_storage_image_multisample != 0)
            .shader_uniform_buffer_array_dynamic_indexing(
                supported.shader_uniform_buffer_array_dynamic_indexing != 0,
            )
            .shader_storage_buffer_array_dynamic_indexing(
                supported.shader_storage_buffer_array_dynamic_indexing != 0,
            )
            .shader_sampled_image_array_dynamic_indexing(
                supported.shader_sampled_image_array_dynamic_indexing != 0,
            )
            .shader_storage_image_array_dynamic_indexing(
                supported.shader_storage_image_array_dynamic_indexing != 0,
            )
            .texture_compression_bc(supported.texture_compression_bc != 0)
            .texture_compression_etc2(supported.texture_compression_etc2 != 0)
            .texture_compression_astc_ldr(supported.texture_compression_astc_ldr != 0)
            // Enable depth-bias clamping (mirrors C# `VulkanInitialization`), so a
            // non-zero `depthBiasClamp` from `set_depth_bias` is valid to use.
            .depth_bias_clamp(supported.depth_bias_clamp != 0)
            // Enable depth clamping (mirrors C# `VulkanInitialization`), so
            // `set_depth_clamp(true)` -> `depthClampEnable` is valid to use.
            .depth_clamp(supported.depth_clamp != 0)
            // Enable logic ops (mirrors C# `VulkanInitialization`), so
            // `set_logic_op_state(true, ..)` -> `logicOpEnable` is valid to use.
            .logic_op(supported.logic_op != 0)
            // Enable alpha-to-one when supported so `set_multisample_state`
            // may set `alphaToOneEnable`.
            .alpha_to_one(supported.alpha_to_one != 0)
            // Enable non-solid fill modes (mirrors C# `VulkanInitialization`), so
            // `set_polygon_mode` may select `LINE`/`POINT` polygon modes.
            .fill_mode_non_solid(supported.fill_mode_non_solid != 0)
            // Enable wide lines, so `set_line_parameters` may use a line width > 1.
            .wide_lines(supported.wide_lines != 0)
            // Enable sampler anisotropy (mirrors C# `VulkanInitialization`), so a
            // sampler may set `anisotropyEnable` with `maxAnisotropy > 1`.
            .sampler_anisotropy(supported.sampler_anisotropy != 0);
        let caps = CounterCapabilities {
            pipeline_statistics,
            occlusion_precise,
            transform_feedback_queries,
        };
        (features, caps)
    }

    /// Whether the device supports transform-feedback-stream queries, read from
    /// the `transformFeedbackQueries` field of the transform-feedback properties
    /// (mirrors C# `VulkanRenderer` reading `propertiesTransformFeedback`). The
    /// caller must only invoke this when the transform-feedback extension is
    /// present (the property struct is otherwise unpopulated).
    fn probe_transform_feedback_queries(
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
    ) -> bool {
        let mut tf_props = vk::PhysicalDeviceTransformFeedbackPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut tf_props);
        // SAFETY: `physical_device` came from `instance`; `props` (with the
        // chained transform-feedback struct) outlives the call.
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props) };
        tf_props.transform_feedback_queries != 0
    }

    /// Select a physical device with a graphics+compute queue. Prefers a discrete
    /// GPU; when `present_probe` is set, a device whose graphics queue can present
    /// to that surface is preferred above all (so the swapchain path is usable).
    /// Returns `(device, queue_family_index, name)`.
    fn select_device(
        instance: &Instance,
        present_probe: Option<(&ash::khr::surface::Instance, vk::SurfaceKHR)>,
    ) -> Result<(vk::PhysicalDevice, u32, String), VulkanError> {
        // SAFETY: a valid instance; the returned handles are owned by it.
        let devices = unsafe { instance.enumerate_physical_devices() }?;

        // Best candidate as `(device, family, name, can_present, is_discrete)`.
        let mut best: Option<(vk::PhysicalDevice, u32, String, bool, bool)> = None;

        for pdevice in devices {
            // SAFETY: `pdevice` came from this instance.
            let props = unsafe { instance.get_physical_device_properties(pdevice) };
            // SAFETY: as above.
            let families = unsafe { instance.get_physical_device_queue_family_properties(pdevice) };

            let Some(family) = families.iter().position(|f| {
                f.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            }) else {
                continue;
            };
            let Ok(family) = u32::try_from(family) else {
                continue;
            };

            let name = device_name(&props.device_name);
            let is_discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            let can_present = present_probe.is_some_and(|(sf, surface)| {
                // SAFETY: `pdevice`/`surface` belong to this instance.
                unsafe { sf.get_physical_device_surface_support(pdevice, family, surface) }
                    .unwrap_or(false)
            });

            // Present capability dominates (it is only set when requested), then
            // discreteness.
            let take = match &best {
                None => true,
                Some((_, _, _, best_present, best_discrete)) => {
                    match (can_present, *best_present) {
                        (true, false) => true,
                        (false, true) => false,
                        _ => is_discrete && !best_discrete,
                    }
                }
            };
            if take {
                best = Some((pdevice, family, name, can_present, is_discrete));
            }
        }

        best.map(|(d, q, n, _, _)| (d, q, n))
            .ok_or(VulkanError::NoSuitableDevice)
    }

    /// Optimal `gpu_allocator::MemoryLocation` for persistently-mapped GPU buffers
    /// and staging rings: prefers `GpuToCpu` (`HOST_VISIBLE | HOST_COHERENT |
    /// HOST_CACHED`) on unified-LLC iGPUs and small-BAR / low-VRAM discrete GPUs
    /// (avoiding uncached WC CPU reads and 246 MiB BAR exhaustion), and `CpuToGpu`
    /// on large-ReBAR discrete GPUs.
    #[inline]
    #[must_use]
    pub(crate) const fn host_buffer_location(&self) -> gpu_allocator::MemoryLocation {
        if self.prefer_cached_host_buffers {
            gpu_allocator::MemoryLocation::GpuToCpu
        } else {
            gpu_allocator::MemoryLocation::CpuToGpu
        }
    }

    /// True when [`Self::host_buffer_location`] backs buffers with `HOST_CACHED`
    /// write-back memory (fast CPU reads without uncached WC stalls).
    #[inline]
    #[must_use]
    pub(crate) const fn host_buffers_are_cached(&self) -> bool {
        self.prefer_cached_host_buffers
    }

    /// True when the CPU can read and write every guest buffer that is not sparse
    /// directly, and fast: they are all in cached host memory. That is so on GPUs with
    /// unified memory.
    #[inline]
    #[must_use]
    pub(crate) const fn all_buffers_are_host_visible(&self) -> bool {
        self.prefer_cached_host_buffers && !self.guest_buffers_in_vram
    }

    /// Whether this is an Intel GPU.
    #[inline]
    #[must_use]
    pub(crate) const fn is_intel(&self) -> bool {
        self.is_intel
    }

    /// The selected device's human-readable name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// The graphics+compute queue family index.
    #[must_use]
    pub const fn queue_family_index(&self) -> u32 {
        self.queue_family_index
    }

    /// Wait until every queue of the device is idle.
    ///
    /// `vkDeviceWaitIdle` accesses all queues, so no other thread may use one meanwhile.
    /// This takes the recorder lock, which guards the graphics queue, and then the lock of
    /// the transfer queue, always in this order. The caller must not hold either of them.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if the driver call fails, such as on a lost device.
    pub fn wait_idle(&self) -> Result<(), VulkanError> {
        let _graphics_queue = self.recorder.lock();
        let _transfer_queue = self.transfer_queue.as_ref().map(|(_, _, lock)| lock.lock());
        // SAFETY: the guards keep both queues of the device unused.
        unsafe { self.device.device_wait_idle() }
            .inspect_err(|&err| self.note_device_lost(err, "device_wait_idle"))?;
        Ok(())
    }

    /// The queue families that device-local buffers are shared between, if there is more
    /// than one. Sharing them spares transfer-queue reads the ownership transfers, which
    /// the graphics queue would have to take part in.
    fn shared_buffer_families(&self) -> Option<[u32; 2]> {
        self.transfer_queue
            .as_ref()
            .map(|&(_, family, _)| family)
            .filter(|&family| family != self.queue_family_index)
            .map(|family| [self.queue_family_index, family])
    }

    /// Whether the device supports native `vkQueueBindSparse` buffers (`<= 64 KiB` alignment).
    #[must_use]
    pub(crate) const fn sparse_buffer_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::SPARSE_BUFFER)
    }

    /// Whether the device supports native 2D sparse virtual images (`sparseResidencyImage2D`).
    #[must_use]
    pub(crate) const fn sparse_image_2d_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::SPARSE_IMAGE_2D)
    }

    /// The logical device.
    #[must_use]
    pub const fn device(&self) -> &Device {
        &self.device
    }

    /// Whether the device supports transform feedback (`VK_EXT_transform_feedback`
    /// enabled). Buffers used as feedback targets need its usage bit.
    #[must_use]
    pub(crate) const fn transform_feedback_supported(&self) -> bool {
        self.transform_feedback.is_some()
    }

    /// Whether pipeline-statistics queries (the `PrimitivesGenerated` counter)
    /// are enabled.
    #[must_use]
    pub(crate) const fn pipeline_statistics_supported(&self) -> bool {
        self.counter_caps.pipeline_statistics
    }

    /// Whether transform-feedback-stream queries (the
    /// `TransformFeedbackPrimitivesWritten` counter) are supported.
    #[must_use]
    pub(crate) const fn transform_feedback_queries_supported(&self) -> bool {
        self.counter_caps.transform_feedback_queries
    }

    /// Whether precise occlusion queries (exact sample counts) are enabled.
    #[must_use]
    pub(crate) const fn occlusion_query_precise_supported(&self) -> bool {
        self.counter_caps.occlusion_precise
    }

    /// Whether the `depthClamp` device feature is enabled, so a draw may request
    /// `depthClampEnable` (`set_depth_clamp`).
    #[must_use]
    pub(crate) const fn depth_clamp_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::DEPTH_CLAMP)
    }

    /// Whether the `logicOp` device feature is enabled, so a draw may request
    /// `logicOpEnable` (`set_logic_op_state`).
    #[must_use]
    pub(crate) const fn logic_op_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::LOGIC_OP)
    }

    /// Whether the `alphaToOne` device feature is enabled, so a draw may request
    /// `alphaToOneEnable` (`set_multisample_state`).
    #[must_use]
    pub(crate) const fn alpha_to_one_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::ALPHA_TO_ONE)
    }

    /// Whether the `fillModeNonSolid` device feature is enabled, so a draw may
    /// select a `LINE`/`POINT` polygon mode (`set_polygon_mode`).
    #[must_use]
    pub(crate) const fn fill_mode_non_solid_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::FILL_MODE_NON_SOLID)
    }

    /// Whether the `wideLines` device feature is enabled, so a draw may set a line
    /// width greater than 1 (`set_line_parameters`).
    #[must_use]
    pub(crate) const fn wide_lines_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::WIDE_LINES)
    }

    /// Whether `VK_EXT_depth_clip_control` is enabled, so a draw may select the
    /// `[-1, 1]` clip depth range (`set_depth_mode`).
    #[must_use]
    pub(crate) const fn depth_clip_control_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::DEPTH_CLIP_CONTROL)
    }

    /// Whether the `samplerAnisotropy` device feature is enabled, so a sampler may
    /// enable anisotropic filtering.
    #[must_use]
    pub(crate) const fn sampler_anisotropy_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::SAMPLER_ANISOTROPY)
    }

    /// Whether Vulkan 1.2 `samplerMirrorClampToEdge` is enabled.
    #[must_use]
    pub(crate) const fn sampler_mirror_clamp_to_edge_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::SAMPLER_MIRROR_CLAMP_TO_EDGE)
    }

    /// Whether `VK_EXT_custom_border_color` (`customBorderColors` +
    /// `customBorderColorWithoutFormat`) is enabled.
    #[must_use]
    pub(crate) const fn custom_border_color_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::CUSTOM_BORDER_COLOR)
    }

    /// Whether `VK_EXT_primitive_topology_list_restart` (`primitiveTopologyListRestart`)
    /// is enabled, allowing primitive restart on list topologies (`TRIANGLE_LIST`, etc.).
    #[must_use]
    pub(crate) const fn primitive_topology_list_restart_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::PRIMITIVE_TOPOLOGY_LIST_RESTART)
    }

    /// Whether `VK_EXT_primitive_topology_list_restart` (`primitiveTopologyPatchListRestart`)
    /// is enabled, allowing primitive restart on `PATCH_LIST` topologies.
    #[must_use]
    pub(crate) const fn primitive_topology_patch_list_restart_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::PRIMITIVE_TOPOLOGY_PATCH_LIST_RESTART)
    }

    /// Maximum anisotropy supported by the physical device (`>= 1.0`).
    #[must_use]
    pub(crate) const fn max_sampler_anisotropy(&self) -> f32 {
        self.max_sampler_anisotropy
    }

    /// Maximum absolute sampler LOD bias supported by the physical device.
    #[must_use]
    pub(crate) const fn max_sampler_lod_bias(&self) -> f32 {
        self.max_sampler_lod_bias
    }

    /// Whether `independentBlend` is enabled (per-attachment MRT blend states).
    #[must_use]
    pub(crate) const fn independent_blend_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::INDEPENDENT_BLEND)
    }

    /// Whether `dualSrcBlend` is enabled (dual-source blend factors on attachment 0).
    #[must_use]
    pub(crate) const fn dual_src_blend_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::DUAL_SRC_BLEND)
    }

    /// Whether `VK_KHR_index_type_uint8` or `VK_EXT_index_type_uint8` is enabled.
    #[must_use]
    pub(crate) const fn index_type_uint8_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::INDEX_TYPE_UINT8)
    }

    /// Whether Vulkan 1.2 `drawIndirectCount` is enabled.
    #[must_use]
    pub(crate) const fn draw_indirect_count_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::DRAW_INDIRECT_COUNT)
    }

    /// Whether Vulkan 1.2 `bufferDeviceAddress` is enabled.
    #[must_use]
    pub(crate) const fn buffer_device_address_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::BUFFER_DEVICE_ADDRESS)
    }

    /// Whether Vulkan 1.2 sampled + storage image array non-uniform indexing is enabled.
    #[must_use]
    pub(crate) const fn shader_non_uniform_indexing_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::SHADER_NON_UNIFORM_INDEXING)
    }

    /// Whether Vulkan 1.2 descriptor indexing `UpdateAfterBind` is enabled for
    /// large descriptor arrays (required on Intel GPUs whose non-UAB per-stage
    /// sampler/image limits are 64/200).
    #[must_use]
    pub(crate) const fn descriptor_update_after_bind_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::DESCRIPTOR_UPDATE_AFTER_BIND)
    }

    /// Global `UPDATE_AFTER_BIND` descriptor budget across all live pools.
    pub(crate) const fn max_uab_descriptors_in_all_pools(&self) -> u64 {
        self.max_uab_descriptors_in_all_pools
    }

    /// The checkpoint recorder, if `RYUJINX_GPU_CHECKPOINTS` enabled it.
    pub(crate) const fn checkpoints(&self) -> Option<&GpuCheckpoints> {
        self.checkpoints.as_ref()
    }

    /// Record a checkpoint before commands of `kind` that use the shader program
    /// `program_id` (0 for none), if checkpoints are enabled.
    ///
    /// # Safety
    ///
    /// `cmd` must be a recording command buffer of this device.
    #[inline]
    pub(crate) unsafe fn checkpoint(
        &self,
        cmd: vk::CommandBuffer,
        kind: CheckpointKind,
        program_id: u64,
    ) {
        if let Some(checkpoints) = &self.checkpoints {
            // SAFETY: per the function contract.
            unsafe { checkpoints.mark(cmd, kind, program_id) };
        }
    }

    /// If `err` says that the device is lost, remember that and log the checkpoints that
    /// the GPU reached. `context` names the call that failed.
    pub(crate) fn note_device_lost(&self, err: vk::Result, context: &str) {
        if err == vk::Result::ERROR_DEVICE_LOST {
            self.device_lost
                .store(true, std::sync::atomic::Ordering::Release);
            if let Some(checkpoints) = &self.checkpoints {
                // SAFETY: the driver just reported the device as lost.
                unsafe { checkpoints.report_device_lost(self.queue, context) };
            }
        }
    }

    /// Whether a driver call reported the device as lost.
    #[must_use]
    pub(crate) fn is_device_lost(&self) -> bool {
        self.device_lost.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Wait for the GPU with `wait`, which gets a timeout in nanoseconds to pass on to the
    /// driver and is called again if that runs out. `context` names the driver call.
    ///
    /// Without a limit, a thread can stay in the driver for minutes after the GPU hung,
    /// even if another one was already told that the device is lost.
    pub(crate) fn wait_for_gpu(
        &self,
        context: &str,
        wait: impl FnMut(u64) -> Result<(), vk::Result>,
    ) -> Result<(), vk::Result> {
        self.wait_for_gpu_sub(context, None, wait)
    }

    /// Like [`Self::wait_for_gpu`], with an optional `target_sub` reported on timeout warnings.
    fn wait_for_gpu_sub(
        &self,
        context: &str,
        target_sub: Option<u64>,
        mut wait: impl FnMut(u64) -> Result<(), vk::Result>,
    ) -> Result<(), vk::Result> {
        let started = std::time::Instant::now();
        let mut warned = false;
        loop {
            match wait(GPU_WAIT_SLICE_NS) {
                Err(vk::Result::TIMEOUT) => {}
                result => {
                    return result.inspect_err(|&err| self.note_device_lost(err, context));
                }
            }
            if self.is_device_lost() || self.is_shutting_down() {
                return Err(vk::Result::ERROR_DEVICE_LOST);
            }
            if !warned && started.elapsed() >= GPU_WAIT_WARNING {
                warned = true;
                let retired_sub = if self.timeline_sem == vk::Semaphore::null() {
                    self.retired_submission_id_fast()
                } else {
                    // SAFETY: `timeline_sem` is a live Vulkan 1.2 timeline semaphore and
                    // `get_semaphore_counter_value` is thread-safe.
                    unsafe { self.device.get_semaphore_counter_value(self.timeline_sem) }
                        .unwrap_or_else(|_| self.retired_submission_id_fast())
                };
                let target = target_sub.unwrap_or_else(|| self.current_submission_id_fast());
                if let Some(checkpoints) = &self.checkpoints {
                    checkpoints.report_timeout(context, retired_sub, target);
                } else {
                    tracing::warn!(
                        target: "gpu",
                        "The GPU has not finished its work for {} s ({context}, retired_sub={retired_sub}, target_sub={target}). It may hang; RYUJINX_GPU_CHECKPOINTS=1 logs the command it stopped at.",
                        GPU_WAIT_WARNING.as_secs()
                    );
                }
            }
        }
    }

    /// The `VK_EXT_conditional_rendering` command loader, if enabled.
    #[must_use]
    pub(crate) const fn conditional_rendering_loader(
        &self,
    ) -> Option<&ash::ext::conditional_rendering::Device> {
        self.conditional_rendering.as_ref()
    }

    /// Required subgroup size pinned on compute pipelines (`Some(32)` when
    /// `VK_EXT_subgroup_size_control` supports 32-lane compute subgroups).
    #[must_use]
    pub(crate) const fn compute_required_subgroup_size(&self) -> Option<u32> {
        self.compute_required_subgroup_size
    }

    /// Maximum workgroup subgroups when `computeFullSubgroups` is enabled on this device.
    #[must_use]
    pub(crate) const fn compute_full_subgroups_max_subgroups(&self) -> Option<u32> {
        self.compute_full_subgroups_max_subgroups
    }

    /// Whether Vulkan 1.2 `descriptorBindingPartiallyBound` is enabled.
    #[must_use]
    pub(crate) const fn descriptor_partially_bound_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::DESCRIPTOR_PARTIALLY_BOUND)
    }

    /// Whether Vulkan 1.2 `descriptorBindingVariableDescriptorCount` and
    /// `runtimeDescriptorArray` are both enabled.
    #[must_use]
    pub(crate) const fn descriptor_variable_count_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::DESCRIPTOR_VARIABLE_COUNT)
    }

    /// Whether `VK_EXT_shader_stencil_export` is enabled on this device.
    #[must_use]
    pub(crate) const fn shader_stencil_export_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::SHADER_STENCIL_EXPORT)
    }

    /// Whether `VK_EXT_graphics_pipeline_library` (+ `VK_KHR_pipeline_library`)
    /// is enabled on this logical device.
    #[must_use]
    pub const fn graphics_pipeline_library_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::GRAPHICS_PIPELINE_LIBRARY)
    }

    /// Whether pipelines can be looked up in the driver's caches without compiling the
    /// missing ones (`pipelineCreationCacheControl`).
    #[cfg(test)]
    pub(crate) const fn pipeline_creation_cache_control_supported(&self) -> bool {
        self.pipeline_creation_cache_control
    }

    /// Whether the physical device reports fast GPL pipeline linking.
    #[must_use]
    pub const fn gpl_fast_linking_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::GPL_FAST_LINKING)
    }

    /// Whether `VK_EXT_extended_dynamic_state` (EDS1) is enabled.
    #[must_use]
    pub const fn extended_dynamic_state_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::EXTENDED_DYNAMIC_STATE)
    }

    /// Whether `VK_EXT_extended_dynamic_state2` (EDS2) is enabled.
    #[must_use]
    pub const fn extended_dynamic_state2_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::EXTENDED_DYNAMIC_STATE2)
    }

    /// Whether `VK_EXT_vertex_input_dynamic_state` (VIDS) is enabled.
    #[must_use]
    pub const fn vertex_input_dynamic_state_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::VERTEX_INPUT_DYNAMIC_STATE)
    }

    /// Whether EDS2 `extendedDynamicState2LogicOp` is enabled.
    #[must_use]
    pub const fn eds2_logic_op_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::EDS2_LOGIC_OP)
    }

    /// Whether EDS2 `extendedDynamicState2PatchControlPoints` is enabled.
    #[must_use]
    pub const fn eds2_patch_control_points_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::EDS2_PATCH_CONTROL_POINTS)
    }

    /// Whether EDS3 `dynamicPrimitiveTopologyUnrestricted` is supported.
    #[must_use]
    pub const fn dynamic_primitive_topology_unrestricted(&self) -> bool {
        self.features
            .contains(DeviceFeatures::DYNAMIC_PRIMITIVE_TOPOLOGY_UNRESTRICTED)
    }

    /// Whether Vulkan 1.3 core `dynamicRendering` or `VK_KHR_dynamic_rendering` is enabled.
    #[must_use]
    pub const fn dynamic_rendering_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::DYNAMIC_RENDERING)
    }

    /// Whether `VK_EXT_dynamic_rendering_unused_attachments` is enabled.
    #[must_use]
    pub const fn dynamic_rendering_unused_attachments_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS)
    }

    /// Whether Vulkan 1.3 core `synchronization2` is enabled.
    #[must_use]
    pub const fn synchronization2_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::SYNCHRONIZATION2)
    }

    /// Whether images can be created with a `VkImageFormatListCreateInfo`.
    #[must_use]
    pub const fn supports_image_format_list(&self) -> bool {
        self.features.contains(DeviceFeatures::IMAGE_FORMAT_LIST)
    }

    /// Whether to limit images to the view formats they need.
    #[must_use]
    pub(crate) fn limits_view_formats(&self) -> bool {
        self.supports_image_format_list() && image_format_list_enabled()
    }

    /// Per-feature bitmask of enabled `VK_EXT_extended_dynamic_state3` states.
    #[must_use]
    pub(crate) const fn eds3_features(&self) -> Eds3Features {
        self.eds3_features
    }

    /// Bundled dynamic-state and core raster/blend capabilities for PSO caching
    /// and draw-time emission.
    #[must_use]
    pub(crate) const fn dynamic_state_caps(&self) -> DynamicStateCaps {
        DynamicStateCaps {
            eds1: self.extended_dynamic_state_supported(),
            eds2: self.extended_dynamic_state2_supported(),
            eds2_logic_op: self.eds2_logic_op_supported(),
            eds2_patch_control_points: self.eds2_patch_control_points_supported(),
            vids: self.vertex_input_dynamic_state_supported(),
            dynamic_topology_unrestricted: self.dynamic_primitive_topology_unrestricted(),
            eds3: self.eds3_features(),
            wide_lines: self.wide_lines_supported(),
            depth_clamp: self.depth_clamp_supported(),
            depth_clip_control: self.depth_clip_control_supported(),
            logic_op: self.logic_op_supported(),
            alpha_to_one: self.alpha_to_one_supported(),
            independent_blend: self.independent_blend_supported(),
            dual_src_blend: self.dual_src_blend_supported(),
        }
    }

    /// Physical-device `maxVertexInputBindingStride` limit.
    #[allow(dead_code)] // Cross-worker contract for W6G dynamic VIDS draw emission.
    #[must_use]
    pub(crate) const fn max_vertex_input_binding_stride(&self) -> u32 {
        self.max_vertex_input_binding_stride
    }

    /// Minimum vertex input binding stride alignment required by
    /// `VK_KHR_portability_subset` (`1` on conformant Vulkan and Apple Silicon;
    /// `4` on non-Apple macOS Metal GPUs like AMD Polaris and Intel Macs).
    #[inline]
    #[must_use]
    pub const fn min_vertex_input_binding_stride_alignment(&self) -> u32 {
        self.min_vb_stride_alignment
    }

    /// Whether `VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN` is supported natively by
    /// the physical device (`true` on conformant Vulkan; queried from
    /// `VK_KHR_portability_subset::triangleFans` on portability drivers such as
    /// `MoltenVK`).
    #[inline]
    #[must_use]
    pub(crate) const fn supports_triangle_fan(&self) -> bool {
        self.supports_triangle_fan
    }

    /// Whether the physical device supports
    /// `VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT` for creating
    /// uncompressed raw-texel views over compressed 2D block images.
    #[inline]
    #[must_use]
    pub const fn supports_block_texel_view_compatible(&self) -> bool {
        self.block_texel_view_compatible_supported
    }

    /// Physical-device `maxTessellationPatchSize` limit (`>= 1`).
    #[allow(dead_code)] // Cross-worker contract for W6G dynamic patch control points.
    #[must_use]
    pub(crate) const fn max_tessellation_patch_size(&self) -> u32 {
        self.max_tessellation_patch_size
    }

    /// Whether `format` supports `VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT`
    /// under optimal tiling (lock-free cached for core formats `0..256`).
    #[allow(dead_code)] // Cross-worker contract for W6G VUID-07470 dynamic blend masking.
    #[must_use]
    pub(crate) fn format_supports_color_blend(&self, format: vk::Format) -> bool {
        if format == vk::Format::UNDEFINED {
            return false;
        }
        let raw = format.as_raw();
        if let Ok(idx) = usize::try_from(raw) {
            if idx < self.format_blend_cache.len() {
                let cached =
                    self.format_blend_cache[idx].load(std::sync::atomic::Ordering::Relaxed);
                if cached != 0 {
                    return cached == 2;
                }
                let supported = self
                    .optimal_tiling_features(format)
                    .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND);
                self.format_blend_cache[idx].store(
                    if supported { 2 } else { 1 },
                    std::sync::atomic::Ordering::Relaxed,
                );
                return supported;
            }
        }
        self.optimal_tiling_features(format)
            .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND)
    }

    /// Begin a dynamic rendering pass (`vkCmdBeginRendering` on Vulkan 1.3 or
    /// `vkCmdBeginRenderingKHR` on Vulkan 1.2 + `VK_KHR_dynamic_rendering`).
    ///
    /// # Safety
    ///
    /// `cmd` must be in the recording state outside any render pass, `info` must
    /// satisfy all Vulkan dynamic rendering VUIDs, and
    /// [`Self::dynamic_rendering_supported`] must be true.
    #[allow(dead_code)] // Cross-worker contract for W6G dynamic rendering recorder.
    pub(crate) unsafe fn cmd_begin_rendering(
        &self,
        cmd: vk::CommandBuffer,
        info: &vk::RenderingInfo<'_>,
    ) {
        if self.dynamic_rendering_core {
            // SAFETY: caller guarantees valid recording state and VUIDs; Vulkan 1.3 dynamicRendering enabled.
            unsafe { self.device.cmd_begin_rendering(cmd, info) };
        } else if let Some(ref khr) = self.dynamic_rendering_khr {
            // SAFETY: caller guarantees valid recording state and VUIDs; VK_KHR_dynamic_rendering enabled.
            unsafe { khr.cmd_begin_rendering(cmd, info) };
        }
    }

    /// End a dynamic rendering pass (`vkCmdEndRendering` / `vkCmdEndRenderingKHR`).
    ///
    /// # Safety
    ///
    /// `cmd` must currently be inside a dynamic rendering pass started by
    /// [`Self::cmd_begin_rendering`].
    #[allow(dead_code)] // Cross-worker contract for W6G dynamic rendering recorder.
    pub(crate) unsafe fn cmd_end_rendering(&self, cmd: vk::CommandBuffer) {
        if self.dynamic_rendering_core {
            // SAFETY: caller guarantees an active dynamic rendering pass on `cmd`.
            unsafe { self.device.cmd_end_rendering(cmd) };
        } else if let Some(ref khr) = self.dynamic_rendering_khr {
            // SAFETY: caller guarantees an active dynamic rendering pass on `cmd`.
            unsafe { khr.cmd_end_rendering(cmd) };
        }
    }

    /// Whether `VK_EXT_memory_budget` is enabled for live VRAM monitoring.
    #[must_use]
    pub const fn memory_budget_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::MEMORY_BUDGET)
    }

    /// Whether `VK_EXT_4444_formats` (`formatA4B4G4R4`) is enabled.
    #[must_use]
    pub const fn format_a4b4g4r4_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::FORMAT_A4B4G4R4)
    }

    /// Whether `VK_EXT_vertex_attribute_divisor` (`vertexAttributeInstanceRateDivisor`) is enabled.
    #[must_use]
    pub const fn vertex_attribute_divisor_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::VERTEX_ATTRIBUTE_DIVISOR)
    }

    /// Whether `VK_EXT_vertex_attribute_divisor` supports divisor 0.
    #[must_use]
    pub const fn vertex_attribute_zero_divisor_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::VERTEX_ATTRIBUTE_ZERO_DIVISOR)
    }

    /// Maximum vertex attribute instance divisor supported by the device (`1` if extension absent).
    #[must_use]
    pub const fn max_vertex_attrib_divisor(&self) -> u32 {
        self.max_vertex_attrib_divisor
    }

    /// Whether core `depthBounds` test is enabled.
    #[must_use]
    pub const fn depth_bounds_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::DEPTH_BOUNDS)
    }

    /// Whether Vulkan 1.2 `samplerFilterMinmax` is enabled.
    #[must_use]
    pub const fn sampler_filter_minmax_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::SAMPLER_FILTER_MINMAX)
    }

    /// Whether `VK_EXT_line_rasterization` (`smoothLines`) is enabled.
    #[must_use]
    pub const fn smooth_lines_supported(&self) -> bool {
        self.features.contains(DeviceFeatures::LINE_SMOOTH)
    }

    /// Whether `VK_EXT_provoking_vertex` (`provokingVertexLast`) is enabled.
    #[must_use]
    pub const fn provoking_vertex_last_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::PROVOKING_VERTEX_LAST)
    }

    /// Effective Vulkan API version supported by both the instance and physical device.
    #[must_use]
    pub const fn vk_api_version(&self) -> u32 {
        self.vk_api_version
    }

    /// Physical-device `minTexelBufferOffsetAlignment` limit.
    #[must_use]
    pub const fn min_texel_buffer_offset_alignment(&self) -> u64 {
        self.min_texel_buffer_offset_alignment
    }

    /// Physical-device `maxTexelBufferElements` limit.
    #[must_use]
    pub const fn max_texel_buffer_elements(&self) -> u32 {
        self.max_texel_buffer_elements
    }

    /// Physical-device `maxStorageBufferRange` limit in bytes.
    #[must_use]
    pub const fn max_storage_buffer_range(&self) -> u64 {
        self.max_storage_buffer_range
    }

    /// Flush a host-written mapped allocation range to device visibility when
    /// the backing memory type is not `HOST_COHERENT`.
    pub(crate) fn flush_allocation(
        &self,
        alloc: &crate::memory::Allocation,
        offset: u64,
        size: u64,
    ) {
        if size == 0
            || alloc
                .memory_properties()
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
        {
            return;
        }
        let atom = self.non_coherent_atom_size.max(1);
        let abs_start = alloc.offset().saturating_add(offset);
        let aligned_start = abs_start & !(atom - 1);
        let abs_end = abs_start.saturating_add(size);
        let aligned_end = abs_end.saturating_add(atom - 1) & !(atom - 1);
        let alloc_end = alloc.offset().saturating_add(alloc.size());
        let range_size = if aligned_end > alloc_end {
            vk::WHOLE_SIZE
        } else {
            aligned_end.saturating_sub(aligned_start)
        };
        // SAFETY: `alloc` is host-mapped and `aligned_start`/`range_size` honor `nonCoherentAtomSize`.
        let _ = unsafe {
            let range = [vk::MappedMemoryRange::default()
                .memory(alloc.memory())
                .offset(aligned_start)
                .size(range_size)];
            self.device.flush_mapped_memory_ranges(&range)
        };
    }

    /// Invalidate a host-mapped allocation range before CPU reads when the
    /// backing memory type is not `HOST_COHERENT`.
    pub(crate) fn invalidate_allocation(
        &self,
        alloc: &crate::memory::Allocation,
        offset: u64,
        size: u64,
    ) {
        if size == 0
            || alloc
                .memory_properties()
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
        {
            return;
        }
        let atom = self.non_coherent_atom_size.max(1);
        let abs_start = alloc.offset().saturating_add(offset);
        let aligned_start = abs_start & !(atom - 1);
        let abs_end = abs_start.saturating_add(size);
        let aligned_end = abs_end.saturating_add(atom - 1) & !(atom - 1);
        let alloc_end = alloc.offset().saturating_add(alloc.size());
        let range_size = if aligned_end > alloc_end {
            vk::WHOLE_SIZE
        } else {
            aligned_end.saturating_sub(aligned_start)
        };
        // SAFETY: `alloc` is host-mapped and `aligned_start`/`range_size` honor `nonCoherentAtomSize`.
        let _ = unsafe {
            let range = [vk::MappedMemoryRange::default()
                .memory(alloc.memory())
                .offset(aligned_start)
                .size(range_size)];
            self.device.invalidate_mapped_memory_ranges(&range)
        };
    }

    /// The `VK_EXT_extended_dynamic_state` loader, if enabled.
    #[must_use]
    pub(crate) const fn extended_dynamic_state_loader(
        &self,
    ) -> Option<&ash::ext::extended_dynamic_state::Device> {
        self.extended_dynamic_state.as_ref()
    }

    /// The `VK_EXT_extended_dynamic_state2` loader, if enabled.
    #[must_use]
    pub(crate) const fn extended_dynamic_state2_loader(
        &self,
    ) -> Option<&ash::ext::extended_dynamic_state2::Device> {
        self.extended_dynamic_state2.as_ref()
    }

    /// The `VK_EXT_extended_dynamic_state3` loader, if any EDS3 feature is enabled.
    #[allow(dead_code)] // Cross-worker contract for W6G EDS3 draw emission.
    #[must_use]
    pub(crate) const fn extended_dynamic_state3_loader(
        &self,
    ) -> Option<&ash::ext::extended_dynamic_state3::Device> {
        self.extended_dynamic_state3.as_ref()
    }

    /// The `VK_EXT_vertex_input_dynamic_state` loader, if enabled.
    #[allow(dead_code)] // Cross-worker contract for W6G VIDS draw emission.
    #[must_use]
    pub(crate) const fn vertex_input_dynamic_state_loader(
        &self,
    ) -> Option<&ash::ext::vertex_input_dynamic_state::Device> {
        self.vertex_input_dynamic_state.as_ref()
    }

    /// The `VK_KHR_push_descriptor` loader, if enabled.
    #[must_use]
    pub(crate) const fn push_descriptor_loader(
        &self,
    ) -> Option<&ash::khr::push_descriptor::Device> {
        self.push_descriptor.as_ref()
    }

    /// Physical device `maxPushDescriptors` limit (`0` when unsupported).
    #[must_use]
    pub(crate) const fn max_push_descriptors(&self) -> u32 {
        self.max_push_descriptors
    }

    /// Enables or disables async/GPL fast-link pipeline compilation.
    pub fn set_async_pipeline_compile(&self, enabled: bool) {
        self.async_pipeline_compile
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
    }

    /// Returns whether async/GPL fast-link pipeline compilation is enabled.
    #[must_use]
    pub fn async_pipeline_compile(&self) -> bool {
        self.async_pipeline_compile
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Enables or disables optional skip-draw while brand-new GPL shader libraries
    /// compile asynchronously off the GPU thread.
    pub fn set_skip_draw_while_compiling(&self, enabled: bool) {
        self.skip_draw_while_compiling
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
    }

    /// Returns whether skip-draw-while-compiling mode is active.
    #[must_use]
    pub fn skip_draw_while_compiling(&self) -> bool {
        self.skip_draw_while_compiling
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Size of the primary `DEVICE_LOCAL` VRAM heap, or 0 if it is not known.
    #[inline]
    #[must_use]
    pub(crate) const fn primary_vram_bytes(&self) -> u64 {
        self.primary_vram_bytes
    }

    /// Returns `true` when the primary `DEVICE_LOCAL` VRAM heap is `<= 6 GiB`
    /// (e.g., 4 GiB GTX 1650 / RX 6400 / entry laptop GPUs).
    #[inline]
    #[must_use]
    pub(crate) const fn is_low_vram_device(&self) -> bool {
        self.primary_vram_bytes > 0 && self.primary_vram_bytes <= LOW_VRAM_BYTES
    }

    /// Returns `true` when the primary discrete `DEVICE_LOCAL` VRAM heap is
    /// `<= 4.5 GiB` (e.g. 4 GiB GTX 1650 / RX 6400) with a separate system-RAM
    /// overflow heap.
    #[inline]
    #[must_use]
    pub(crate) const fn is_very_low_vram_discrete(&self) -> bool {
        is_very_low_vram_discrete_config(self.primary_vram_bytes, self.non_device_local_type_mask)
    }

    /// Returns live `(used_vram_mib, budget_vram_mib)` for the primary VRAM heap.
    ///
    /// Queried via `VK_EXT_memory_budget` at up to 4 Hz (or 20 Hz when VRAM
    /// runs low), falling back to heap size when unavailable. On unified memory,
    /// the budget is limited to what the host has available.
    #[must_use]
    pub fn vram_usage_mib(&self) -> (u64, u64) {
        let cache = *self.vram_budget_cache.lock();
        if cache.2 > 0 {
            let unseen_mib = self
                .vram_alloc_bytes_unseen
                .load(std::sync::atomic::Ordering::Relaxed)
                / (1024 * 1024);
            let used_mib = cache.1.saturating_add(unseen_mib);
            if cache.0.elapsed() < vram_usage_refresh(used_mib, cache.2) {
                return (used_mib, cache.2);
            }
        }
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mem_props2 = vk::PhysicalDeviceMemoryProperties2::default();
        if self.memory_budget_supported() {
            mem_props2 = mem_props2.push_next(&mut budget_props);
            // SAFETY: `physical_device` came from `instance`.
            unsafe {
                self.instance
                    .get_physical_device_memory_properties2(self.physical_device, &mut mem_props2);
            }
            let props = mem_props2.memory_properties;
            let count = (props.memory_heap_count as usize).min(props.memory_heaps.len());
            let (used_bytes, budget_bytes) = self
                .primary_vram_heap_index
                .filter(|&i| i < count)
                .map_or_else(
                    || {
                        let mut used = 0u64;
                        let mut budget = 0u64;
                        for i in 0..count {
                            if props.memory_heaps[i]
                                .flags
                                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                            {
                                used = used.saturating_add(budget_props.heap_usage[i]);
                                budget = budget.saturating_add(budget_props.heap_budget[i]);
                            }
                        }
                        (used, budget)
                    },
                    |idx| (budget_props.heap_usage[idx], budget_props.heap_budget[idx]),
                );
            let used_mib = used_bytes / (1024 * 1024);
            let mut budget_mib = budget_bytes / (1024 * 1024);
            if self.non_device_local_type_mask == 0 {
                let available_kib = crate::compile_gate::available_memory_kib();
                budget_mib = unified_memory_budget_mib(used_mib, budget_mib, available_kib);
            }
            self.vram_buffer_bytes_unseen
                .store(0, std::sync::atomic::Ordering::Relaxed);
            self.vram_alloc_bytes_unseen
                .store(0, std::sync::atomic::Ordering::Relaxed);
            *self.vram_budget_cache.lock() = (std::time::Instant::now(), used_mib, budget_mib);
            self.driver_cache
                .vram()
                .report_usage(used_mib, budget_mib, self.vram_spill_bytes());
            // Only trim prewarmed live handles under genuine severe VRAM pressure
            // (<128 MiB free), not merely tight/spilled, so warm pipelines stay resident.
            if self.graphics_prewarm.has_live_handles()
                && budget_mib > 0
                && used_mib.saturating_add(128) >= budget_mib
            {
                self.graphics_prewarm.trim_live_handles();
            }
            (used_mib, budget_mib)
        } else {
            let total_bytes = if self.primary_vram_bytes > 0 {
                self.primary_vram_bytes
            } else {
                let props = &self.mem_props;
                let count = (props.memory_heap_count as usize).min(props.memory_heaps.len());
                props.memory_heaps[..count]
                    .iter()
                    .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                    .map(|h| h.size)
                    .max()
                    .unwrap_or(0)
            };
            let total_mib = total_bytes / (1024 * 1024);
            self.vram_alloc_bytes_unseen
                .store(0, std::sync::atomic::Ordering::Relaxed);
            *self.vram_budget_cache.lock() = (std::time::Instant::now(), 0, total_mib);
            (0, total_mib)
        }
    }

    /// Reserve VRAM for a guest buffer, or return `false` when it has to stay in
    /// host memory: on unified memory, when free VRAM cannot be measured, or when
    /// it would cut into the headroom or share kept for textures and render targets.
    fn reserve_vram_buffer(&self, bytes: u64, explicit_device_memory: bool) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.guest_buffers_in_vram || !self.memory_budget_supported() {
            return false;
        }
        let (used_mib, budget_mib) = self.vram_usage_mib();
        let budget = budget_mib.saturating_mul(1024 * 1024);
        let used = used_mib.saturating_mul(1024 * 1024);
        // Textures cannot evict buffers later, so buffers never get most of a
        // small card even while it is still empty.
        let share = if self.is_low_vram_device() {
            budget / 4
        } else {
            budget / 2
        };
        let headroom = if explicit_device_memory {
            VRAM_DEVICE_MEMORY_HEADROOM_BYTES
        } else {
            VRAM_BUFFER_HEADROOM_BYTES
        };
        let projected = used
            .saturating_add(self.vram_buffer_bytes_unseen.load(Relaxed))
            .saturating_add(bytes)
            .saturating_add(headroom);
        let total = self.vram_buffer_bytes.load(Relaxed).saturating_add(bytes);
        let fits = projected <= budget && total <= share;
        if fits {
            self.vram_buffer_bytes_unseen.fetch_add(bytes, Relaxed);
            self.vram_buffer_bytes.fetch_add(bytes, Relaxed);
        }
        fits
    }

    /// Place guest buffers in VRAM on any device, so tests cover that path without
    /// a discrete GPU.
    #[cfg(test)]
    pub(crate) const fn force_vram_buffers(&mut self) {
        self.guest_buffers_in_vram = true;
    }

    /// Bytes of guest buffers currently placed in VRAM.
    #[cfg(test)]
    pub(crate) fn vram_buffer_bytes(&self) -> u64 {
        self.vram_buffer_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Return the reservation of a guest buffer created by
    /// [`Self::try_create_vram_buffer`].
    pub(crate) fn release_vram_buffer(&self, bytes: u64) {
        self.vram_buffer_bytes
            .fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// Note a draw or dispatch that may write through raw device addresses.
    #[inline]
    pub(crate) fn note_bda_write(&self) {
        self.bda_write_gen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// Number of draws and dispatches so far that may have written through raw
    /// device addresses.
    #[inline]
    #[must_use]
    pub(crate) fn bda_write_gen_fast(&self) -> u64 {
        self.bda_write_gen
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Bytes of all live allocations of this device.
    #[cfg(test)]
    pub(crate) fn allocated_bytes(&self) -> u64 {
        let allocator = self.allocator.as_ref().expect("allocator");
        allocator
            .lock()
            .expect("allocator lock")
            .report()
            .allocated_bytes
    }

    /// Whether [`Self::vram_usage_mib`] can answer without asking the driver.
    #[cfg(test)]
    pub(crate) fn is_vram_usage_cached(&self) -> bool {
        self.vram_budget_cache.lock().2 > 0
    }

    /// Whether two buffer handles may name the same memory.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn has_sparse_buffers(&self) -> bool {
        self.has_sparse_buffers
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Submits a background task to this device's bounded worker pool.
    pub(crate) fn spawn_background(&self, job: Box<dyn FnOnce() + Send>) {
        if let Some(ref pool) = self.worker_pool {
            pool.spawn(job);
        } else {
            job();
        }
    }

    /// Submits a normal-priority synchronous GPL compile helper task with zero
    /// background-LTO queue backlog.
    pub(crate) fn spawn_sync_gpl(&self, job: Box<dyn FnOnce() + Send>) {
        if let Some(ref pool) = self.sync_gpl_worker {
            pool.spawn(job);
        } else {
            job();
        }
    }

    pub(crate) fn record_pipeline_compiled(&self) {
        self.driver_cache.record_compiled();
    }

    pub(crate) fn record_gpl_fast_link(&self) {
        self.gpl_fast_links
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn inc_compiling_pipelines(&self) {
        self.compiling_pipelines
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn compiling_counter_arc(&self) -> Arc<std::sync::atomic::AtomicU64> {
        Arc::clone(&self.compiling_pipelines)
    }

    /// RAII guard incrementing `sync_compiling_pipelines` around synchronous
    /// `vkCreateComputePipelines` / `vkCreateGraphicsPipelines` calls so
    /// [`Self::pipeline_stats`] and the mid-game compile stall overlay see
    /// synchronous shader stalls in real time.
    pub(crate) fn begin_sync_pso_compile(&self) -> SyncPsoCompileGuard<'_> {
        self.sync_compiling_pipelines
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        SyncPsoCompileGuard {
            counter: &self.sync_compiling_pipelines,
        }
    }

    /// Returns `(compiled_pipelines, compiling_pipelines, gpl_fast_links)`.
    #[must_use]
    pub fn pipeline_stats(&self) -> (u64, u64, u64) {
        let async_compiling = self
            .compiling_pipelines
            .load(std::sync::atomic::Ordering::Relaxed);
        let sync_compiling = self
            .sync_compiling_pipelines
            .load(std::sync::atomic::Ordering::Relaxed);
        (
            self.driver_cache.compiled(),
            async_compiling.saturating_add(sync_compiling),
            self.gpl_fast_links
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Clamp a requested MSAA sample count to the largest power-of-two sample
    /// count supported for color, depth, and stencil attachments on this device
    /// (mirrors C# `TextureStorage.ConvertToSampleCountFlags`).
    #[must_use]
    pub(crate) const fn clamp_sample_count(&self, samples: u32) -> vk::SampleCountFlags {
        if samples <= 1 || samples > 64 {
            return vk::SampleCountFlags::TYPE_1;
        }
        let mut bits = 1u32 << samples.ilog2();
        while bits > 1 && (bits & self.supported_sample_counts.as_raw()) == 0 {
            bits >>= 1;
        }
        let clamped = if bits == 0 { 1 } else { bits };
        vk::SampleCountFlags::from_raw(clamped)
    }

    /// Lock the lazy MSAA <-> Non-MSAA copy helper cache.
    pub(crate) fn msaa_copy_cache(
        &self,
    ) -> parking_lot::MutexGuard<'_, Option<crate::msaa_copy::MsaaCopyCache>> {
        self.msaa_copy.lock()
    }

    /// Returns whether core `shaderStorageImageWriteWithoutFormat` is enabled.
    #[must_use]
    pub(crate) const fn shader_storage_image_write_without_format_supported(&self) -> bool {
        self.features
            .contains(DeviceFeatures::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT)
    }

    /// Returns whether core `shaderStorageImageMultisample` is enabled.
    #[inline]
    #[must_use]
    pub const fn supports_shader_storage_image_multisample(&self) -> bool {
        self.features
            .contains(DeviceFeatures::SHADER_STORAGE_IMAGE_MULTISAMPLE)
    }

    /// The transform-feedback extension command loader, if supported.
    #[must_use]
    pub(crate) const fn transform_feedback_loader(
        &self,
    ) -> Option<&ash::ext::transform_feedback::Device> {
        self.transform_feedback.as_ref()
    }

    /// Live bytes currently spilled from `DEVICE_LOCAL` VRAM into system memory.
    #[must_use]
    pub(crate) fn vram_spill_bytes(&self) -> u64 {
        self.vram_spill_live_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Live bytes of raw `DEVICE_LOCAL` sparse image backing slabs currently allocated.
    #[must_use]
    pub(crate) fn sparse_vram_bytes(&self) -> u64 {
        self.sparse_vram_live_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Record a newly allocated `DEVICE_LOCAL` sparse slab of `size` bytes.
    fn record_sparse_vram_alloc(&self, mem: vk::DeviceMemory, size: u64) {
        self.sparse_slab_sizes.lock().insert(mem.as_raw(), size);
        self.sparse_vram_live_bytes
            .fetch_add(size, std::sync::atomic::Ordering::Relaxed);
        self.note_device_local_alloc(size);
    }

    /// Account for newly reserved `DEVICE_LOCAL` VRAM bytes so `vram_usage_mib()`
    /// immediately reflects them inside the 50–250 ms cache window. Allocations
    /// at or above [`VRAM_CACHE_INVALIDATE_BYTES`] also invalidate the cached
    /// budget timestamp so the next query reads fresh `VK_EXT_memory_budget`.
    fn note_device_local_alloc(&self, size: u64) {
        self.vram_alloc_bytes_unseen
            .fetch_add(size, std::sync::atomic::Ordering::Relaxed);
        if size >= VRAM_CACHE_INVALIDATE_BYTES {
            self.vram_budget_cache.lock().2 = 0;
        }
    }

    /// Free a raw sparse slab `VkDeviceMemory` and release its tracked VRAM bytes.
    ///
    /// # Safety
    ///
    /// `mem` must be a valid `VkDeviceMemory` allocated on this device and no
    /// longer referenced by any in-flight GPU submission.
    pub(crate) unsafe fn free_sparse_memory(&self, mem: vk::DeviceMemory) {
        let size = self.sparse_slab_sizes.lock().remove(&mem.as_raw());
        if let Some(size) = size {
            self.release_sparse_vram_bytes(size);
        }
        // SAFETY: caller guarantees `mem` is valid and no longer referenced by the GPU.
        unsafe { self.device.free_memory(mem, None) };
    }

    /// Subtract `bytes` from live sparse VRAM bytes, saturating at zero.
    fn release_sparse_vram_bytes(&self, bytes: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let mut cur = self.sparse_vram_live_bytes.load(Relaxed);
        while let Err(next) = self.sparse_vram_live_bytes.compare_exchange_weak(
            cur,
            cur.saturating_sub(bytes),
            Relaxed,
            Relaxed,
        ) {
            cur = next;
        }
    }

    /// Bytes of VRAM that are held for small resources but not in use. Never waits for
    /// the allocator.
    #[must_use]
    pub(crate) fn vram_suballocator_free_bytes(&self) -> u64 {
        self.vram_suballocator_free
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Mark `alloc` as spilled into system memory and update spill counters.
    /// Returns `(cumulative_spill_count, live_spilled_bytes)`.
    fn record_spilled_allocation(&self, alloc: &mut crate::memory::Allocation) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        alloc.mark_spilled();
        let bytes = alloc.size();
        let cnt = self.vram_spill_count.fetch_add(1, Relaxed) + 1;
        self.vram_spill_bytes.fetch_add(bytes, Relaxed);
        let live = self.vram_spill_live_bytes.fetch_add(bytes, Relaxed) + bytes;
        (cnt, live)
    }

    /// Subtract `bytes` from live spilled VRAM bytes when a spilled allocation is destroyed.
    fn release_spilled_bytes(&self, bytes: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let mut cur = self.vram_spill_live_bytes.load(Relaxed);
        while let Err(next) = self.vram_spill_live_bytes.compare_exchange_weak(
            cur,
            cur.saturating_sub(bytes),
            Relaxed,
            Relaxed,
        ) {
            cur = next;
        }
    }

    /// Record a Tier-A proactively routed system-memory texture allocation
    /// without touching `vram_spill_live_bytes` (so `TextureCache` does not
    /// trigger spill-debt eviction storms).
    /// Returns `(cumulative_routed_count, live_routed_bytes)`.
    fn record_routed_allocation(&self, alloc: &crate::memory::Allocation) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = alloc.size();
        let key = (alloc.memory().as_raw(), alloc.offset());
        self.vram_routed_allocs.lock().insert(key, bytes);
        let cnt = self.vram_routed_count.fetch_add(1, Relaxed) + 1;
        let live = self.vram_routed_live_bytes.fetch_add(bytes, Relaxed) + bytes;
        (cnt, live)
    }

    /// Subtract live bytes of a Tier-A proactively routed allocation on destroy.
    fn release_routed_allocation(&self, alloc: &crate::memory::Allocation) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.vram_routed_live_bytes.load(Relaxed) == 0 || alloc.is_spilled() {
            return;
        }
        let key = (alloc.memory().as_raw(), alloc.offset());
        let bytes = self.vram_routed_allocs.lock().remove(&key);
        if let Some(bytes) = bytes {
            let mut cur = self.vram_routed_live_bytes.load(Relaxed);
            while let Err(next) = self.vram_routed_live_bytes.compare_exchange_weak(
                cur,
                cur.saturating_sub(bytes),
                Relaxed,
                Relaxed,
            ) {
                cur = next;
            }
        }
    }

    /// Subtract `bytes` from live `DEVICE_LOCAL` sampled texture bytes when an
    /// allocation marked [`crate::memory::Allocation::is_sampled_vram`] is
    /// destroyed.
    fn release_sampled_vram_bytes(&self, bytes: u64) {
        let prev = self
            .vram_sampled_texture_bytes
            .fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
        debug_assert!(
            prev >= bytes,
            "vram_sampled_texture_bytes underflow: prev={prev} bytes={bytes}"
        );
        let _ = prev;
    }

    /// The driver-level foreground `VkPipelineCache` handle.
    #[must_use]
    pub(crate) const fn pipeline_cache_handle(&self) -> vk::PipelineCache {
        self.pipeline_cache
    }

    /// The driver's pipeline caches and the files they are saved to.
    #[must_use]
    pub(crate) const fn driver_cache(&self) -> &Arc<DriverPipelineCache> {
        &self.driver_cache
    }

    /// Compiles compute pipelines ahead of their first dispatch.
    #[must_use]
    pub(crate) const fn compute_prewarm(&self) -> &Arc<ComputePrewarmer> {
        &self.compute_prewarm
    }

    /// Compiles formatless graphics GPL shader libraries ahead of their first draw.
    #[must_use]
    pub(crate) const fn graphics_prewarm(&self) -> &Arc<GraphicsGplPrewarmer> {
        &self.graphics_prewarm
    }

    /// Whether [`Self::begin_shutdown`] was called.
    #[must_use]
    pub(crate) fn is_shutting_down(&self) -> bool {
        self.shutting_down
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Stop rendering and queued shader work so teardown finishes promptly while
    /// resource drops still execute cleanly.
    pub(crate) fn begin_shutdown(&self) {
        if self
            .shutting_down
            .swap(true, std::sync::atomic::Ordering::AcqRel)
        {
            return;
        }
        // `sync_gpl_worker` keeps running: the render thread waits for its results.
        if let Some(pool) = &self.worker_pool {
            pool.cancel_queued();
        }
        // Drop queued compute and graphics prewarm jobs immediately; running ones drain
        // before the last save.
        let _ = self.stop_prewarm(std::time::Duration::ZERO);
        let claiming = self.claiming_compute.lock();
        if let Some(key) = *claiming {
            self.compute_prewarm.release(key);
        }
    }

    /// Drop queued prewarm jobs, start nothing new, and wait up to `timeout` for running
    /// ones. Returns `false` if one is still inside a driver compile.
    fn stop_prewarm(&self, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        // Neither has to wait for the workers of the other to start with its own.
        self.compute_prewarm.cancel();
        self.graphics_prewarm.cancel();
        let compute_idle = self.compute_prewarm.stop(timeout);
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        self.graphics_prewarm.stop(remaining) && compute_idle
    }

    /// Like [`ComputePrewarmer::claim`], but gives up waiting on shutdown.
    fn claim_compute(
        &self,
        key: crate::pipeline_cache::ComputePipelineKey,
    ) -> Option<vk::Pipeline> {
        *self.claiming_compute.lock() = Some(key);
        let claimed = if self.is_shutting_down() {
            None
        } else {
            self.compute_prewarm.claim(key)
        };
        *self.claiming_compute.lock() = None;
        claimed
    }

    /// The compute pipeline for `key`, compiled now unless that already happened ahead
    /// of time. Waits if another thread is compiling it right now; returns `Ok(None)`
    /// if shutdown began before compilation started.
    pub(crate) fn compute_pipeline(
        &self,
        key: crate::pipeline_cache::ComputePipelineKey,
        module: vk::ShaderModule,
        uses_subgroups: bool,
    ) -> Result<Option<vk::Pipeline>, VulkanError> {
        if self.is_shutting_down() {
            return Ok(None);
        }
        {
            let pso_cache = self.pso_cache();
            if let Some(pipeline) = pso_cache.get_compute(key) {
                return Ok(Some(pipeline));
            }
            if pso_cache.contains_failed_compute(key) {
                return Ok(None);
            }
        }
        let _fg_pso = self.begin_foreground_pso_compile();
        let _sync_compile = self.begin_sync_pso_compile();
        let claim_t0 = std::time::Instant::now();
        let claimed = self.claim_compute(key);
        if let Some(pipeline) = claimed {
            // Waiting for a worker stalls rendering just like compiling here does.
            let waited = claim_t0.elapsed();
            self.driver_cache
                .stats()
                .record(PsoWork::ComputeWait, waited);
            if waited.as_millis() > 0 && ryujinx_common::performance_counter::perf_prof::enabled() {
                ryujinx_common::performance_counter::perf_prof::record_vk_pso_compile(
                    u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX),
                );
            }
            let _ = self.pso_cache().insert_prewarmed_compute(key, pipeline);
            return Ok(Some(pipeline));
        }
        if self.is_shutting_down() {
            self.compute_prewarm.release(key);
            return Ok(None);
        }
        let result =
            self.pso_cache()
                .get_or_create_compute_optional(self, key, module, uses_subgroups);
        self.compute_prewarm.release(key);
        result
    }

    /// Configures where the driver's pipeline caches are kept on disk: in several files
    /// next to `path`, whose names start with its stem.
    ///
    /// Those that exist are loaded into the caches (drivers safely ignore stale or
    /// mismatched data). Compiled pipelines are written back after bursts of compiles
    /// and on [`Drop`]. Call this at session init, before pipelines are compiled
    /// concurrently.
    ///
    /// If the driver supports it, prewarming only looks pipelines up in the caches from
    /// here on, until `Self::finish_startup_lookup`. That includes `path` itself, where
    /// earlier versions kept everything; it is deleted once it is of no use.
    pub fn set_pipeline_cache_path(&self, path: std::path::PathBuf) {
        self.driver_cache.open(path);
        if self.pipeline_creation_cache_control {
            self.driver_cache.begin_startup_lookup();
        }
    }

    /// Hand the pipelines that turned out to be missing from `vulkan_pso.bin` at startup
    /// to the background workers. Called once the shader cache is loaded, or when the
    /// render thread needs a pipeline, whichever comes first.
    ///
    /// Returns whether the caches were only read until now, so that there is nothing to
    /// save yet.
    pub(crate) fn finish_startup_lookup(&self) -> bool {
        if !self.driver_cache.finish_startup_lookup() {
            return false;
        }
        self.compute_prewarm.finish_startup_lookup();
        self.graphics_prewarm.finish_startup_lookup();
        if let Some(secs) = std::env::var("RYUJINX_PREWARM_WAIT_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&s| s > 0)
        {
            let started = std::time::Instant::now();
            let deadline = started + std::time::Duration::from_secs(secs);
            tracing::info!(
                wait_secs = secs,
                "RYUJINX_PREWARM_WAIT_SECS active: draining background prewarm before gameplay."
            );
            while std::time::Instant::now() < deadline
                && (self.compute_prewarm.has_active_workers()
                    || self.graphics_prewarm.has_active_workers())
            {
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
            self.save_pipeline_cache();
            tracing::info!(
                elapsed_s = started.elapsed().as_secs_f64(),
                compute_active = self.compute_prewarm.has_active_workers(),
                graphics_active = self.graphics_prewarm.has_active_workers(),
                "RYUJINX_PREWARM_WAIT_SECS drain finished and saved driver cache."
            );
        }
        true
    }

    /// Marks the start of a foreground `gal-render` PSO compilation.
    pub(crate) fn begin_foreground_pso_compile(&self) -> ForegroundPsoGuard<'_> {
        self.finish_startup_lookup();
        self.foreground_compiles.begin();
        ForegroundPsoGuard {
            compiles: &self.foreground_compiles,
        }
    }

    /// Marks that the foreground needs its turn to create or link graphics pipeline libraries.
    pub(crate) fn begin_foreground_gpl(&self) -> ForegroundGplGuard<'_> {
        self.foreground_compiles.begin_gpl()
    }

    /// Foreground compiles, which background ones yield to.
    pub(crate) const fn foreground_compiles(&self) -> &Arc<ForegroundCompiles> {
        &self.foreground_compiles
    }

    /// Returns `true` while foreground PSO compilation is active or within a
    /// `200 ms` post-compile cooldown window so background pre-warm workers
    /// never compete with burst gameplay shader compilation.
    #[must_use]
    pub fn is_foreground_pso_compiling(&self) -> bool {
        self.foreground_compiles.is_busy()
    }

    /// Serializes everything compiled so far to the configured persistence path (if
    /// any). Safe to call multiple times, from any thread, and while other threads
    /// compile pipelines: a cache that something is being compiled against is left for the
    /// next save, instead of waiting for the driver.
    pub fn save_pipeline_cache(&self) {
        Self::save_driver_cache(&self.driver_cache, &self.cache_saved);
    }

    /// Synchronously persists all pipeline cache shards to disk, waiting up to
    /// the drain timeout for any still-busy shards.
    pub fn save_pipeline_cache_all(&self) {
        let mut saved = self.cache_saved.lock();
        self.driver_cache.save_all();
        *saved = true;
    }

    /// Saves all idle pipeline cache shards immediately and waits at most `timeout`
    /// for any still-busy shards (used on cancellation timeout so teardown stays bounded).
    pub fn save_pipeline_cache_bounded(&self, timeout: std::time::Duration) {
        let mut saved = self.cache_saved.lock();
        self.driver_cache.save_with_timeout(timeout);
        *saved = true;
    }

    /// Returns the physical GPU and Vulkan driver fingerprint for stale-cache detection.
    #[must_use]
    pub fn driver_fingerprint(&self) -> VulkanDriverFingerprint {
        // SAFETY: `self.physical_device` belongs to `self.instance`.
        let props = unsafe {
            self.instance
                .get_physical_device_properties(self.physical_device)
        };
        VulkanDriverFingerprint {
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            driver_version: props.driver_version,
            pipeline_cache_uuid: props.pipeline_cache_uuid,
            device_name: self.device_name.clone(),
            gpl_supported: self.graphics_pipeline_library_supported(),
        }
    }

    /// Returns a live snapshot of compute and graphics pipeline pre-warm progress.
    #[must_use]
    pub fn prewarm_progress(&self) -> PrewarmProgress {
        let (compute_done, compute_pending, compute_workers, compute_failed) =
            self.compute_prewarm.progress();
        let (graphics_done, graphics_pending, graphics_workers, graphics_failed) =
            self.graphics_prewarm.progress();
        let active_workers =
            self.compute_prewarm.has_active_workers() || self.graphics_prewarm.has_active_workers();
        PrewarmProgress {
            compute_done,
            compute_pending,
            graphics_done,
            graphics_pending,
            failed: compute_failed.saturating_add(graphics_failed),
            active_workers,
            total_workers: compute_workers + graphics_workers,
        }
    }

    /// Blocks until all queued compute and graphics pre-warm jobs complete or `cancel`
    /// is triggered, invoking `on_progress` every ~50 ms.
    pub fn drain_prewarm(
        &self,
        cancel: &std::sync::atomic::AtomicBool,
        mut on_progress: impl FnMut(PrewarmProgress),
    ) -> PrewarmDrainOutcome {
        const POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(50);
        const TRIM_INTERVAL: std::time::Duration = std::time::Duration::from_secs(1);
        let mut last_trim = std::time::Instant::now()
            .checked_sub(TRIM_INTERVAL)
            .unwrap_or_else(std::time::Instant::now);

        loop {
            let progress = self.prewarm_progress();
            on_progress(progress);

            if cancel.load(std::sync::atomic::Ordering::Acquire) {
                let stopped = self.stop_prewarm(PREWARM_DRAIN_TIMEOUT);
                let final_progress = self.prewarm_progress();
                on_progress(final_progress);
                return if stopped {
                    PrewarmDrainOutcome::CancelledClean(final_progress)
                } else {
                    PrewarmDrainOutcome::CancelledTimedOut(final_progress)
                };
            }
            if progress.total_workers == 0 {
                return PrewarmDrainOutcome::Completed(progress);
            }
            // If workers are sleeping on the CompileGate RAM reserve, trim unused
            // prewarmed live handles quietly and return heap pages to the OS so they wake.
            if !progress.active_workers && last_trim.elapsed() >= TRIM_INTERVAL {
                let _ = self.graphics_prewarm.trim_live_handles();
                let _ = self.compute_prewarm.trim_live_handles_quiet();
                crate::compile_gate::trim_process_heap();
                last_trim = std::time::Instant::now();
            }
            std::thread::sleep(POLL_INTERVAL);
        }
    }

    /// Stops background prewarmers and, if all workers exited cleanly within the
    /// stop timeout, resets per-title driver pipeline cache shards so this device
    /// can pre-compile another title cleanly in the same offline batch.
    ///
    /// Returns `false` without blocking on `Shard::in_use` if a worker remained
    /// stuck inside a slow driver compile; callers must abandon reusing this
    /// device when `false` is returned.
    #[must_use]
    pub fn reset_for_next_title(&self) -> bool {
        if !try_reset_after_stop(
            &self.compute_prewarm,
            &self.graphics_prewarm,
            &self.driver_cache,
            PREWARM_DRAIN_TIMEOUT,
        ) {
            tracing::warn!(
                "prewarm worker outlasted stop timeout; skipping driver cache reset to avoid blocking"
            );
            return false;
        }
        *self.cache_saved.lock() = false;
        true
    }

    /// Start [`Self::save_pipeline_cache`] on a worker thread. The save is dropped if
    /// [`Self::begin_shutdown`] gets there first; [`Self::finish_pipeline_cache`] makes
    /// up for that.
    ///
    /// Does nothing at the end of loading if that only read the caches: rewriting the
    /// file would take seconds for some games.
    pub(crate) fn save_pipeline_cache_in_background(&self) {
        if self.finish_startup_lookup() {
            return;
        }
        let driver_cache = Arc::clone(&self.driver_cache);
        let cache_saved = Arc::clone(&self.cache_saved);
        self.spawn_background(Box::new(move || {
            Self::save_driver_cache(&driver_cache, &cache_saved);
        }));
    }

    /// The last save of a session: stops the prewarm workers, waits a moment for what they
    /// are compiling and for a save that is running, and only writes the files again (over
    /// 100 MiB for some games) if they are out of date.
    pub(crate) fn finish_pipeline_cache(&self) {
        let prewarm_idle = self.stop_prewarm(PREWARM_DRAIN_TIMEOUT);
        let mut saved = self.cache_saved.lock();
        if *saved && !self.driver_cache.has_unsaved() {
            return;
        }
        if prewarm_idle {
            self.driver_cache.save_all();
        } else {
            // Save all idle shards immediately and briefly retry any still-busy shards so
            // nearly-finished compiles are persisted before teardown; `Drop` tries once more.
            self.driver_cache
                .save_with_timeout(std::time::Duration::from_secs(1));
        }
        *saved = true;
    }

    fn save_driver_cache(
        driver_cache: &DriverPipelineCache,
        cache_saved: &parking_lot::Mutex<bool>,
    ) {
        let mut saved = cache_saved.lock();
        driver_cache.save();
        *saved = true;
    }

    /// Save the pipeline caches on a worker thread once a burst of compiles is over,
    /// so that a crash or a killed process does not throw its pipelines away.
    ///
    /// While background workers are still busy or occasional foreground compiles prevent a
    /// long quiet window, periodically checkpoint ripe shards in the background. Serializing
    /// releases each shard's lock before disk I/O so checkpointing never blocks foreground
    /// rendering. The rest follows once compiles settle, or at exit.
    fn save_pipeline_cache_when_settled(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        const SETTLE_US: u64 = 5_000_000;
        const EVICT_INTERVAL_US: u64 = 15_000_000;
        if self.foreground_compiles.is_active() {
            return;
        }
        let now_us = u64::try_from(self.epoch_instant.elapsed().as_micros()).unwrap_or(u64::MAX);
        let prewarm_active =
            self.compute_prewarm.has_active_workers() || self.graphics_prewarm.has_active_workers();
        let any_compiling = self.compiling_pipelines.load(Relaxed) > 0
            || self.sync_compiling_pipelines.load(Relaxed) > 0;

        // Periodically reclaim idle `DriverPipelineCache` shards and in-memory
        // `LegacyCache` handles off the render thread once startup lookup and
        // active compilations have settled.
        if !self.driver_cache.is_startup_lookup() && !prewarm_active && !any_compiling {
            let last_evict = self.last_shard_evict_us.load(Relaxed);
            if now_us.saturating_sub(last_evict) >= EVICT_INTERVAL_US {
                self.last_shard_evict_us.store(now_us, Relaxed);
                let small_ram = crate::compile_gate::is_small_host_ram(
                    crate::compile_gate::total_host_ram_kib(),
                );
                let (min_idle, target_bytes) = if small_ram {
                    (std::time::Duration::from_secs(45), 128 * 1024 * 1024)
                } else {
                    (std::time::Duration::from_secs(90), 512 * 1024 * 1024)
                };
                let driver_cache = Arc::clone(&self.driver_cache);
                self.spawn_background(Box::new(move || {
                    let _ = driver_cache.evict_idle_shards(min_idle, target_bytes, true);
                }));
            }
        }

        if !self.driver_cache.has_unsaved() {
            return;
        }
        let interval = self.driver_cache.save_interval().as_micros();
        let interval_us = u64::try_from(interval).unwrap_or(u64::MAX);
        let elapsed_since_save = now_us.saturating_sub(self.last_cache_save_us.load(Relaxed));
        if elapsed_since_save < interval_us {
            return;
        }
        let fully_settled =
            self.foreground_compiles.idle_us() >= SETTLE_US && !any_compiling && !prewarm_active;
        if fully_settled {
            self.last_cache_save_us.store(now_us, Relaxed);
            self.save_pipeline_cache_in_background();
            return;
        }
        if self.foreground_compiles.is_busy() && elapsed_since_save < interval_us.saturating_mul(2)
        {
            return;
        }
        self.last_cache_save_us.store(now_us, Relaxed);
        let driver_cache = Arc::clone(&self.driver_cache);
        self.spawn_background(Box::new(move || {
            driver_cache.checkpoint();
        }));
    }

    /// Cached host-supported `VERTEX_BUFFER` [`vk::Format`] for a GAL vertex
    /// attribute [`Format`](ryujinx_graphics_gal::Format).
    #[must_use]
    pub(crate) fn vertex_vk_format(&self, format: ryujinx_graphics_gal::Format) -> vk::Format {
        let idx = format as usize;
        if idx < self.vertex_format_cache.len() {
            let cached = self.vertex_format_cache[idx].load(std::sync::atomic::Ordering::Relaxed);
            if cached != i32::MIN {
                return vk::Format::from_raw(cached);
            }
            let resolved = crate::format_table::convert_to_vertex_vk_format(
                &self.instance,
                self.physical_device,
                format,
            );
            self.vertex_format_cache[idx]
                .store(resolved.as_raw(), std::sync::atomic::Ordering::Relaxed);
            return resolved;
        }
        crate::format_table::convert_to_vertex_vk_format(
            &self.instance,
            self.physical_device,
            format,
        )
    }

    /// Current generation of live attachment handles / cached framebuffers.
    #[must_use]
    pub(crate) fn live_handles_gen(&self) -> u64 {
        self.live_handles_gen
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Current monotonic frame/present counter for frame-aged descriptor sweeps.
    #[inline]
    #[must_use]
    pub(crate) fn frame_number(&self) -> u32 {
        self.frame_number.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Increment and return the monotonic frame/present counter.
    #[inline]
    pub(crate) fn advance_frame_number(&self) -> u32 {
        self.frame_number
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .wrapping_add(1)
    }

    /// Current generation of graphics PSO evictions.
    #[must_use]
    pub(crate) fn pso_evict_gen(&self) -> u64 {
        self.pso_evict_gen
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Coalesced invalidation epoch covering `live_handles_gen`, `pso_evict_gen`,
    /// `buf_delete_gen`, and `lto_swap_gen` for the single-atomic fast-draw gate.
    #[inline]
    #[must_use]
    pub(crate) fn draw_inval_epoch_fast(&self) -> u64 {
        self.draw_inval_epoch
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Advance the coalesced fast-draw invalidation epoch.
    #[inline]
    pub(crate) fn bump_draw_inval_epoch(&self) {
        self.draw_inval_epoch
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    /// Physical-device non-`UPDATE_AFTER_BIND` descriptor limits for inline sets.
    #[must_use]
    pub(crate) const fn non_uab_descriptor_limits(
        &self,
    ) -> crate::pipeline_cache::NonUabDescriptorLimits {
        self.non_uab_descriptor_limits
    }

    /// Lock the batched command recorder.
    pub(crate) fn recorder(&self) -> parking_lot::MutexGuard<'_, crate::cb_pool::CommandRecorder> {
        self.recorder.lock()
    }

    /// Readback snapshots of the command recorder. Whoever holds both locks took that of
    /// the recorder first.
    #[inline]
    #[must_use]
    pub(crate) const fn readback_ring(
        &self,
    ) -> &Arc<parking_lot::Mutex<crate::cb_pool::ReadbackRing>> {
        &self.readback_ring
    }

    /// Lock-free snapshot of the current (recording/next) GPU submission id.
    #[inline]
    pub(crate) fn current_submission_id_fast(&self) -> u64 {
        self.current_submission_atomic
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Update the lock-free current submission id mirror (called by `CommandRecorder`).
    #[inline]
    pub(crate) fn set_current_submission_id_fast(&self, id: u64) {
        self.current_submission_atomic
            .store(id, std::sync::atomic::Ordering::Release);
        self.last_nonblocking_reclaim_us
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// Lock-free snapshot of the highest retired GPU submission id.
    #[inline]
    pub(crate) fn retired_submission_id_fast(&self) -> u64 {
        self.retired_submission_atomic
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Update the lock-free retired submission id mirror monotonically.
    #[inline]
    pub(crate) fn set_retired_submission_id_fast(&self, id: u64) {
        self.retired_submission_atomic
            .fetch_max(id, std::sync::atomic::Ordering::AcqRel);
        self.last_nonblocking_reclaim_us
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// Packed bitmask flag constants for [`Self::recorder_flags`].
    pub(crate) const REC_FLAG_STRICT_FLUSH_PENDING: u32 = 1 << 0;
    pub(crate) const REC_FLAG_IN_RENDER_PASS: u32 = 1 << 1;
    pub(crate) const REC_FLAG_HAS_PENDING_CLEAR: u32 = 1 << 2;
    pub(crate) const REC_FLAG_ACTIVE_SLOT_HAS_READBACKS: u32 = 1 << 3;
    pub(crate) const REC_FLAG_HAS_BDA_DEFERRED_MIRRORS: u32 = 1 << 4;

    /// Single-load snapshot of the 5 packed per-draw recorder state flags.
    #[inline]
    #[must_use]
    pub(crate) fn recorder_flags_fast(&self) -> u32 {
        self.recorder_flags
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Single-load check for compute fast-path blockers: active render pass,
    /// deferred clear, pending strict flush, or unsubmitted readbacks.
    #[inline]
    #[must_use]
    pub(crate) fn has_compute_fast_blockers_fast(&self) -> bool {
        const MASK: u32 = VulkanDevice::REC_FLAG_IN_RENDER_PASS
            | VulkanDevice::REC_FLAG_HAS_PENDING_CLEAR
            | VulkanDevice::REC_FLAG_STRICT_FLUSH_PENDING
            | VulkanDevice::REC_FLAG_ACTIVE_SLOT_HAS_READBACKS;
        (self.recorder_flags_fast() & MASK) != 0
    }

    /// Single-load check for whether `execute_draw_inner` must check deferred
    /// strict sync / outside-RP readback flushing.
    #[inline]
    #[must_use]
    pub(crate) fn needs_strict_flush_check_fast(&self) -> bool {
        let flags = self.recorder_flags_fast();
        (flags & Self::REC_FLAG_STRICT_FLUSH_PENDING) != 0
            || ((flags & Self::REC_FLAG_ACTIVE_SLOT_HAS_READBACKS) != 0
                && (flags & Self::REC_FLAG_IN_RENDER_PASS) == 0)
    }

    #[inline]
    fn set_recorder_flag(&self, bit: u32, value: bool) {
        if value {
            self.recorder_flags
                .fetch_or(bit, std::sync::atomic::Ordering::AcqRel);
        } else {
            self.recorder_flags
                .fetch_and(!bit, std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// Lock-free snapshot of whether `CommandRecorder` currently has an active render pass.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn in_render_pass_fast(&self) -> bool {
        (self.recorder_flags_fast() & Self::REC_FLAG_IN_RENDER_PASS) != 0
    }

    /// Update the lock-free active render pass mirror (called by `CommandRecorder`).
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn set_in_render_pass_fast(&self, active: bool) {
        self.set_recorder_flag(Self::REC_FLAG_IN_RENDER_PASS, active);
    }

    /// Lock-free snapshot of whether `CommandRecorder` holds a deferred `LOAD_OP_CLEAR`.
    #[inline]
    #[must_use]
    pub(crate) fn has_pending_clear_fast(&self) -> bool {
        (self.recorder_flags_fast() & Self::REC_FLAG_HAS_PENDING_CLEAR) != 0
    }

    /// Update the lock-free pending-clear mirror (called by `CommandRecorder`).
    #[inline]
    pub(crate) fn set_has_pending_clear_fast(&self, has_clear: bool) {
        self.set_recorder_flag(Self::REC_FLAG_HAS_PENDING_CLEAR, has_clear);
    }

    /// Lock-free snapshot of the highest retired guest sync id.
    #[inline]
    #[must_use]
    pub(crate) fn highest_retired_sync_fast(&self) -> u64 {
        self.highest_retired_sync_atomic
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Update the lock-free highest retired guest sync id monotonically.
    #[inline]
    pub(crate) fn set_highest_retired_sync_fast(&self, id: u64) {
        self.highest_retired_sync_atomic
            .fetch_max(id, std::sync::atomic::Ordering::AcqRel);
    }

    /// Highest guest sync id for which everything that was deleted before its creation has
    /// been destroyed.
    #[inline]
    #[must_use]
    pub(crate) fn cleanup_sync_fast(&self) -> u64 {
        self.cleanup_sync_atomic
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Update [`Self::cleanup_sync_fast`] (called by `CommandRecorder` after it destroyed
    /// the resources).
    #[inline]
    pub(crate) fn set_cleanup_sync_fast(&self, id: u64) {
        self.cleanup_sync_atomic
            .store(id, std::sync::atomic::Ordering::Release);
    }

    /// Publish `(sync_id -> sub_id)` into the lock-free ring and `sync_sub_map`.
    #[inline]
    pub(crate) fn record_sync_sub(&self, sync_id: u64, sub_id: u64) {
        if sub_id == 0 {
            self.set_highest_retired_sync_fast(sync_id);
        } else {
            let idx = usize::try_from(sub_id & 31).unwrap_or(0);
            let slot = &self.sync_sub_ring[idx];
            if slot.sub_before.load(std::sync::atomic::Ordering::Relaxed) == sub_id {
                slot.max_sync_id
                    .fetch_max(sync_id, std::sync::atomic::Ordering::Release);
            } else {
                // Publish `sub_before` before `max_sync_id` before `sub_after` so
                // lock-free readers checking `sub_after -> max_sync_id -> sub_before`
                // never observe a torn pair from two different submissions.
                slot.sub_before
                    .store(sub_id, std::sync::atomic::Ordering::Release);
                slot.max_sync_id
                    .store(sync_id, std::sync::atomic::Ordering::Release);
                slot.sub_after
                    .store(sub_id, std::sync::atomic::Ordering::Release);
            }
        }
        self.sync_sub_map.write().insert(sync_id, sub_id);
    }

    /// Lock-free scan of `sync_sub_ring` returning the highest guest sync id
    /// recorded for any submission `<= retired_sub` (or `0` if none is resident).
    #[inline]
    fn max_retired_sync_for_sub_fast(&self, retired_sub: u64) -> u64 {
        let mut best = 0u64;
        for slot in &self.sync_sub_ring {
            let after = slot.sub_after.load(std::sync::atomic::Ordering::Acquire);
            if after == 0 || after > retired_sub {
                continue;
            }
            let sync_id = slot.max_sync_id.load(std::sync::atomic::Ordering::Acquire);
            let before = slot.sub_before.load(std::sync::atomic::Ordering::Acquire);
            if before == after && sync_id > best {
                best = sync_id;
            }
        }
        best
    }

    /// Ask the GPU timeline how far it got, and return the highest retired submission
    /// id. Needs `timeline_sem`, but no lock.
    pub(crate) fn poll_retired_submission(&self) -> u64 {
        // SAFETY: `timeline_sem` is a valid Vulkan 1.2 timeline semaphore;
        // `get_semaphore_counter_value` is thread-safe without holding `recorder`.
        if let Ok(cur) = unsafe { self.device.get_semaphore_counter_value(self.timeline_sem) } {
            if cur > self.retired_submission_id_fast() {
                self.set_retired_submission_id_fast(cur);
            }
        }
        self.retired_submission_id_fast()
    }

    /// Mark the guest syncs of all submissions up to `retired_sub` as completed, and
    /// return the highest completed one.
    pub(crate) fn advance_retired_sync(&self, retired_sub: u64) -> u64 {
        if retired_sub > 0 {
            let retired_sync = self.max_retired_sync_for_sub_fast(retired_sub);
            if retired_sync > self.highest_retired_sync_fast() {
                self.set_highest_retired_sync_fast(retired_sync);
            }
        }
        self.highest_retired_sync_fast()
    }

    /// Latest guest sync id that is guaranteed completed (or 0), without taking the
    /// `CommandRecorder` lock.
    ///
    /// Asks the GPU timeline at most once every 50 µs. In between, it goes by what
    /// other threads found out, so a sync that `wait_sync` returned for always
    /// counts as completed.
    #[must_use]
    pub fn current_sync_fast(&self) -> u64 {
        const POLL_INTERVAL_US: u64 = 50;
        if self.timeline_sem == vk::Semaphore::null() {
            return self.highest_retired_sync_fast();
        }
        let now_us = u64::try_from(self.epoch_instant.elapsed().as_micros())
            .unwrap_or(u64::MAX)
            .max(1);
        let last_us = self
            .last_current_sync_poll_us
            .load(std::sync::atomic::Ordering::Relaxed);
        let retired_sub = if last_us != 0 && now_us.saturating_sub(last_us) < POLL_INTERVAL_US {
            self.retired_submission_id_fast()
        } else {
            self.last_current_sync_poll_us
                .store(now_us, std::sync::atomic::Ordering::Relaxed);
            self.poll_retired_submission()
        };
        self.advance_retired_sync(retired_sub)
    }

    /// Prune retired entries from `sync_sub_map` after advancing
    /// `highest_retired_sync_atomic`.
    pub(crate) fn prune_sync_sub_map(&self, retired_sub: u64) {
        let mut map = self.sync_sub_map.write();
        if map.is_empty() {
            return;
        }
        let mut highest = self.highest_retired_sync_fast();
        map.retain(|&sync_id, &mut sub_id| {
            if sub_id <= retired_sub {
                if sync_id > highest {
                    highest = sync_id;
                }
                false
            } else {
                true
            }
        });
        drop(map);
        if highest > 0 {
            self.set_highest_retired_sync_fast(highest);
        }
    }

    /// Record that submission `sub_id` invoked a shader using
    /// `PhysicalStorageBufferAddresses` (BDA).
    #[inline]
    pub(crate) fn record_bda_submission(&self, sub_id: u64) {
        self.last_bda_submission_atomic
            .fetch_max(sub_id, std::sync::atomic::Ordering::AcqRel);
    }

    /// Lock-free snapshot of the highest submission id that ran a BDA shader.
    #[inline]
    #[must_use]
    pub(crate) fn last_bda_submission_fast(&self) -> u64 {
        self.last_bda_submission_atomic
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Record that submission `sub_id`, which executed at least one BDA shader,
    /// is being submitted to the Vulkan queue (`vkQueueSubmit`), and wait for
    /// any in-progress Vulkan §6.9 direct host writes to finish first so they
    /// strictly happen-before `vkQueueSubmit`.
    #[inline]
    pub(crate) fn note_submitted_bda_sub(&self, sub_id: u64) {
        self.last_submitted_bda_sub
            .fetch_max(sub_id, std::sync::atomic::Ordering::SeqCst);
        while self
            .bda_direct_writes_in_flight
            .load(std::sync::atomic::Ordering::SeqCst)
            != 0
        {
            std::hint::spin_loop();
        }
    }

    /// Lock-free snapshot of the highest already-submitted submission id that
    /// ran a BDA shader.
    #[inline]
    #[must_use]
    pub(crate) fn last_submitted_bda_sub_fast(&self) -> u64 {
        self.last_submitted_bda_sub
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Enter a Vulkan §6.9 direct host-write critical section for a BDA-exposed
    /// buffer. Returns `Some(guard)` when no already-submitted BDA submission is
    /// unretired (`last_submitted_bda_sub <= retired`), guaranteeing that any
    /// concurrent `vkQueueSubmit` of the active BDA command buffer waits until
    /// `guard` is dropped.
    #[inline]
    #[must_use]
    pub(crate) fn try_begin_bda_direct_write(
        &self,
        retired: u64,
    ) -> Option<BdaDirectWriteGuard<'_>> {
        self.bda_direct_writes_in_flight
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if self
            .last_submitted_bda_sub
            .load(std::sync::atomic::Ordering::SeqCst)
            <= retired
        {
            Some(BdaDirectWriteGuard { device: self })
        } else {
            self.bda_direct_writes_in_flight
                .fetch_sub(1, std::sync::atomic::Ordering::Release);
            None
        }
    }

    /// Lock-free current mid-render-pass buffer mirror epoch.
    #[inline]
    #[must_use]
    pub(crate) fn mirror_epoch_fast(&self) -> u64 {
        self.mirror_epoch_atomic
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Lock-free query of whether any mid-render-pass mirror copies are queued
    /// and awaiting flush back into canonical `VkBuffer`s.
    #[inline]
    #[must_use]
    pub(crate) fn has_deferred_mirrors_fast(&self) -> bool {
        self.has_deferred_mirrors
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Update the lock-free deferred-mirror presence flag (called by `CommandRecorder`).
    #[inline]
    pub(crate) fn set_has_deferred_mirrors(&self, has: bool) {
        self.has_deferred_mirrors
            .store(has, std::sync::atomic::Ordering::Release);
    }

    /// Lock-free query of whether any queued mid-render-pass mirror copy
    /// targets a BDA-exposed buffer.
    #[inline]
    #[must_use]
    pub(crate) fn has_bda_deferred_mirrors_fast(&self) -> bool {
        (self.recorder_flags_fast() & Self::REC_FLAG_HAS_BDA_DEFERRED_MIRRORS) != 0
    }

    /// Update the lock-free BDA deferred-mirror presence flag. Mirrors that are gone are
    /// not published either.
    #[inline]
    pub(crate) fn set_has_bda_deferred_mirrors(&self, has: bool) {
        self.set_recorder_flag(Self::REC_FLAG_HAS_BDA_DEFERRED_MIRRORS, has);
        if !has {
            self.bda_mirrors_published
                .store(false, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether raw device address reads have to see the queued mirrors of BDA-exposed
    /// buffers.
    #[inline]
    #[must_use]
    pub(crate) fn are_bda_mirrors_published_fast(&self) -> bool {
        self.bda_mirrors_published
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Make the queued mirrors of BDA-exposed buffers visible to raw device address reads:
    /// the next draw with such reads writes them back first. Returns whether there are any
    /// that were not published yet.
    pub(crate) fn publish_bda_mirrors(&self) -> bool {
        self.has_bda_deferred_mirrors_fast()
            && !self
                .bda_mirrors_published
                .swap(true, std::sync::atomic::Ordering::AcqRel)
    }

    /// Note that the guest invalidated its shader data cache: from here on, shaders have to
    /// see earlier inline uniform buffer updates through raw device addresses too.
    #[inline]
    pub(crate) fn bump_shader_data_inval_gen(&self) {
        self.shader_data_inval_gen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.shader_data_inval_pending
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Whether a shader data cache invalidation is still pending for the next
    /// BDA draw/dispatch.
    #[inline]
    #[must_use]
    pub(crate) fn shader_data_inval_pending(&self) -> bool {
        self.shader_data_inval_pending
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Clears [`Self::shader_data_inval_pending`] once a BDA draw/dispatch has
    /// observed zero queued mirrors.
    #[inline]
    pub(crate) fn clear_shader_data_inval_pending(&self) {
        self.shader_data_inval_pending
            .store(false, std::sync::atomic::Ordering::Release);
    }

    /// Generation of the guest's shader data cache, see
    /// [`Self::bump_shader_data_inval_gen`].
    #[inline]
    #[must_use]
    pub(crate) fn shader_data_inval_gen(&self) -> u64 {
        self.shader_data_inval_gen
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Note a mirror of a BDA-exposed buffer that only has to be written back for shaders
    /// using raw device addresses once the guest invalidates its shader data cache.
    pub(crate) fn note_ubo_inline_mirror(&self) {
        // One that was queued earlier stays the first to go out of date.
        let _ = self.ubo_inline_mirror_gen.compare_exchange(
            0,
            self.shader_data_inval_gen(),
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        );
    }

    /// Forget the mirrors [`Self::note_ubo_inline_mirror`] was called for.
    #[inline]
    pub(crate) fn clear_ubo_inline_mirrors(&self) {
        self.ubo_inline_mirror_gen
            .store(0, std::sync::atomic::Ordering::Release);
        self.shader_data_inval_pending
            .store(false, std::sync::atomic::Ordering::Release);
    }

    /// [`Self::shader_data_inval_gen`] as of the oldest queued mirror that
    /// [`Self::note_ubo_inline_mirror`] was called for, or `0` without any.
    #[inline]
    #[must_use]
    pub(crate) fn ubo_inline_mirror_gen(&self) -> u64 {
        self.ubo_inline_mirror_gen
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Lock-free query of whether a strict guest sync is waiting for the open
    /// render pass to end before its command buffer is submitted.
    #[inline]
    #[must_use]
    pub(crate) fn strict_flush_pending_fast(&self) -> bool {
        (self.recorder_flags_fast() & Self::REC_FLAG_STRICT_FLUSH_PENDING) != 0
    }

    /// Update the lock-free deferred strict-sync flag (called by `CommandRecorder`).
    #[inline]
    pub(crate) fn set_strict_flush_pending(&self, pending: bool) {
        self.set_recorder_flag(Self::REC_FLAG_STRICT_FLUSH_PENDING, pending);
    }

    /// Lock-free query of whether the currently recording command buffer slot
    /// holds unsubmitted readback snapshots.
    #[inline]
    #[must_use]
    pub(crate) fn active_slot_has_readbacks_fast(&self) -> bool {
        (self.recorder_flags_fast() & Self::REC_FLAG_ACTIVE_SLOT_HAS_READBACKS) != 0
    }

    /// Update the lock-free unsubmitted-readback presence flag (called by `CommandRecorder`).
    #[inline]
    pub(crate) fn set_active_slot_has_readbacks(&self, has: bool) {
        self.set_recorder_flag(Self::REC_FLAG_ACTIVE_SLOT_HAS_READBACKS, has);
    }

    /// Lock-free query of whether an idle render thread may submit the open command
    /// buffer once the GPU has run out of work.
    #[inline]
    #[must_use]
    pub(crate) fn idle_kick_eligible_fast(&self) -> bool {
        self.idle_kick_eligible
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Update the lock-free idle-kick flag (called by `CommandRecorder`).
    #[inline]
    pub(crate) fn set_idle_kick_eligible(&self, v: bool) {
        self.idle_kick_eligible
            .store(v, std::sync::atomic::Ordering::Release);
    }

    /// Lock-free query of whether the open command buffer is worth submitting while a
    /// guest thread is blocked on a sync.
    #[inline]
    #[must_use]
    pub(crate) fn active_slot_has_work_fast(&self) -> bool {
        self.active_slot_has_work
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Update the lock-free open-work flag (called by `CommandRecorder`).
    #[inline]
    pub(crate) fn set_active_slot_has_work(&self, has: bool) {
        self.active_slot_has_work
            .store(has, std::sync::atomic::Ordering::Release);
    }

    /// Lock-free number of threads blocked in [`Self::wait_sync`] right now. The guest
    /// cannot queue more work from there, so an idle GPU stays idle unless it is
    /// given what is already recorded.
    #[inline]
    #[must_use]
    pub(crate) fn waiting_sync_threads_fast(&self) -> u32 {
        self.waiting_sync_threads
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Count the calling thread as blocked on a guest sync until the result is dropped.
    #[must_use]
    pub(crate) fn enter_sync_wait(&self) -> SyncWaitGuard<'_> {
        self.last_guest_sync_wait_frame
            .store(self.frame_number(), std::sync::atomic::Ordering::Relaxed);
        SyncWaitGuard::new(&self.waiting_sync_threads)
    }

    /// Whether a guest CPU thread is currently blocked on a sync or stalled
    /// waiting on one within the last 4 presented frames.
    #[inline]
    #[must_use]
    pub(crate) fn had_recent_guest_readback_stall(&self) -> bool {
        if self.waiting_sync_threads_fast() > 0 {
            return true;
        }
        let last = self
            .last_guest_sync_wait_frame
            .load(std::sync::atomic::Ordering::Relaxed);
        last != u32::MAX && self.frame_number().wrapping_sub(last) <= 4
    }

    /// Adjust the lock-free count of guest threads actively waiting in
    /// `wait_sync` (`+1` before `BatchStream::wait_sync_created`, `-1` on
    /// exit). Feeds `Self::waiting_sync_threads_fast` so `gal-render` stops
    /// deferring outside-pass strict syncs and readbacks while the guest waits.
    #[inline]
    pub fn note_guest_sync_waiter(&self, delta: i32) {
        match delta.cmp(&0) {
            std::cmp::Ordering::Greater => {
                self.last_guest_sync_wait_frame
                    .store(self.frame_number(), std::sync::atomic::Ordering::Relaxed);
                self.waiting_sync_threads
                    .fetch_add(delta.unsigned_abs(), std::sync::atomic::Ordering::AcqRel);
            }
            std::cmp::Ordering::Less => {
                self.waiting_sync_threads
                    .fetch_sub(delta.unsigned_abs(), std::sync::atomic::Ordering::AcqRel);
            }
            std::cmp::Ordering::Equal => {}
        }
    }

    /// Highest submission id urgently awaited by a live `wait_sync` /
    /// `wait_or_flush_submission` caller (`0` = none).
    #[inline]
    #[must_use]
    pub(crate) fn urgent_sync_sub_fast(&self) -> u64 {
        self.urgent_sync_sub
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Signal `gal-render` that a live thread urgently needs submission `sub_id`
    /// flushed out of the active command buffer.
    #[inline]
    pub(crate) fn request_urgent_sync_flush(&self, sub_id: u64) {
        if sub_id > 0 {
            self.urgent_sync_sub
                .fetch_max(sub_id, std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// Clear `urgent_sync_sub` once submissions up to `sub_id` have been flushed
    /// or retired, preserving any higher concurrent request.
    #[inline]
    pub(crate) fn clear_urgent_sync_sub_up_to(&self, sub_id: u64) {
        let mut cur = self
            .urgent_sync_sub
            .load(std::sync::atomic::Ordering::Relaxed);
        while cur != 0 && cur <= sub_id {
            match self.urgent_sync_sub.compare_exchange_weak(
                cur,
                0,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }

    /// Increment the mid-render-pass buffer mirror epoch after flushing all
    /// deferred mirror copies into canonical `VkBuffer`s.
    ///
    /// Leaves `buf_resolve_gen_atomic` untouched (that counter tracks buffer
    /// deletion/clear) so canonical entries in `ResolvedBindings` and
    /// `CanonicalBufferCache` stay warm across mirror drains.
    #[inline]
    pub(crate) fn bump_mirror_epoch(&self) -> u64 {
        self.mirror_epoch_atomic
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            + 1
    }

    /// Lock-free generation of buffer resolution validity (bumped on buffer
    /// deletion or registry clear).
    #[inline]
    #[must_use]
    pub(crate) fn buf_resolve_gen_fast(&self) -> u64 {
        self.buf_resolve_gen_atomic
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Bump the buffer-resolution generation (invalidating per-draw cached
    /// resolved `VkBuffer` bindings).
    #[inline]
    pub(crate) fn bump_buf_resolve_gen(&self) {
        self.buf_resolve_gen_atomic
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// Lock-free per-handle-bucket mirror generation for `handle`.
    #[inline]
    #[must_use]
    pub(crate) fn mirror_bucket_gen_fast(&self, handle: ryujinx_graphics_gal::BufferHandle) -> u64 {
        let bucket = usize::try_from(handle.as_raw() & 63).unwrap_or(0);
        self.mirror_bucket_gen[bucket].load(std::sync::atomic::Ordering::Acquire)
    }

    /// Bit of `handle`'s mirror-generation bucket, for building the mask passed
    /// to [`Self::mirror_bucket_sum_fast`].
    #[inline]
    #[must_use]
    pub(crate) const fn mirror_bucket_bit(handle: ryujinx_graphics_gal::BufferHandle) -> u64 {
        1u64 << (handle.as_raw() & 63)
    }

    /// Sum of the mirror generations of every bucket in `mask`. Generations only
    /// grow, so an unchanged sum means no buffer in those buckets was mirrored.
    #[inline]
    #[must_use]
    pub(crate) fn mirror_bucket_sum_fast(&self, mut mask: u64) -> u64 {
        let mut sum = 0u64;
        while mask != 0 {
            let bucket = mask.trailing_zeros() as usize;
            sum = sum.wrapping_add(
                self.mirror_bucket_gen[bucket].load(std::sync::atomic::Ordering::Acquire),
            );
            mask &= mask - 1;
        }
        sum
    }

    /// Lock-free counter bumped whenever a `VkBuffer` is deleted or cleared.
    #[inline]
    #[must_use]
    pub(crate) fn buf_delete_gen_fast(&self) -> u64 {
        self.buf_delete_gen_atomic
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Bump the buffer-deletion generation (invalidating persistent buffer descriptor sets).
    #[inline]
    pub(crate) fn bump_buf_delete_gen(&self) {
        self.buf_delete_gen_atomic
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.bump_draw_inval_epoch();
    }

    /// Lock-free global mid-pass mirror write counter.
    #[inline]
    #[must_use]
    pub(crate) fn mirror_write_gen_fast(&self) -> u64 {
        self.mirror_write_gen_atomic
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Bump only the bucket mirror generation for `handle` when a mid-pass mirror
    /// is recorded, keeping unrelated handles warm in `ResolvedBindings`.
    ///
    /// The global counter moves both before and after the bucket: a reader that
    /// sees the new bucket value also sees the counter change, and a reader that
    /// just missed the bucket value is sent back to check it again.
    #[inline]
    pub(crate) fn bump_mirror_bucket_gen(&self, handle: ryujinx_graphics_gal::BufferHandle) {
        let bucket = usize::try_from(handle.as_raw() & 63).unwrap_or(0);
        self.mirror_write_gen_atomic
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.mirror_bucket_gen[bucket].fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.mirror_write_gen_atomic
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// End any currently open render pass (flushing deferred mid-pass buffer
    /// mirrors into canonical `VkBuffer`s) without submitting the command buffer.
    pub(crate) fn end_render_pass_reason(&self, reason: u8) {
        self.recorder.lock().end_render_pass_reason(self, reason);
    }

    /// Monotonic Vulkan 1.2 timeline semaphore signaled with `sub_id` on every
    /// queue submission (or `vk::Semaphore::null()` if unsupported).
    #[inline]
    #[must_use]
    pub(crate) const fn timeline_semaphore(&self) -> vk::Semaphore {
        self.timeline_sem
    }

    /// Sparse-binding timeline semaphore and pending wait value to attach to
    /// the next `vkQueueSubmit` (consumes the pending value atomically).
    #[inline]
    #[must_use]
    pub(crate) fn take_pending_sparse_wait(&self) -> Option<(vk::Semaphore, u64)> {
        if self.sparse_timeline_sem == vk::Semaphore::null() {
            return None;
        }
        let val = self
            .pending_sparse_wait_val
            .swap(0, std::sync::atomic::Ordering::AcqRel);
        (val > 0).then_some((self.sparse_timeline_sem, val))
    }

    /// Give back what [`Self::take_pending_sparse_wait`] returned, for a submission that
    /// failed: the next one waits instead.
    pub(crate) fn restore_pending_sparse_wait(&self, value: u64) {
        self.pending_sparse_wait_val
            .fetch_max(value, std::sync::atomic::Ordering::Release);
    }

    /// Whether the next submission waits for sparse memory to be bound.
    pub(crate) fn has_pending_sparse_wait(&self) -> bool {
        self.pending_sparse_wait_val
            .load(std::sync::atomic::Ordering::Acquire)
            > 0
    }

    /// Lock-free wait until the GPU timeline semaphore reaches `target_sub`.
    /// Caller must guarantee `target_sub` has already been submitted to `self.queue`.
    fn wait_timeline_value(&self, target_sub: u64, reason: u8) -> Result<(), VulkanError> {
        if target_sub == 0 || self.retired_submission_id_fast() >= target_sub {
            return Ok(());
        }
        // Fast non-blocking poll of the GPU timeline counter before blocking.
        // SAFETY: `timeline_sem` is a valid Vulkan 1.2 timeline semaphore;
        // `get_semaphore_counter_value` is thread-safe without holding `recorder`.
        let cur = unsafe { self.device.get_semaphore_counter_value(self.timeline_sem) }
            .inspect_err(|&err| self.note_device_lost(err, "get_semaphore_counter_value"))?;
        if cur >= target_sub {
            self.set_retired_submission_id_fast(cur);
            let _ = self.advance_retired_sync(cur);
            return Ok(());
        }
        let wait_t0 =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        let sems = [self.timeline_sem];
        let vals = [target_sub];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        // SAFETY: `timeline_sem` is a valid timeline semaphore and `target_sub`
        // has already been submitted; `wait_semaphores` requires no external sync.
        self.wait_for_gpu_sub("wait_semaphores", Some(target_sub), |timeout| unsafe {
            self.device.wait_semaphores(&info, timeout)
        })?;
        if let Some(t0) = wait_t0 {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            ryujinx_common::performance_counter::perf_prof::record_vk_wait_fence(ns);
            ryujinx_common::performance_counter::perf_prof::record_vk_wait_reason(reason, ns);
        }
        self.set_retired_submission_id_fast(target_sub);
        let _ = self.advance_retired_sync(target_sub);
        Ok(())
    }

    /// Lock the cached render-pass and framebuffer store.
    pub(crate) fn rp_cache(
        &self,
    ) -> parking_lot::MutexGuard<'_, crate::render_pass::RenderPassCache> {
        self.rp_cache.lock()
    }

    /// Lock the cached descriptor-set-layout and pipeline-layout store.
    pub(crate) fn layout_cache(
        &self,
    ) -> parking_lot::MutexGuard<'_, crate::pipeline_cache::PipelineLayoutCache> {
        self.layout_cache.lock()
    }

    /// Lock the application-level graphics and compute pipeline cache. It is unlocked again
    /// whenever the driver compiles something for it.
    pub(crate) fn pso_cache(&self) -> crate::pipeline_cache::PsoCacheGuard<'_> {
        crate::pipeline_cache::PsoCacheGuard::lock(&self.pso_cache)
    }

    /// Fallback 64 KiB zeroed buffer for unbound buffer slots / zero vertex attrs.
    #[must_use]
    pub(crate) const fn dummy_buffer(&self) -> vk::Buffer {
        self.dummy.buffer
    }

    /// Fallback texel buffer view over the dummy buffer.
    #[must_use]
    pub(crate) const fn dummy_buffer_view(&self) -> vk::BufferView {
        self.dummy.buffer_view
    }

    /// Fallback 1x1 black image view for unbound sampled/storage image slots.
    #[must_use]
    pub(crate) const fn dummy_image_view(&self) -> vk::ImageView {
        self.dummy.image_view
    }

    /// Returns `true` if `view` is null or any device-owned permanent dummy
    /// `VkImageView` (which lives until device teardown and never retires via
    /// `defer_drop`, so persistent descriptor reverse maps can skip it).
    #[inline]
    #[must_use]
    pub(crate) fn is_dummy_image_view(&self, view: vk::ImageView) -> bool {
        view == vk::ImageView::null()
            || view == self.dummy.image_view
            || view == self.dummy.image_view_2d_array
            || view == self.dummy.image_view_cube
            || self.dummy.image_view_cube_array == Some(view)
            || view == self.dummy.image_view_1d
            || view == self.dummy.image_view_1d_array
            || view == self.dummy.image_view_3d
    }

    /// Fallback 1x1 black image view matching the shader's declared
    /// `VkImageViewType` (`1D`, `1D_ARRAY`, `2D`, `2D_ARRAY`, `3D`, `CUBE`,
    /// `CUBE_ARRAY`) so unbound descriptor slots never violate
    /// `VUID-vkCmdDraw-viewType-07752`.
    #[must_use]
    pub(crate) const fn dummy_image_view_for(&self, view_type: vk::ImageViewType) -> vk::ImageView {
        match view_type {
            vk::ImageViewType::TYPE_1D => self.dummy.image_view_1d,
            vk::ImageViewType::TYPE_1D_ARRAY => self.dummy.image_view_1d_array,
            vk::ImageViewType::TYPE_2D_ARRAY => self.dummy.image_view_2d_array,
            vk::ImageViewType::TYPE_3D => self.dummy.image_view_3d,
            vk::ImageViewType::CUBE => self.dummy.image_view_cube,
            vk::ImageViewType::CUBE_ARRAY => match self.dummy.image_view_cube_array {
                Some(v) => v,
                None => self.dummy.image_view_cube,
            },
            _ => self.dummy.image_view,
        }
    }

    /// Query optimal-tiling format features supported by the physical device
    /// for `format`.
    #[must_use]
    pub(crate) fn optimal_tiling_features(&self, format: vk::Format) -> vk::FormatFeatureFlags {
        if format == vk::Format::UNDEFINED {
            return vk::FormatFeatureFlags::empty();
        }
        // SAFETY: `self.physical_device` belongs to `self.instance`.
        unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical_device, format)
                .optimal_tiling_features
        }
    }

    /// Fallback nearest clamp-to-edge sampler for unbound sampler slots.
    #[must_use]
    pub(crate) const fn dummy_sampler(&self) -> vk::Sampler {
        self.dummy.sampler
    }

    /// Submit the active batched command buffer asynchronously (no CPU stall).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if submission fails.
    pub(crate) fn flush(&self) -> Result<Option<u64>, VulkanError> {
        self.flush_inner(None)
    }

    /// Tagged variant of [`Self::flush`] attributing any open render-pass break
    /// to `cause` when `RYUJINX_DIAG_STATS` is enabled.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if submission fails.
    pub(crate) fn flush_tagged(
        &self,
        cause: crate::cb_pool::FlushRpCause,
    ) -> Result<Option<u64>, VulkanError> {
        self.flush_inner(Some(cause))
    }

    fn flush_inner(
        &self,
        cause: Option<crate::cb_pool::FlushRpCause>,
    ) -> Result<Option<u64>, VulkanError> {
        if self.flushes_count_as_frames() {
            self.release_unused_sparse_memory();
        }
        let mut rec = self.recorder.lock();
        let res = match cause {
            Some(cause) => rec.flush_tagged(self, cause),
            None => rec.flush(self),
        };
        if self.flushes_count_as_frames() {
            let frame = self.advance_frame_number();
            rec.set_frame_number(frame);
        }
        res
    }

    /// Whether every [`Self::flush`] counts as a frame, because no present pass does.
    fn flushes_count_as_frames(&self) -> bool {
        !self.headless_surface_supported
            && !self
                .has_seen_present_pass
                .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Submit the work of a frame that is not presented. It counts as one nevertheless, so
    /// that everything that depends on the age of resources goes on.
    pub(crate) fn flush_unpresented_frame(&self) -> Result<Option<u64>, VulkanError> {
        let flushed = self.flush_tagged(crate::cb_pool::FlushRpCause::Present);
        if !self.flushes_count_as_frames() {
            self.release_unused_sparse_memory();
            let frame = self.advance_frame_number();
            self.recorder.lock().set_frame_number(frame);
        }
        flushed
    }

    /// Flush all recorded commands and wait for all in-flight GPU work to finish.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if submission or waiting fails.
    pub(crate) fn flush_and_wait(&self) -> Result<(), VulkanError> {
        self.recorder.lock().flush_and_wait(self)
    }

    /// Wait until all GPU work prior to guest sync `id` has completed.
    /// Polls the Vulkan 1.2 timeline semaphore counter FIRST (before touching
    /// `sync_sub_map` or `self.recorder`) so already-retired syncs return with
    /// zero lock contention against `gal-render`.
    pub(crate) fn wait_sync(&self, id: u64) {
        if id == 0 || id <= self.highest_retired_sync_fast() {
            return;
        }
        if self.timeline_sem != vk::Semaphore::null() {
            // Check already-observed retired submission lock-free before calling into
            // the Vulkan driver (`vkGetSemaphoreCounterValue`).
            if id <= self.advance_retired_sync(self.retired_submission_id_fast()) {
                return;
            }
            // Fast lock-free GPU timeline counter poll before touching `sync_sub_map`
            // or `self.recorder`: kills guest-CPU contention with `gal-render` when
            // the submission has already retired on the GPU.
            if id <= self.advance_retired_sync(self.poll_retired_submission()) {
                return;
            }
            let Some(sub_id) = self.sync_sub_map.read().get(&id).copied() else {
                return;
            };
            if sub_id == 0 || sub_id <= self.retired_submission_id_fast() {
                return;
            }
            if sub_id < self.current_submission_id_fast() {
                // Submit any deferred strict sync or unsubmitted readback
                // snapshot sitting outside a render pass in the active command
                // buffer (K+1) before blocking on an earlier in-flight
                // submission (K), so the GPU executes K+1 immediately after K
                // instead of stalling the next fault behind idle deferral.
                // Anything else follows once it is large enough and nothing is
                // queued behind K, as the guest cannot add to it from here.
                let _waiting = self.enter_sync_wait();
                if self.strict_flush_pending_fast()
                    || self.active_slot_has_readbacks_fast()
                    || self.active_slot_has_work_fast()
                {
                    if let Some(mut rec) = self.recorder.try_lock() {
                        rec.flush_deferred_if_outside_render_pass(self);
                        rec.kick_for_blocked_guest(self);
                    }
                }
                let _ = self.wait_timeline_value(sub_id, 4);
                return;
            }
            // `sub_id` is still sitting unsubmitted in the active command
            // buffer: advertise urgency to `gal-render` so `note_command`
            // flushes immediately rather than starving us behind draw bursts.
            let _waiting = self.enter_sync_wait();
            self.request_urgent_sync_flush(sub_id);
            if sub_id < self.current_submission_id_fast() {
                let _ = self.wait_timeline_value(sub_id, 4);
            } else {
                let target_sub = self.recorder.lock().prepare_wait_sync(self, id);
                if let Some(target_sub) = target_sub {
                    let _ = self.wait_timeline_value(target_sub, 4);
                }
            }
            return;
        }
        self.recorder.lock().wait_sync(self, id);
    }

    /// Block until submission `sub_id` has retired on the GPU (no-op if already
    /// retired or `sub_id == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if waiting on a fence or timeline semaphore fails.
    pub(crate) fn wait_submission(&self, sub_id: u64) -> Result<(), VulkanError> {
        if sub_id == 0 || self.retired_submission_id_fast() >= sub_id {
            return Ok(());
        }
        if self.timeline_sem != vk::Semaphore::null() && sub_id < self.current_submission_id_fast()
        {
            return self.wait_timeline_value(sub_id, 2);
        }
        self.recorder.lock().wait_submission(self, sub_id)
    }

    /// Flush the active command buffer if it owns `sub_id`, then wait until
    /// `sub_id` has retired on the GPU.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if flushing or waiting fails.
    pub(crate) fn wait_or_flush_submission(&self, sub_id: u64) -> Result<(), VulkanError> {
        self.wait_or_flush_submission_tagged(sub_id, 5)
    }

    /// Tagged variant of [`Self::wait_or_flush_submission`] (`5=buf`, `6=qry`).
    pub(crate) fn wait_or_flush_submission_tagged(
        &self,
        sub_id: u64,
        reason: u8,
    ) -> Result<(), VulkanError> {
        if sub_id == 0 || self.retired_submission_id_fast() >= sub_id {
            return Ok(());
        }
        if self.timeline_sem != vk::Semaphore::null() {
            let submitted = if sub_id < self.current_submission_id_fast() {
                true
            } else {
                let _waiting = self.enter_sync_wait();
                self.request_urgent_sync_flush(sub_id);
                if sub_id < self.current_submission_id_fast() {
                    true
                } else {
                    let mut rec = self.recorder.lock();
                    if rec.retired_submission_id() >= sub_id {
                        self.clear_urgent_sync_sub_up_to(sub_id);
                        return Ok(());
                    }
                    if rec.has_active_slot() && sub_id >= rec.current_submission_id() {
                        let cause = if reason == 6 {
                            crate::cb_pool::FlushRpCause::WaitQuery
                        } else {
                            crate::cb_pool::FlushRpCause::WaitBuf
                        };
                        let _ = rec.flush_tagged(self, cause)?;
                    }
                    self.clear_urgent_sync_sub_up_to(sub_id);
                    sub_id < rec.current_submission_id()
                }
            };
            if submitted {
                let _waiting = self.enter_sync_wait();
                if self.strict_flush_pending_fast()
                    || self.active_slot_has_readbacks_fast()
                    || self.active_slot_has_work_fast()
                {
                    if let Some(mut rec) = self.recorder.try_lock() {
                        rec.flush_deferred_if_outside_render_pass(self);
                        rec.kick_for_blocked_guest(self);
                    }
                }
                return self.wait_timeline_value(sub_id, reason);
            }
            return Ok(());
        }
        self.recorder.lock().wait_or_flush_submission(self, sub_id)
    }

    /// Registers the primary pipeline's lock-free counter readiness atomics.
    pub(crate) fn register_primary_counters(&self, state: Arc<CounterReadyState>) {
        let _ = self.primary_counters.set(state);
    }

    /// Notes that a counter span resolved (e.g. out-of-band via `try_resolve`
    /// or `flush_and_resolve`), bumping `resolved_counter_gen` so subsequent
    /// generation-gated writeback sweeps observe the new result.
    #[inline]
    pub(crate) fn note_counter_resolved(&self) {
        if let Some(state) = self.primary_counters.get() {
            state
                .resolved_counter_gen
                .fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// Lock-free monotonic generation bumped whenever any counter event on the
    /// primary counter manager finishes resolving (`u64::MAX` if uninitialized).
    #[must_use]
    pub fn resolved_counter_generation(&self) -> u64 {
        self.primary_counters.get().map_or(u64::MAX, |state| {
            state
                .resolved_counter_gen
                .load(std::sync::atomic::Ordering::Acquire)
        })
    }

    /// Lock-free throttled timeline semaphore poll returning the highest known
    /// retired submission ID, querying Vulkan at most once per `interval_us`.
    /// Caller MUST ensure `self.timeline_sem != null`.
    #[inline]
    #[must_use]
    pub(crate) fn poll_retired_submission_throttled_us(
        &self,
        interval_us: u64,
        last_poll_us: &std::sync::atomic::AtomicU64,
    ) -> u64 {
        let now_us = u64::try_from(self.epoch_instant.elapsed().as_micros())
            .unwrap_or(u64::MAX)
            .max(1);
        let last_us = last_poll_us.load(std::sync::atomic::Ordering::Relaxed);
        if last_us != 0 && now_us.saturating_sub(last_us) < interval_us {
            return self.retired_submission_id_fast();
        }
        last_poll_us.store(now_us, std::sync::atomic::Ordering::Relaxed);
        self.poll_retired_submission()
    }

    /// Lock-free 20 µs throttled timeline semaphore poll returning the highest
    /// known retired submission ID. Caller MUST ensure `self.timeline_sem != null`.
    #[inline]
    #[must_use]
    pub(crate) fn poll_retired_submission_throttled(&self) -> u64 {
        const TIMELINE_POLL_INTERVAL_US: u64 = 20;
        self.poll_retired_submission_throttled_us(
            TIMELINE_POLL_INTERVAL_US,
            &self.last_nonblocking_reclaim_us,
        )
    }

    /// Lock-free read-only check for whether
    /// [`crate::queries::VulkanCounters::update_counters`] has completed counter
    /// spans or a newly retired submission to reclaim.
    ///
    /// Never locks `self.recorder` or the counter mutex, and throttles timeline
    /// semaphore queries to `200 µs`.
    #[must_use]
    pub fn has_ready_counters(&self) -> bool {
        const COUNTER_POLL_INTERVAL_US: u64 = 200;
        let Some(state) = self.primary_counters.get() else {
            return false;
        };
        if state
            .immediate_resolve_seq
            .load(std::sync::atomic::Ordering::Acquire)
            > state
                .flushed_immediate_seq
                .load(std::sync::atomic::Ordering::Acquire)
        {
            return true;
        }
        if state.active_mask.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return false;
        }
        if self.timeline_sem == vk::Semaphore::null() {
            return true;
        }
        let retired = self.poll_retired_submission_throttled_us(
            COUNTER_POLL_INTERVAL_US,
            &state.last_counter_poll_us,
        );
        state.is_ready_for_retired(retired)
    }

    /// Lock-free deduplicating claim for `ThreadedRenderer::update_counters()`:
    /// returns `true` at most once per newly retired GPU submission, newly ready
    /// counter span (including `min_sub == 0`), or immediate pre-resolved span.
    #[must_use]
    pub fn try_claim_counter_update(&self) -> bool {
        const COUNTER_POLL_INTERVAL_US: u64 = 1500;
        thread_local! {
            static COUNTER_POLL_STRIDE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        }
        let Some(state) = self.primary_counters.get() else {
            return false;
        };
        let imm_seq = state
            .immediate_resolve_seq
            .load(std::sync::atomic::Ordering::Acquire);
        if imm_seq
            > state
                .enqueued_immediate_seq
                .load(std::sync::atomic::Ordering::Acquire)
            && state
                .enqueued_immediate_seq
                .fetch_max(imm_seq, std::sync::atomic::Ordering::AcqRel)
                < imm_seq
        {
            return true;
        }
        if state.active_mask.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return false;
        }
        if self.timeline_sem == vk::Semaphore::null() {
            let now_us = u64::try_from(self.epoch_instant.elapsed().as_micros())
                .unwrap_or(u64::MAX)
                .max(1);
            let last_us = state
                .last_counter_poll_us
                .load(std::sync::atomic::Ordering::Relaxed);
            if last_us != 0 && now_us.saturating_sub(last_us) < COUNTER_POLL_INTERVAL_US {
                return false;
            }
            return state
                .last_counter_poll_us
                .compare_exchange(
                    last_us,
                    now_us,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Relaxed,
                )
                .is_ok();
        }
        let stride = COUNTER_POLL_STRIDE.with(|cell| {
            let n = cell.get();
            cell.set(n.wrapping_add(1));
            n
        });
        let retired = if (stride & 15) != 0 {
            self.retired_submission_id_fast()
        } else {
            self.poll_retired_submission_throttled_us(
                COUNTER_POLL_INTERVAL_US,
                &state.last_counter_poll_us,
            )
        };
        state.try_claim_for_retired(retired)
    }

    /// Non-blockingly poll signaled in-flight fences and return the updated
    /// retired submission ID. Uses `try_lock` on `recorder` so OOM recovery
    /// triggered while the current thread already holds `recorder` (e.g.
    /// staging allocation inside recording) never self-deadlocks.
    #[must_use]
    pub(crate) fn reclaim_nonblocking(&self) -> u64 {
        let Some(mut rec) = self.recorder.try_lock() else {
            return self.retired_submission_id_fast();
        };
        let retired = rec.reclaim_nonblocking(self);
        drop(rec);
        if let Some(state) = self.primary_counters.get() {
            state
                .last_reclaimed_sub
                .fetch_max(retired, std::sync::atomic::Ordering::Release);
        }
        retired
    }

    /// Throttled variant of [`Self::reclaim_nonblocking`] for hot buffer upload
    /// loops (`BufferRegistry::set_data`): uses a short 20 µs lock-free timeline
    /// poll when Vulkan 1.2 timeline semaphores are available so retired BDA
    /// submissions unlock direct CPU writes quickly, and falls back to 200 µs
    /// throttled fence polling otherwise.
    #[inline]
    #[must_use]
    pub(crate) fn reclaim_nonblocking_throttled(&self) -> u64 {
        const FENCE_POLL_INTERVAL_US: u64 = 200;
        if self.timeline_sem != vk::Semaphore::null() {
            return self.poll_retired_submission_throttled();
        }
        let now_us = u64::try_from(self.epoch_instant.elapsed().as_micros())
            .unwrap_or(u64::MAX)
            .max(1);
        let last_us = self
            .last_nonblocking_reclaim_us
            .load(std::sync::atomic::Ordering::Relaxed);
        if last_us != 0 && now_us.saturating_sub(last_us) < FENCE_POLL_INTERVAL_US {
            return self.retired_submission_id_fast();
        }
        self.last_nonblocking_reclaim_us
            .store(now_us, std::sync::atomic::Ordering::Relaxed);
        self.reclaim_nonblocking()
    }

    /// Free all empty allocator blocks back to the Vulkan driver.
    fn reclaim_empty_blocks(&self) -> u64 {
        self.allocator.as_ref().map_or(0, |allocator| {
            allocator
                .lock()
                .expect("allocator lock")
                .reclaim_empty_blocks()
        })
    }

    /// Give back the memory of finished GPU work and of empty blocks without waiting for
    /// anything. If there was some, the next [`Self::vram_usage_mib`] sees the effect.
    fn reclaim_vram_nonblocking(&self) {
        let retired = self.retired_submission_id_fast();
        // Images with memory of their own are freed as their last submission retires.
        let has_retired = self.reclaim_nonblocking() != retired;
        if self.reclaim_empty_blocks() > 0 || has_retired {
            self.vram_budget_cache.lock().2 = 0;
        }
    }

    /// Destroy every prewarmed pipeline that has not been used yet to give its VRAM
    /// back. Their first use compiles them again from the driver's pipeline cache.
    fn trim_prewarmed_pipelines(&self) {
        let graphics = self.graphics_prewarm.trim_live_handles();
        let compute = self.compute_prewarm.trim_live_handles();
        if graphics + compute > 0 {
            tracing::debug!(graphics, compute, "destroyed unused prewarmed pipelines");
        }
    }

    /// Wait only for the oldest already-submitted in-flight command buffer
    /// (`retired + 1`) via the timeline semaphore, reclaim its deferred
    /// resources, and free newly empty allocator blocks without draining later
    /// queued command buffers.
    fn wait_oldest_in_flight_submission(&self) -> bool {
        if self.timeline_sem == vk::Semaphore::null() {
            return false;
        }
        let retired = self.reclaim_nonblocking();
        let current = self.current_submission_id_fast();
        let oldest = retired.saturating_add(1);
        if oldest >= current {
            return false;
        }
        if self.wait_timeline_value(oldest, 3).is_err() {
            return false;
        }
        let _ = self.reclaim_nonblocking();
        let _ = self.reclaim_empty_blocks();
        true
    }

    /// Flush all pending GPU work, wait for retirement of all deferred resources,
    /// and release unused prewarmed pipelines and idle cached staging chunks to
    /// recover memory under OOM pressure.
    pub(crate) fn reclaim_memory_under_pressure(&self) {
        self.trim_prewarmed_pipelines();
        if let Some(mut rec) = self.recorder.try_lock() {
            let _ = rec.flush_and_wait(self);
            rec.release_free_staging(self);
        }
        let _ = self.reclaim_empty_blocks();
        let done_us = u64::try_from(self.epoch_instant.elapsed().as_micros())
            .unwrap_or(u64::MAX)
            .max(1);
        self.last_oom_reclaim_us
            .store(done_us, std::sync::atomic::Ordering::Relaxed);
    }

    /// Runs [`Self::reclaim_memory_under_pressure`] at most once per
    /// `cooldown_us` microseconds so burst overflow spilling into system RAM on
    /// 4 GiB GPUs does not stall the entire GPU pipeline on every allocation.
    /// Unused prewarmed pipelines are released every time, which never blocks.
    /// Returns `true` if reclamation ran.
    fn reclaim_memory_under_pressure_with_cooldown(&self, cooldown_us: u64) -> bool {
        let now_us = u64::try_from(self.epoch_instant.elapsed().as_micros())
            .unwrap_or(u64::MAX)
            .max(1);
        let last_us = self
            .last_oom_reclaim_us
            .load(std::sync::atomic::Ordering::Relaxed);
        if last_us != 0 && now_us.saturating_sub(last_us) < cooldown_us {
            self.trim_prewarmed_pipelines();
            return false;
        }
        self.reclaim_memory_under_pressure();
        true
    }

    /// Runs [`Self::reclaim_memory_under_pressure`] at most once per 250 ms.
    fn reclaim_memory_under_pressure_throttled(&self) -> bool {
        self.reclaim_memory_under_pressure_with_cooldown(250_000)
    }

    /// Allocates Vulkan device memory with staged OOM recovery: non-blocking
    /// retirement, throttled full deferred reclamation + staging release,
    /// exact-size dedicated allocation, optional host-visible fallback, and
    /// GPU-accessible non-`DEVICE_LOCAL` system-RAM overflow fallback (e.g.
    /// NVIDIA `memoryTypes[0]` for `IMAGE_TILING_OPTIMAL` textures on 4 GiB GPUs).
    ///
    /// Render targets (`texture_rt`) only reach the fallbacks after everything else
    /// was reclaimed: one stall costs less than drawing to system RAM from then on.
    /// On 4 GiB GPUs, sampled textures (`texture`) move there before VRAM is full.
    #[allow(clippy::too_many_arguments)]
    fn allocate_resilient(
        &self,
        name: &'static str,
        requirements: vk::MemoryRequirements,
        location: gpu_allocator::MemoryLocation,
        linear: bool,
        dedicated: gpu_allocator::vulkan::AllocationScheme,
        fallback_location: Option<gpu_allocator::MemoryLocation>,
        proactive_routable: bool,
        prefer_system_memory: bool,
        dedicated_class: DedicatedThresholdClass,
    ) -> Result<crate::memory::Allocation, VulkanError> {
        let mut alloc = self.allocate_resilient_inner(
            name,
            requirements,
            location,
            linear,
            dedicated,
            fallback_location,
            proactive_routable,
            prefer_system_memory,
            dedicated_class,
        )?;
        if name == "texture"
            && proactive_routable
            && alloc
                .memory_properties()
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            alloc.set_sampled_vram();
            self.vram_sampled_texture_bytes
                .fetch_add(alloc.size(), std::sync::atomic::Ordering::Relaxed);
        }
        Ok(alloc)
    }

    /// Inner implementation of [`Self::allocate_resilient`] so every
    /// `DEVICE_LOCAL` return path flows through one sampled-VRAM accounting hook.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn allocate_resilient_inner(
        &self,
        name: &'static str,
        requirements: vk::MemoryRequirements,
        location: gpu_allocator::MemoryLocation,
        linear: bool,
        dedicated: gpu_allocator::vulkan::AllocationScheme,
        fallback_location: Option<gpu_allocator::MemoryLocation>,
        proactive_routable: bool,
        prefer_system_memory: bool,
        dedicated_class: DedicatedThresholdClass,
    ) -> Result<crate::memory::Allocation, VulkanError> {
        use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};

        let try_alloc =
            |reqs: vk::MemoryRequirements,
             loc: gpu_allocator::MemoryLocation,
             scheme: AllocationScheme|
             -> Result<crate::memory::Allocation, gpu_allocator::AllocationError> {
                let mut guard = self
                    .allocator
                    .as_ref()
                    .expect("allocator")
                    .lock()
                    .expect("lock");
                let free_before = self.vram_suballocator_free_bytes();
                let alloc = guard.allocate(&AllocationCreateDesc {
                    name,
                    requirements: reqs,
                    location: loc,
                    linear,
                    allocation_scheme: scheme,
                })?;
                let free_after = self.vram_suballocator_free_bytes();
                drop(guard);
                if loc != gpu_allocator::MemoryLocation::Unknown
                    && alloc
                        .memory_properties()
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                {
                    let new_vram_bytes = if matches!(scheme, AllocationScheme::GpuAllocatorManaged)
                    {
                        free_after
                            .checked_sub(free_before)
                            .map_or(0, |grown| grown.saturating_add(alloc.size()))
                    } else {
                        alloc.size()
                    };
                    if new_vram_bytes > 0 {
                        self.note_device_local_alloc(new_vram_bytes);
                    }
                }
                Ok(alloc)
            };

        // Allocate large resources directly so they do not fragment or pin
        // oversized suballocator slabs when freed (4 MiB on <= 6 GiB GPUs with
        // ample allocation limits; 16 MiB on low-limit <= 6 GiB GPUs; 8 MiB on
        // > 6 GiB GPUs for attachment-capable depth/float RT formats even when
        // `is_sampler_hint == true`; 32 MiB otherwise on > 6 GiB GPUs).
        let dedicated_threshold = image_dedicated_threshold(
            self.is_low_vram_device(),
            self.max_memory_allocation_count,
            dedicated_class == DedicatedThresholdClass::AttachmentRtFormat,
        );
        let sys_dedicated_threshold = image_dedicated_threshold(
            self.is_low_vram_device(),
            self.max_memory_allocation_count,
            false,
        );
        let is_high_prio_rt = name == "texture_rt";
        // Tiny targets share blocks like any other small resource.
        let is_dedicated_rt = is_high_prio_rt
            && requirements.size >= RT_RESERVE_MIN_TEXTURE_BYTES
            && self.max_memory_allocation_count >= 4096;
        let initial_scheme =
            if requirements.size >= dedicated_threshold || name == "texture_ded" || is_dedicated_rt
            {
                dedicated
            } else {
                AllocationScheme::GpuAllocatorManaged
            };

        // On 4 GiB discrete GPUs, reserve the last `RT_RESERVE_MIB` of fast GDDR5
        // for high-priority 4K Render Targets / Depth Buffers (`texture_rt`) and
        // small hot textures by routing larger read-only non-RT sampled textures
        // (e.g. BC7/ASTC terrain/skybox arrays) to L2-cached system RAM once
        // headroom dips below it, preventing hard VRAM exhaustion
        // (`ERROR_DEVICE_LOST`) and PCIe spilling of active 4K RTs. Over budget,
        // small ones follow. A spilled texture stays there until it is evicted, so
        // first use what shared blocks have left, which takes no VRAM from
        // anything, and give back what is not in use.
        let spill_bits = if location == gpu_allocator::MemoryLocation::GpuOnly {
            requirements.memory_type_bits & self.non_device_local_type_mask
        } else {
            0
        };
        // Explicit Layer-2 in-place demotion to GPU-accessible system RAM
        // (valid for `VK_IMAGE_TILING_OPTIMAL` on discrete NVIDIA/AMD GPUs).
        // Share suballocator blocks below `dedicated_threshold` so demoting
        // 1,500+ cold RTs frees both VRAM and `VkDeviceMemory` slots under
        // `maxMemoryAllocationCount == 4096`, and track as routed (never
        // spilled) so `vram_spill_bytes()` stays 0.
        if prefer_system_memory && spill_bits != 0 {
            let mut sys_reqs = requirements;
            sys_reqs.memory_type_bits = spill_bits;
            let sys_alloc = if requirements.size < sys_dedicated_threshold {
                try_alloc(
                    sys_reqs,
                    gpu_allocator::MemoryLocation::Unknown,
                    AllocationScheme::GpuAllocatorManaged,
                )
                .or_else(|_| try_alloc(sys_reqs, gpu_allocator::MemoryLocation::Unknown, dedicated))
            } else {
                try_alloc(sys_reqs, gpu_allocator::MemoryLocation::Unknown, dedicated)
            };
            if let Ok(alloc) = sys_alloc {
                let (cnt, live_bytes) = self.record_routed_allocation(&alloc);
                if cnt == 1 {
                    let (used_mib, budget_mib) = self.vram_usage_mib();
                    tracing::info!(
                        name,
                        req_bytes = requirements.size,
                        used_mib,
                        budget_mib,
                        live_routed_mib = live_bytes / (1024 * 1024),
                        "demoting cold texture to GPU-accessible system memory"
                    );
                }
                return Ok(alloc);
            }
        }
        if !is_high_prio_rt
            && name == "texture"
            && spill_bits != 0
            && self.is_very_low_vram_discrete()
        {
            let (mut used_mib, mut budget_mib) = self.vram_usage_mib();
            // Tier A / A2: proactively route large pure read-only sampled
            // textures (`>= 64 MiB` unconditionally when budget is known;
            // `>= 32 MiB` above 75% budget) directly to system memory with zero
            // GPU stall and zero GPL trimming while below budget. Excludes 3D,
            // STORAGE, and attachment-capable images via `proactive_routable`.
            // Below budget, track as routed (zero spill-debt inflation); once
            // genuinely at/over budget, trim unused prewarmed graphics
            // libraries and record spill normally.
            if proactive_routable
                && huge_sampled_prefers_system_memory(requirements.size, used_mib, budget_mib)
            {
                if used_mib >= budget_mib
                    && self.graphics_prewarm.has_live_handles()
                    && self.graphics_prewarm.trim_live_handles() > 0
                {
                    self.vram_budget_cache.lock().2 = 0;
                }
                let mut spill_reqs = requirements;
                spill_reqs.memory_type_bits = spill_bits;
                if let Ok(mut alloc) = try_alloc(
                    spill_reqs,
                    gpu_allocator::MemoryLocation::Unknown,
                    initial_scheme,
                ) {
                    if used_mib < budget_mib {
                        let (cnt, live_bytes) = self.record_routed_allocation(&alloc);
                        if cnt == 1 {
                            tracing::info!(
                                name,
                                req_bytes = requirements.size,
                                used_mib,
                                budget_mib,
                                live_routed_mib = live_bytes / (1024 * 1024),
                                "proactively routing large sampled texture to system memory"
                            );
                        }
                    } else {
                        let (cnt, live_bytes) = self.record_spilled_allocation(&mut alloc);
                        if cnt == 1 {
                            tracing::info!(
                                name,
                                req_bytes = requirements.size,
                                used_mib,
                                budget_mib,
                                live_spill_mib = live_bytes / (1024 * 1024),
                                "VRAM full; routing large sampled texture to system memory"
                            );
                        }
                    }
                    return Ok(alloc);
                }
            }
            let try_existing = || {
                self.allocator
                    .as_ref()
                    .expect("allocator")
                    .lock()
                    .expect("lock")
                    .try_suballocate_existing(&AllocationCreateDesc {
                        name,
                        requirements,
                        location,
                        linear,
                        allocation_scheme: initial_scheme,
                    })
            };
            // Sampled-VRAM cap (`SAMPLED_VRAM_CAP_PCT`): prevent large pools of
            // pure read-only sampled textures from consuming more than 35% of
            // VRAM before render targets allocate. Always checks
            // `try_existing()` first so textures pack into existing free VRAM
            // block gaps at zero new VRAM cost, and never triggers GPL trimming
            // or reclaim while below budget.
            let live_sampled_bytes = self
                .vram_sampled_texture_bytes
                .load(std::sync::atomic::Ordering::Relaxed);
            if sampled_vram_cap_applies(
                requirements.size,
                live_sampled_bytes,
                budget_mib,
                proactive_routable,
            ) {
                if let Some(alloc) = try_existing() {
                    return Ok(alloc);
                }
                let mut spill_reqs = requirements;
                spill_reqs.memory_type_bits = spill_bits;
                if let Ok(mut alloc) = try_alloc(
                    spill_reqs,
                    gpu_allocator::MemoryLocation::Unknown,
                    initial_scheme,
                ) {
                    if used_mib < budget_mib {
                        let (cnt, live_bytes) = self.record_routed_allocation(&alloc);
                        if cnt == 1 {
                            tracing::info!(
                                name,
                                req_bytes = requirements.size,
                                used_mib,
                                budget_mib,
                                live_sampled_mib = live_sampled_bytes / (1024 * 1024),
                                live_routed_mib = live_bytes / (1024 * 1024),
                                "sampled VRAM cap active; proactively routing sampled texture to system memory"
                            );
                        }
                    } else {
                        let (cnt, live_bytes) = self.record_spilled_allocation(&mut alloc);
                        if cnt == 1 {
                            tracing::info!(
                                name,
                                req_bytes = requirements.size,
                                used_mib,
                                budget_mib,
                                live_sampled_mib = live_sampled_bytes / (1024 * 1024),
                                live_spill_mib = live_bytes / (1024 * 1024),
                                "VRAM full; routing sampled texture to system memory"
                            );
                        }
                    }
                    return Ok(alloc);
                }
            }
            if rt_reserve_applies_for_image(
                requirements.size,
                used_mib,
                budget_mib,
                proactive_routable,
            ) {
                if let Some(alloc) = try_existing() {
                    return Ok(alloc);
                }
                self.reclaim_vram_nonblocking();
                if self.graphics_prewarm.has_live_handles()
                    && self.graphics_prewarm.trim_live_handles() > 0
                {
                    self.vram_budget_cache.lock().2 = 0;
                }
                if let Some(alloc) = try_existing() {
                    return Ok(alloc);
                }
                (used_mib, budget_mib) = self.vram_usage_mib();
            }
            if rt_reserve_applies_for_image(
                requirements.size,
                used_mib,
                budget_mib,
                proactive_routable,
            ) {
                let mut spill_reqs = requirements;
                spill_reqs.memory_type_bits = spill_bits;
                // Smaller ones share blocks, as there can be a lot of them.
                // Below actual VRAM budget (`used_mib < budget_mib`), preemptive
                // RT-reserve routing is tracked as routed (not spill debt) so
                // `TextureCache` does not panic-evict & reload working-set textures
                // in a loop. Once genuinely over budget, record spill debt normally.
                if let Ok(mut alloc) = try_alloc(
                    spill_reqs,
                    gpu_allocator::MemoryLocation::Unknown,
                    initial_scheme,
                ) {
                    if used_mib < budget_mib {
                        let (cnt, live_bytes) = self.record_routed_allocation(&alloc);
                        if cnt == 1 {
                            tracing::info!(
                                name,
                                req_bytes = requirements.size,
                                used_mib,
                                budget_mib,
                                live_routed_mib = live_bytes / (1024 * 1024),
                                "VRAM RT reserve active; proactively routing sampled texture to system memory"
                            );
                        }
                    } else {
                        let (cnt, live_bytes) = self.record_spilled_allocation(&mut alloc);
                        if cnt == 1 {
                            tracing::info!(
                                name,
                                req_bytes = requirements.size,
                                used_mib,
                                budget_mib,
                                live_spill_mib = live_bytes / (1024 * 1024),
                                "VRAM RT reserve active; routing overflow sampled texture to system memory"
                            );
                        }
                    }
                    return Ok(alloc);
                }
            }
        }

        if let Ok(alloc) = try_alloc(requirements, location, initial_scheme) {
            return Ok(alloc);
        }

        let _ = self.reclaim_nonblocking();
        if is_high_prio_rt {
            self.trim_prewarmed_pipelines();
        }
        let _ = self.reclaim_empty_blocks();
        if let Ok(alloc) = try_alloc(requirements, location, initial_scheme) {
            return Ok(alloc);
        }

        // On 4 GiB discrete GPUs, non-RT allocations never trigger a blocking
        // `flush_and_wait()` stall when VRAM is full: try dedicated/fallback
        // and immediately spill into L2-cached system RAM with zero GPU drain.
        if !is_high_prio_rt && self.is_very_low_vram_discrete() {
            if let Ok(alloc) = try_alloc(requirements, location, dedicated) {
                return Ok(alloc);
            }
            if let Some(alt) = fallback_location {
                if let Ok(mut alloc) = try_alloc(requirements, alt, dedicated) {
                    if location == gpu_allocator::MemoryLocation::GpuOnly
                        && !alloc
                            .memory_properties()
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    {
                        let _ = self.record_spilled_allocation(&mut alloc);
                    }
                    return Ok(alloc);
                }
            }
            if spill_bits != 0 {
                let mut spill_reqs = requirements;
                spill_reqs.memory_type_bits = spill_bits;
                let spill_alloc = try_alloc(
                    spill_reqs,
                    gpu_allocator::MemoryLocation::Unknown,
                    initial_scheme,
                )
                .or_else(|_| {
                    try_alloc(
                        spill_reqs,
                        gpu_allocator::MemoryLocation::Unknown,
                        dedicated,
                    )
                });
                if let Ok(mut alloc) = spill_alloc {
                    let (cnt, live_bytes) = self.record_spilled_allocation(&mut alloc);
                    if cnt == 1 {
                        let (used_mib, budget_mib) = self.vram_usage_mib();
                        tracing::info!(
                            name,
                            req_bytes = requirements.size,
                            used_mib,
                            budget_mib,
                            live_spill_mib = live_bytes / (1024 * 1024),
                            "VRAM full; spilling overflow GPU resource to system memory (zero stall)"
                        );
                    }
                    return Ok(alloc);
                }
            }
        }

        // For high-priority 4K render targets / depth buffers (`texture_rt`),
        // first wait only on the oldest in-flight submission (`retired + 1`)
        // via timeline semaphore rather than draining all queued CBs. If that is
        // not enough, drain everything without any cooldown: resolution changes
        // allocate targets in bursts, and each one spilled below would be drawn
        // to over PCIe for the rest of its life.
        let reclaimed_full = if is_high_prio_rt {
            let _ = self.wait_oldest_in_flight_submission();
            if let Ok(alloc) = try_alloc(requirements, location, initial_scheme) {
                return Ok(alloc);
            }
            self.reclaim_memory_under_pressure();
            true
        } else {
            self.reclaim_memory_under_pressure_throttled()
        };
        if reclaimed_full {
            if let Ok(alloc) = try_alloc(requirements, location, initial_scheme) {
                return Ok(alloc);
            }
        }

        if let Ok(alloc) = try_alloc(requirements, location, dedicated) {
            return Ok(alloc);
        }

        if let Some(alt) = fallback_location {
            if let Ok(mut alloc) = try_alloc(requirements, alt, dedicated) {
                if location == gpu_allocator::MemoryLocation::GpuOnly
                    && !alloc
                        .memory_properties()
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                {
                    let _ = self.record_spilled_allocation(&mut alloc);
                }
                return Ok(alloc);
            }
        }

        // Discrete GPU system-RAM overflow fallback: on NVIDIA/AMD, `OPTIMAL`
        // images do not support `HOST_VISIBLE` (`CpuToGpu`) memory types, but
        // do expose a non-`DEVICE_LOCAL`, non-`HOST_VISIBLE` system-RAM memory
        // type (e.g. NVIDIA `memoryTypes[0]`, Heap 1) selected by masking out
        // `DEVICE_LOCAL` bits and requesting `MemoryLocation::Unknown`.
        if spill_bits != 0 {
            let mut spill_reqs = requirements;
            spill_reqs.memory_type_bits = spill_bits;
            let spill_alloc = try_alloc(
                spill_reqs,
                gpu_allocator::MemoryLocation::Unknown,
                initial_scheme,
            )
            .or_else(|_| {
                try_alloc(
                    spill_reqs,
                    gpu_allocator::MemoryLocation::Unknown,
                    dedicated,
                )
            });
            if let Ok(mut alloc) = spill_alloc {
                let (cnt, live_bytes) = self.record_spilled_allocation(&mut alloc);
                if cnt == 1 {
                    let (used_mib, budget_mib) = self.vram_usage_mib();
                    tracing::info!(
                        name,
                        req_bytes = requirements.size,
                        used_mib,
                        budget_mib,
                        live_spill_mib = live_bytes / (1024 * 1024),
                        "VRAM full; spilling overflow GPU resource to system memory"
                    );
                }
                return Ok(alloc);
            }
        }

        // If full blocking reclamation was skipped by the throttle and
        // overflow fallback was unavailable or failed, force one full drain now.
        if !reclaimed_full {
            self.reclaim_memory_under_pressure();
            if let Ok(alloc) = try_alloc(requirements, location, initial_scheme) {
                return Ok(alloc);
            }
            if let Ok(alloc) = try_alloc(requirements, location, dedicated) {
                return Ok(alloc);
            }
            if let Some(alt) = fallback_location {
                if let Ok(mut alloc) = try_alloc(requirements, alt, dedicated) {
                    if location == gpu_allocator::MemoryLocation::GpuOnly
                        && !alloc
                            .memory_properties()
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    {
                        let _ = self.record_spilled_allocation(&mut alloc);
                    }
                    return Ok(alloc);
                }
            }
            if spill_bits != 0 {
                let mut spill_reqs = requirements;
                spill_reqs.memory_type_bits = spill_bits;
                if let Ok(mut alloc) = try_alloc(
                    spill_reqs,
                    gpu_allocator::MemoryLocation::Unknown,
                    dedicated,
                ) {
                    let _ = self.record_spilled_allocation(&mut alloc);
                    return Ok(alloc);
                }
            }
        }

        let (alloc_mib, reserved_mib, block_count, top_allocs) = {
            let report = self
                .allocator
                .as_ref()
                .expect("allocator")
                .lock()
                .expect("lock")
                .report();
            let mut by_name: std::collections::HashMap<&str, (usize, u64)> =
                std::collections::HashMap::new();
            for &(alloc_name, size) in &report.allocations {
                let entry = by_name.entry(alloc_name).or_insert((0, 0));
                entry.0 += 1;
                entry.1 += size;
            }
            let mut summary: Vec<String> = by_name
                .into_iter()
                .map(|(n, (cnt, sz))| format!("{n}:{cnt}={}MiB", sz / (1024 * 1024)))
                .collect();
            summary.sort();
            (
                report.allocated_bytes / (1024 * 1024),
                report.reserved_bytes / (1024 * 1024),
                report.block_count,
                summary.join(", "),
            )
        };
        let (used_mib, budget_mib) = self.vram_usage_mib();
        tracing::error!(
            name,
            req_bytes = requirements.size,
            used_mib,
            budget_mib,
            alloc_mib,
            reserved_mib,
            block_count,
            top_allocs = %top_allocs,
            "Vulkan memory allocation failed after OOM reclamation"
        );
        try_alloc(requirements, location, dedicated)
            .map_err(|e| VulkanError::Allocator(e.to_string()))
    }

    /// Print a live Vulkan memory & allocator breakdown to stderr (`RYUJINX_DIAG_STATS=1`).
    pub(crate) fn dump_diag_stats(&self) {
        if let Some(report) = self.driver_cache.stats().take_report() {
            let (_, compiling, _) = self.pipeline_stats();
            eprintln!(
                "[diag-pso] count/slow/time since the last report: {report} | compiling={compiling}"
            );
        }
        let (used_mib, budget_mib) = self.vram_usage_mib();
        if let Some(allocator) = self.allocator.as_ref() {
            if let Ok(guard) = allocator.lock() {
                let report = guard.report();
                let mut by_name: std::collections::HashMap<&str, (usize, u64)> =
                    std::collections::HashMap::new();
                let mut largest: Vec<(u64, &str)> = Vec::new();
                for &(name, size) in &report.allocations {
                    let entry = by_name.entry(name).or_insert((0, 0));
                    entry.0 += 1;
                    entry.1 = entry.1.saturating_add(size);
                    if size >= 4 * 1024 * 1024 {
                        largest.push((size, name));
                    }
                }
                let mut groups: Vec<(u64, usize, &str)> =
                    by_name.into_iter().map(|(n, (c, sz))| (sz, c, n)).collect();
                groups.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                let summary: Vec<String> = groups
                    .iter()
                    .take(12)
                    .map(|(sz, c, n)| format!("{n}:{c}={}MiB", sz / (1024 * 1024)))
                    .collect();
                largest.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                let top_str: Vec<String> = largest
                    .iter()
                    .take(10)
                    .map(|(sz, n)| format!("{n}={}MiB", sz / (1024 * 1024)))
                    .collect();
                let spill_cnt = self
                    .vram_spill_count
                    .load(std::sync::atomic::Ordering::Relaxed);
                let spill_live_mib = self
                    .vram_spill_live_bytes
                    .load(std::sync::atomic::Ordering::Relaxed)
                    / (1024 * 1024);
                let spill_mib = self
                    .vram_spill_bytes
                    .load(std::sync::atomic::Ordering::Relaxed)
                    / (1024 * 1024);
                let routed_cnt = self
                    .vram_routed_count
                    .load(std::sync::atomic::Ordering::Relaxed);
                let routed_live_mib = self
                    .vram_routed_live_bytes
                    .load(std::sync::atomic::Ordering::Relaxed)
                    / (1024 * 1024);
                let sampled_vram_mib = self
                    .vram_sampled_texture_bytes
                    .load(std::sync::atomic::Ordering::Relaxed)
                    / (1024 * 1024);
                let sparse_vram_mib = self.sparse_vram_bytes() / (1024 * 1024);
                let free_mib =
                    guard.device_local_free_bytes(self.primary_vram_heap_index) / (1024 * 1024);
                eprintln!(
                    "[diag-vk] vram={used_mib}/{budget_mib}MiB shared_free={free_mib}MiB sampled_vram={sampled_vram_mib}MiB sparse_vram={sparse_vram_mib}MiB spill={spill_cnt}(live={spill_live_mib}MiB,cum={spill_mib}MiB) routed={routed_cnt}({routed_live_mib}MiB) | alloc={}MiB reserved={}MiB blocks={} allocs={} | by_name=[{}] | top=[{}]",
                    report.allocated_bytes / (1024 * 1024),
                    report.reserved_bytes / (1024 * 1024),
                    report.block_count,
                    report.allocations.len(),
                    summary.join(", "),
                    top_str.join(", "),
                );
            }
        }
    }

    /// Flush any pending rendering commands asynchronously, record a pipelined
    /// swapchain presentation pass onto a fresh recycled command buffer slot
    /// (allocating its descriptor set from that slot's pool), and submit it
    /// asynchronously with `wait_sems` / `signal_sems`.
    ///
    /// Returns the presentation submission id (`Some(sub_id)`) so callers can
    /// track semaphore reuse without stalling the CPU-GPU pipeline.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if recording or submission fails.
    pub(crate) fn submit_present_pass<F>(
        &self,
        set_layout: vk::DescriptorSetLayout,
        need_hud_ds: bool,
        wait_sems: &[vk::Semaphore],
        wait_stages: &[vk::PipelineStageFlags],
        signal_sems: &[vk::Semaphore],
        record: F,
    ) -> Result<Option<u64>, VulkanError>
    where
        F: FnOnce(&ash::Device, vk::CommandBuffer, vk::DescriptorSet, Option<vk::DescriptorSet>),
    {
        #[cfg(test)]
        if let Some(err) = PRESENT_FAILURE.take() {
            return Err(err.into());
        }
        self.has_seen_present_pass
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let frame = self.advance_frame_number();
        self.save_pipeline_cache_when_settled();
        self.release_unused_sparse_memory();
        let mut rec = self.recorder.lock();
        rec.set_frame_number(frame);
        // Keep any open frame draws and the present pass in a single command
        // buffer submission (1 WDDM `vkQueueSubmit` per frame instead of 2).
        rec.end_render_pass_flush(self, crate::cb_pool::FlushRpCause::Present);
        let (_slot, cmd) = rec.ensure_recording(self)?;
        let ds = rec.allocate_descriptor_set(
            self,
            set_layout,
            1,
            false,
            &[(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 1)],
            None,
        )?;
        let hud_ds = if need_hud_ds {
            Some(rec.allocate_descriptor_set(
                self,
                set_layout,
                1,
                false,
                &[(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 1)],
                None,
            )?)
        } else {
            None
        };
        record(self.device(), cmd, ds, hud_ds);
        rec.flush_with_semaphores(self, wait_sems, wait_stages, signal_sems)
    }

    /// Lock the live descriptor/attachment handle registry for batched checks.
    pub(crate) fn lock_live_handles(&self) -> LiveHandlesGuard<'_> {
        LiveHandlesGuard {
            guard: self.live_handles.lock(),
            dummy_buffer_view: self.dummy.buffer_view,
            dummy_sampler: self.dummy.sampler,
        }
    }

    /// Has the live image view `view` pass for a new one that got the same handle.
    #[cfg(test)]
    pub(crate) fn renew_image_view(&self, view: vk::ImageView) {
        assert!(self.is_image_view_live(view));
        self.live_handles.lock().insert_image_view(view);
    }

    /// Whether `view` is non-null and still a live (not retired) `VkImageView`.
    #[must_use]
    pub(crate) fn is_image_view_live(&self, view: vk::ImageView) -> bool {
        view != vk::ImageView::null()
            && self
                .live_handles
                .lock()
                .image_views
                .contains_key(&view.as_raw())
    }

    /// ID of the live image view `view`, or `0` if there is none. IDs only ever go up, and
    /// unlike handles they are never reused.
    #[must_use]
    pub(crate) fn image_view_id(&self, view: vk::ImageView) -> u64 {
        let live = self.live_handles.lock();
        live.image_views.get(&view.as_raw()).copied().unwrap_or(0)
    }

    /// ID of the live buffer view `view`, like [`Self::image_view_id`].
    #[must_use]
    pub(crate) fn buffer_view_id(&self, view: vk::BufferView) -> u64 {
        let live = self.live_handles.lock();
        live.buffer_views.get(&view.as_raw()).copied().unwrap_or(0)
    }

    /// Whether `view` is non-null and still a live (not retired) `VkBufferView`.
    #[must_use]
    pub(crate) fn is_buffer_view_live(&self, view: vk::BufferView) -> bool {
        view != vk::BufferView::null()
            && (view == self.dummy.buffer_view
                || self
                    .live_handles
                    .lock()
                    .buffer_views
                    .contains_key(&view.as_raw()))
    }

    /// Unregister any descriptor/attachment handle carried by `resource` so no
    /// subsequent draw binds a retired or destroyed Vulkan handle.
    pub(crate) fn unregister_deferred_handle(&self, resource: &crate::cb_pool::DeferredResource) {
        use crate::cb_pool::DeferredResource;
        let removed = match resource {
            DeferredResource::ImageView(v) => self
                .live_handles
                .lock()
                .image_views
                .remove(&v.as_raw())
                .is_some(),
            DeferredResource::BufferView(v) => self
                .live_handles
                .lock()
                .buffer_views
                .remove(&v.as_raw())
                .is_some(),
            DeferredResource::Sampler(s) => self.live_handles.lock().samplers.remove(&s.as_raw()),
            _ => false,
        };
        if removed {
            self.live_handles_gen
                .fetch_add(1, std::sync::atomic::Ordering::Release);
            self.bump_draw_inval_epoch();
        }
    }

    /// Defer destruction of `resource` until the current command buffer finishes.
    pub(crate) fn defer_drop(&self, resource: crate::cb_pool::DeferredResource, byte_weight: u64) {
        if let crate::cb_pool::DeferredResource::ShaderModule(module) = &resource {
            crate::pipeline_cache::forget_pre_compile_shader_module(*module);
        }
        if let Some(resource) = self.defer_with_msaa_slices(resource, byte_weight) {
            self.recorder.lock().defer_drop(self, resource, byte_weight);
        }
    }

    /// Defer the destruction of `resource` together with the framebuffers and views that
    /// the MSAA copy shaders cached for it, or return it if it is not an image with any.
    fn defer_with_msaa_slices(
        &self,
        resource: crate::cb_pool::DeferredResource,
        byte_weight: u64,
    ) -> Option<crate::cb_pool::DeferredResource> {
        let (crate::cb_pool::DeferredResource::Image(image, _)
        | crate::cb_pool::DeferredResource::SparseImage(image, ..)) = &resource
        else {
            return Some(resource);
        };
        let slices = self
            .msaa_copy
            .lock()
            .as_mut()
            .map(|c| c.invalidate_image(*image))
            .unwrap_or_default();
        if slices.is_empty() {
            return Some(resource);
        }
        let mut rec = self.recorder.lock();
        for slice in slices {
            rec.defer_drop(self, slice, 0);
        }
        rec.defer_drop(self, resource, byte_weight);
        None
    }

    /// Destroy `view` at once. No GPU work that has not finished, no descriptor and no
    /// bound state may refer to it.
    ///
    /// Acquires `self.recorder` around unregister + `vkDestroyImageView` so no
    /// concurrent `vkUpdateDescriptorSets` call on `gal-render` (which drops
    /// `live_handles` before invoking the driver while still holding `recorder`)
    /// can ever race with handle destruction.
    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn destroy_retired_image_view(&self, view: vk::ImageView) {
        self.invalidate_view_framebuffers(view);
        let resource = crate::cb_pool::DeferredResource::ImageView(view);
        let mut rec = self.recorder.lock();
        rec.invalidate_resource_handles(self, &resource);
        resource.destroy(self);
        drop(rec);
    }

    /// Destroy `image` and free its memory at once, so that the next
    /// [`Self::vram_usage_mib`] sees the effect. No GPU work that has not finished and no
    /// view may refer to it.
    pub(crate) fn destroy_retired_image_alloc(
        &self,
        image: vk::Image,
        allocation: crate::memory::Allocation,
    ) {
        let byte_weight = allocation.size();
        self.destroy_retired_image(
            crate::cb_pool::DeferredResource::Image(image, Some(allocation)),
            byte_weight,
        );
    }

    /// Like [`Self::destroy_retired_image_alloc`], for a sparse image and the memory
    /// bound to it.
    pub(crate) fn destroy_retired_sparse_image(
        &self,
        image: vk::Image,
        memory: RetiredSparseMemory,
    ) {
        self.destroy_retired_image(
            crate::cb_pool::DeferredResource::SparseImage(image, memory.slabs, memory.last_bind),
            0,
        );
    }

    fn destroy_retired_image(&self, resource: crate::cb_pool::DeferredResource, byte_weight: u64) {
        // Descriptor sets are cached by the views of the MSAA copy shaders, so only the
        // recorder can retire those, and the image has to outlive them.
        let Some(resource) = self.defer_with_msaa_slices(resource, byte_weight) else {
            return;
        };
        resource.destroy(self);
        if self.is_low_vram_device() {
            self.reclaim_empty_blocks();
        }
        self.vram_budget_cache.lock().2 = 0;
    }

    /// Invalidate cached framebuffers referencing `view` and defer their cleanup.
    pub(crate) fn invalidate_view_framebuffers(&self, view: vk::ImageView) {
        let retired = self.rp_cache.lock().invalidate_view(view);
        if !retired.is_empty() {
            self.live_handles_gen
                .fetch_add(1, std::sync::atomic::Ordering::Release);
            self.bump_draw_inval_epoch();
            let mut rec = self.recorder.lock();
            for res in retired {
                rec.defer_drop(self, res, 0);
            }
        }
    }

    /// Evict cached pipelines referencing `program_id` and defer their cleanup.
    pub(crate) fn evict_program_pipelines(&self, program_id: u64) {
        self.pso_evict_gen
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        self.bump_draw_inval_epoch();
        crate::pipeline_cache::forget_pre_compile_program_spirv(program_id);
        self.driver_cache.remove_program(program_id);
        let mut retired = self.pso_cache().evict_program(program_id);
        retired.extend(
            self.compute_prewarm
                .evict(program_id)
                .into_iter()
                .map(crate::cb_pool::DeferredResource::Pipeline),
        );
        retired.extend(
            self.graphics_prewarm
                .evict(program_id)
                .into_iter()
                .map(crate::cb_pool::DeferredResource::Pipeline),
        );
        if !retired.is_empty() {
            let mut rec = self.recorder.lock();
            for res in retired {
                rec.defer_drop(self, res, 0);
            }
        }
    }

    /// The layout that commands recorded from now on find the image behind `cell` in.
    ///
    /// A clear of the image that still waits for its render pass is recorded first, since
    /// it changes the layout. [`Self::record_batched`] and the functions that copy or upload
    /// images would record it too, but only after their caller chose the old layout for
    /// its barriers. With `UNDEFINED`, those would then discard what was just cleared.
    ///
    /// The caller must not hold the recorder.
    pub(crate) fn settled_layout(&self, cell: &ImageLayoutCell) -> vk::ImageLayout {
        let mut rec = self.recorder.lock();
        rec.flush_pending_clear_of(self, cell);
        let layout = cell.get();
        drop(rec);
        layout
    }

    /// Record image-only commands onto the active batched command buffer outside
    /// any render pass (ending an open render pass first, with NO CPU wait).
    ///
    /// Queued guest-buffer mirror copies stay queued: `record` must not read or
    /// write a guest `VkBuffer` (use [`Self::record_batched_with_buffers`]).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if command buffer rental or auto-flush fails.
    #[track_caller]
    pub(crate) fn record_batched(
        &self,
        record: impl FnOnce(vk::CommandBuffer),
    ) -> Result<(), VulkanError> {
        let mut rec = self.recorder.lock();
        rec.end_render_pass_keep_mirrors(self, 4);
        let (_, cmd) = rec.ensure_recording(self)?;
        // SAFETY: `cmd` is recording.
        unsafe { self.checkpoint(cmd, CheckpointKind::ImageOps, 0) };
        record(cmd);
        rec.note_command(self)
    }

    /// Variant of [`Self::record_batched`] for commands that access guest
    /// buffers: queued mirror copies are written back first so `record` sees, and
    /// cannot be overwritten by, earlier CPU updates.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if command buffer rental or auto-flush fails.
    #[track_caller]
    pub(crate) fn record_batched_with_buffers(
        &self,
        record: impl FnOnce(vk::CommandBuffer),
    ) -> Result<(), VulkanError> {
        let mut rec = self.recorder.lock();
        rec.end_render_pass_reason(self, 4);
        let (_, cmd) = rec.ensure_recording(self)?;
        // SAFETY: `cmd` is recording.
        unsafe { self.checkpoint(cmd, CheckpointKind::ImageOps, 0) };
        record(cmd);
        rec.note_command(self)
    }

    /// Number of cached graphics pipelines (diagnostics/tests).
    #[must_use]
    pub fn cached_graphics_pipeline_count(&self) -> usize {
        self.pso_cache.lock().graphics_count()
    }

    /// Number of cached render passes (diagnostics/tests).
    #[must_use]
    pub fn cached_render_pass_count(&self) -> usize {
        self.rp_cache.lock().render_pass_count()
    }

    /// Number of cached framebuffers (diagnostics/tests).
    #[must_use]
    pub fn cached_framebuffer_count(&self) -> usize {
        self.rp_cache.lock().framebuffer_count()
    }

    /// The Vulkan instance.
    #[must_use]
    pub const fn instance(&self) -> &Instance {
        &self.instance
    }

    /// The Vulkan loader entry (for instance-level extension loaders).
    #[must_use]
    pub(crate) const fn entry(&self) -> &Entry {
        &self.entry
    }

    /// Nanoseconds per Vulkan timestamp query tick (`0.0` if unsupported).
    #[must_use]
    pub const fn timestamp_period_ns(&self) -> f32 {
        self.timestamp_period_ns
    }

    /// Whether the swapchain present path (`VK_KHR_swapchain` + `VK_KHR_surface`)
    /// is available on this device.
    #[must_use]
    pub const fn swapchain_supported(&self) -> bool {
        self.swapchain_supported
    }

    /// Whether `VK_EXT_headless_surface` is enabled on this device's instance.
    #[must_use]
    pub const fn headless_surface_supported(&self) -> bool {
        self.headless_surface_supported
    }

    /// Create a Vulkan `VkSurfaceKHR` from raw window-system handles (`winit`,
    /// `iced`, or any `raw-window-handle` provider).
    ///
    /// # Safety
    ///
    /// `display_handle` and `window_handle` must refer to a valid, live native
    /// display and window that outlive the returned `VkSurfaceKHR` (and any
    /// [`crate::VulkanSwapchain`] built on it).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::SwapchainUnsupported`] if the platform surface
    /// extension is unavailable or unsupported, or [`VulkanError::Vk`] if Vulkan
    /// surface creation fails.
    #[allow(unused_variables)]
    pub unsafe fn create_surface_from_raw_handles(
        &self,
        display_handle: raw_window_handle::RawDisplayHandle,
        window_handle: raw_window_handle::RawWindowHandle,
    ) -> Result<vk::SurfaceKHR, VulkanError> {
        #[cfg(all(unix, not(target_os = "macos")))]
        use raw_window_handle::RawDisplayHandle;
        #[cfg(any(all(unix, not(target_os = "macos")), target_os = "windows"))]
        use raw_window_handle::RawWindowHandle;
        if !self.swapchain_supported {
            return Err(VulkanError::SwapchainUnsupported(
                "VK_KHR_swapchain / VK_KHR_surface not enabled".to_owned(),
            ));
        }

        match (display_handle, window_handle) {
            #[cfg(all(unix, not(target_os = "macos")))]
            (RawDisplayHandle::Xlib(disp), RawWindowHandle::Xlib(win)) => {
                let Some(dpy) = disp.display else {
                    return Err(VulkanError::SwapchainUnsupported(
                        "null Xlib display".to_owned(),
                    ));
                };
                let loader = ash::khr::xlib_surface::Instance::new(&self.entry, &self.instance);
                let info = vk::XlibSurfaceCreateInfoKHR::default()
                    .dpy(dpy.as_ptr().cast())
                    .window(win.window);
                // SAFETY: caller guarantees `dpy` and `win.window` are valid and live.
                Ok(unsafe { loader.create_xlib_surface(&info, None) }?)
            }
            #[cfg(all(unix, not(target_os = "macos")))]
            (RawDisplayHandle::Xcb(disp), RawWindowHandle::Xcb(win)) => {
                let Some(conn) = disp.connection else {
                    return Err(VulkanError::SwapchainUnsupported(
                        "null XCB connection".to_owned(),
                    ));
                };
                let loader = ash::khr::xcb_surface::Instance::new(&self.entry, &self.instance);
                let info = vk::XcbSurfaceCreateInfoKHR::default()
                    .connection(conn.as_ptr().cast())
                    .window(win.window.get());
                // SAFETY: caller guarantees `conn` and `win.window` are valid and live.
                Ok(unsafe { loader.create_xcb_surface(&info, None) }?)
            }
            #[cfg(all(unix, not(target_os = "macos")))]
            (RawDisplayHandle::Wayland(disp), RawWindowHandle::Wayland(win)) => {
                let loader = ash::khr::wayland_surface::Instance::new(&self.entry, &self.instance);
                let info = vk::WaylandSurfaceCreateInfoKHR::default()
                    .display(disp.display.as_ptr().cast())
                    .surface(win.surface.as_ptr().cast());
                // SAFETY: caller guarantees Wayland display and surface are valid and live.
                Ok(unsafe { loader.create_wayland_surface(&info, None) }?)
            }
            #[cfg(target_os = "windows")]
            (_, RawWindowHandle::Win32(win)) => {
                let loader = ash::khr::win32_surface::Instance::new(&self.entry, &self.instance);
                let info = vk::Win32SurfaceCreateInfoKHR::default()
                    .hwnd(win.hwnd.get())
                    .hinstance(win.hinstance.map_or(0, std::num::NonZeroIsize::get));
                // SAFETY: caller guarantees Win32 HWND/HINSTANCE are valid and live.
                Ok(unsafe { loader.create_win32_surface(&info, None) }?)
            }
            _ => Err(VulkanError::SwapchainUnsupported(
                "unsupported raw window/display handle combination for Vulkan surface".to_owned(),
            )),
        }
    }

    /// The graphics+compute queue.
    #[must_use]
    pub const fn queue(&self) -> vk::Queue {
        self.queue
    }

    /// The selected physical device.
    #[must_use]
    pub const fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    /// Query a GAL [`Capabilities`] from the physical device's features, limits,
    /// and memory heaps. Fields the backend does not yet map keep their
    /// defaults.
    #[allow(clippy::field_reassign_with_default, clippy::too_many_lines)] // Capabilities has ~70 fields.
    #[must_use]
    pub fn query_capabilities(&self) -> Capabilities {
        use crate::format_table::optimal_formats_support;
        use ryujinx_graphics_gal::Format;

        // SAFETY: `physical_device` belongs to `instance`.
        let features = unsafe {
            self.instance
                .get_physical_device_features(self.physical_device)
        };
        // SAFETY: as above.
        let props = unsafe {
            self.instance
                .get_physical_device_properties(self.physical_device)
        };
        let mem = &self.mem_props;
        let limits = props.limits;

        // Report the primary `DEVICE_LOCAL` VRAM heap (avoiding double-counting
        // discrete 256 MiB host-visible BAR apertures on NVIDIA/AMD).
        let device_local_memory: u64 = if self.primary_vram_bytes > 0 {
            self.primary_vram_bytes
        } else {
            mem.memory_heaps[..mem.memory_heap_count as usize]
                .iter()
                .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                .map(|h| h.size)
                .max()
                .unwrap_or(0)
        };

        let compressed_flags = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
            | vk::FormatFeatureFlags::TRANSFER_SRC
            | vk::FormatFeatureFlags::TRANSFER_DST;
        let supports_bc123 = optimal_formats_support(
            &self.instance,
            self.physical_device,
            compressed_flags,
            &[
                Format::Bc1RgbaSrgb,
                Format::Bc1RgbaUnorm,
                Format::Bc2Srgb,
                Format::Bc2Unorm,
                Format::Bc3Srgb,
                Format::Bc3Unorm,
            ],
        );
        let supports_bc45 = optimal_formats_support(
            &self.instance,
            self.physical_device,
            compressed_flags,
            &[
                Format::Bc4Snorm,
                Format::Bc4Unorm,
                Format::Bc5Snorm,
                Format::Bc5Unorm,
            ],
        );
        let supports_bc67 = optimal_formats_support(
            &self.instance,
            self.physical_device,
            compressed_flags,
            &[
                Format::Bc6HSfloat,
                Format::Bc6HUfloat,
                Format::Bc7Srgb,
                Format::Bc7Unorm,
            ],
        );
        let supports_etc2 = optimal_formats_support(
            &self.instance,
            self.physical_device,
            compressed_flags,
            &[
                Format::Etc2RgbaSrgb,
                Format::Etc2RgbaUnorm,
                Format::Etc2RgbPtaSrgb,
                Format::Etc2RgbPtaUnorm,
                Format::Etc2RgbSrgb,
                Format::Etc2RgbUnorm,
            ],
        );
        let supports_astc_formats = optimal_formats_support(
            &self.instance,
            self.physical_device,
            compressed_flags,
            &[
                Format::Astc4x4Unorm,
                Format::Astc5x4Unorm,
                Format::Astc5x5Unorm,
                Format::Astc6x5Unorm,
                Format::Astc6x6Unorm,
                Format::Astc8x5Unorm,
                Format::Astc8x6Unorm,
                Format::Astc8x8Unorm,
                Format::Astc10x5Unorm,
                Format::Astc10x6Unorm,
                Format::Astc10x8Unorm,
                Format::Astc10x10Unorm,
                Format::Astc12x10Unorm,
                Format::Astc12x12Unorm,
                Format::Astc4x4Srgb,
                Format::Astc5x4Srgb,
                Format::Astc5x5Srgb,
                Format::Astc6x5Srgb,
                Format::Astc6x6Srgb,
                Format::Astc8x5Srgb,
                Format::Astc8x6Srgb,
                Format::Astc8x8Srgb,
                Format::Astc10x5Srgb,
                Format::Astc10x6Srgb,
                Format::Astc10x8Srgb,
                Format::Astc10x10Srgb,
                Format::Astc12x10Srgb,
                Format::Astc12x12Srgb,
            ],
        );
        let supports_5bit = optimal_formats_support(
            &self.instance,
            self.physical_device,
            compressed_flags,
            &[
                Format::R5G6B5Unorm,
                Format::R5G5B5A1Unorm,
                Format::R5G5B5X1Unorm,
                Format::B5G6R5Unorm,
                Format::B5G5R5A1Unorm,
                Format::A1B5G5R5Unorm,
            ],
        );
        let supports_r4g4b4a4 = optimal_formats_support(
            &self.instance,
            self.physical_device,
            compressed_flags,
            &[Format::R4G4B4A4Unorm],
        );

        let is_intel = props.vendor_id == 0x8086;
        let is_amd = props.vendor_id == 0x1002;

        let mut caps = Capabilities::default();
        caps.api = TargetApi::Vulkan;
        caps.vendor_name.clone_from(&self.device_name);
        // Mirror C# `VulkanRenderer.GetCapabilities`: Intel Windows Vulkan drivers
        // have a `gl_FrontFacing` bug (requiring the shader workaround in
        // `inst_emit_attribute.rs`) and do not support divergent shader barriers.
        caps.has_front_facing_bug = cfg!(target_os = "windows") && is_intel;
        caps.supports_astc_compression = features.texture_compression_astc_ldr == vk::TRUE
            && supports_astc_formats
            && host_allows_native_astc(props.vendor_id);
        caps.supports_bc123_compression = supports_bc123;
        caps.supports_bc45_compression = supports_bc45;
        caps.supports_bc67_compression = supports_bc67;
        caps.supports_etc2_compression = supports_etc2;
        caps.supports_3d_texture_compression = crate::format_table::supports_3d_compressed_formats(
            &self.instance,
            self.physical_device,
        );
        caps.supports_bgra_format = true;
        caps.supports_r4g4b4a4_format = self.format_a4b4g4r4_supported() && supports_r4g4b4a4;
        caps.supports_5bit_component_format = supports_5bit;
        caps.supports_scaled_vertex_formats = crate::format_table::supports_scaled_vertex_formats(
            &self.instance,
            self.physical_device,
        );
        caps.supports_snorm_buffer_texture_format =
            crate::format_table::supports_snorm_texel_buffers(&self.instance, self.physical_device);
        caps.needs_fragment_output_specialization = false;
        // Lets the driver contract multiply-add chains. Position and explicitly
        // precise chains keep `NoContraction` in the generated SPIR-V.
        caps.reduce_shader_precision = true;
        // Host buffers are as fast to read for the CPU as its own memory, so readbacks
        // do not have to be copied to a place that is.
        if self.host_buffers_are_cached()
            && props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
        {
            caps.memory_type = ryujinx_graphics_gal::SystemMemoryType::UnifiedMemory;
        }
        caps.supports_separate_sampler = true;
        caps.supports_mismatching_view_format = true;
        caps.supports_geometry_shader = features.geometry_shader == vk::TRUE;
        caps.supports_transform_feedback = self.transform_feedback.is_some();
        let format_feature2_storage_read = self
            .features
            .contains(DeviceFeatures::FORMAT_FEATURE_FLAGS2)
            && [
                vk::Format::R8G8B8A8_UNORM,
                vk::Format::B8G8R8A8_UNORM,
                vk::Format::R16G16B16A16_SFLOAT,
                vk::Format::R32G32B32A32_SFLOAT,
                vk::Format::B10G11R11_UFLOAT_PACK32,
                vk::Format::A2B10G10R10_UNORM_PACK32,
                vk::Format::R32_SFLOAT,
                vk::Format::R16_SFLOAT,
                vk::Format::R16G16_SFLOAT,
                vk::Format::R8_UNORM,
                vk::Format::R8G8_UNORM,
                vk::Format::R32_UINT,
                vk::Format::R32_SINT,
                vk::Format::R16G16B16A16_UINT,
                vk::Format::R8G8B8A8_UINT,
            ]
            .iter()
            .all(|&fmt| {
                let mut props3 = vk::FormatProperties3::default();
                let mut props2 = vk::FormatProperties2::default().push_next(&mut props3);
                // SAFETY: `self.physical_device` belongs to `self.instance` and
                // Vulkan 1.3 or `VK_KHR_format_feature_flags2` is enabled.
                unsafe {
                    self.instance.get_physical_device_format_properties2(
                        self.physical_device,
                        fmt,
                        &mut props2,
                    );
                }
                props3
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT)
            });
        caps.supports_image_load_formatted = features.shader_storage_image_read_without_format
            == vk::TRUE
            || format_feature2_storage_read;
        caps.supports_layer_vertex_tessellation =
            self.features.contains(DeviceFeatures::SHADER_OUTPUT_LAYER);
        caps.supports_viewport_index_vertex_tessellation = self
            .features
            .contains(DeviceFeatures::SHADER_OUTPUT_VIEWPORT_INDEX);
        caps.supports_viewport_mask = self.features.contains(DeviceFeatures::VIEWPORT_ARRAY2);
        caps.supports_cubemap_view = features.image_cube_array == vk::TRUE;
        let is_nvidia_pre_volta =
            props.vendor_id == 0x10de && !self.features.contains(DeviceFeatures::SHADER_FLOAT16);
        caps.supports_shader_barrier_divergence = !is_intel && !is_nvidia_pre_volta;
        caps.supports_shader_float16 = self.features.contains(DeviceFeatures::SHADER_FLOAT16);
        caps.supports_demote_to_helper_invocation = uses_demote(
            self.features
                .contains(DeviceFeatures::SHADER_DEMOTE_TO_HELPER_INVOCATION),
            has_slow_compiler(props.vendor_id),
            demote_override(
                std::env::var_os("RYUJINX_NO_DEMOTE").as_deref(),
                std::env::var_os("RYUJINX_FORCE_DEMOTE").as_deref(),
            ),
        );
        caps.supports_subgroup_quad = self.fragment_quad_ops;
        caps.supports_subgroup_arithmetic = self.subgroup_arithmetic;
        caps.supports_shader_float64 = features.shader_float64 == vk::TRUE;
        caps.supports_shader_non_uniform_indexing = self.shader_non_uniform_indexing_supported();
        caps.supports_texture_gather_offsets = features.shader_image_gather_extended == vk::TRUE;
        caps.supports_vertex_store_and_atomics =
            features.vertex_pipeline_stores_and_atomics == vk::TRUE;
        caps.supports_indirect_parameters = self.draw_indirect_count_supported();
        caps.supports_depth_clip_control = self.depth_clip_control_supported();
        caps.supports_buffer_device_address = self.buffer_device_address_supported();
        caps.supports_sparse_buffer = self.sparse_buffer_supported();
        caps.supports_sparse_image_2d = self.sparse_image_2d_supported();
        caps.supports_system_memory_textures = self.non_device_local_type_mask != 0;
        // Descriptor set indices matching C# `PipelineBase` (sets 0..3, extra at 4+).
        caps.uniform_buffer_set_index = 0;
        caps.storage_buffer_set_index = 1;
        caps.texture_set_index = 2;
        caps.image_set_index = 3;
        caps.extra_set_base_index = 4;
        caps.maximum_extra_sets = i32::try_from(limits.max_bound_descriptor_sets)
            .unwrap_or(4)
            .saturating_sub(4);
        // C# `Constants` per-stage caps (keeps ShaderInfoBuilder binding strides compact).
        caps.maximum_uniform_buffers_per_stage =
            limits.max_per_stage_descriptor_uniform_buffers.clamp(1, 18);
        caps.maximum_storage_buffers_per_stage =
            limits.max_per_stage_descriptor_storage_buffers.clamp(1, 16);
        caps.maximum_textures_per_stage =
            limits.max_per_stage_descriptor_sampled_images.clamp(1, 64);
        caps.maximum_images_per_stage = limits.max_per_stage_descriptor_storage_images.clamp(1, 16);
        caps.storage_buffer_offset_alignment =
            i32::try_from(limits.min_storage_buffer_offset_alignment)
                .unwrap_or(256)
                .max(1);
        caps.texture_buffer_offset_alignment =
            i32::try_from(limits.min_texel_buffer_offset_alignment)
                .unwrap_or(256)
                .max(1);
        caps.maximum_compute_shared_memory_size =
            i32::try_from(limits.max_compute_shared_memory_size).unwrap_or(i32::MAX);
        caps.shader_subgroup_size = i32::try_from(self.subgroup_size).unwrap_or(32);
        caps.maximum_supported_anisotropy = limits.max_sampler_anisotropy;
        let default_gather_bias = if cfg!(target_os = "windows") && (is_intel || is_amd) {
            i32::try_from(limits.sub_texel_precision_bits).unwrap_or(0)
        } else {
            0
        };
        caps.gather_bias_precision = gather_bias_precision(
            std::env::var("RYUJINX_GATHER_BIAS_PRECISION")
                .ok()
                .as_deref(),
            default_gather_bias,
        );
        caps.maximum_gpu_memory = device_local_memory;
        caps
    }

    /// Render a `width`x`height` `R8G8B8A8_UNORM` image cleared to `clear_color`
    /// (linear RGBA, 0.0..=1.0) off-screen, then read it back to host memory.
    /// Returns the pixels (row-major, 4 bytes each). This proves the full
    /// render -> copy -> readback path on the real device and is the basis of
    /// the M10.6 pixel-readback test.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if any Vulkan call or allocation fails.
    ///
    /// # Panics
    ///
    /// Panics if the readback allocation is not host-mapped (it is requested
    /// `GpuToCpu`, which the allocator always maps).
    pub fn clear_and_read_back(
        &self,
        width: u32,
        height: u32,
        clear_color: [f32; 4],
    ) -> Result<Vec<u8>, VulkanError> {
        use gpu_allocator::MemoryLocation;
        use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};

        let device = &self.device;
        let byte_len = (width as usize) * (height as usize) * 4;

        // Guards the graphics queue for `record_and_submit_clear`. It is taken up here
        // because the recorder is always locked before the allocator.
        let _graphics_queue = self.recorder.lock();

        // -- Color image (render target + transfer source) ------------------
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create info; the image is destroyed before returning.
        let image = unsafe { device.create_image(&image_info, None) }?;
        // SAFETY: `image` was just created on this device.
        let image_reqs = unsafe { device.get_image_memory_requirements(image) };

        let mut allocator = self
            .allocator
            .as_ref()
            .expect("allocator")
            .lock()
            .expect("lock");
        let image_alloc = allocator
            .allocate(&AllocationCreateDesc {
                name: "clear_image",
                requirements: image_reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| VulkanError::Allocator(e.to_string()))?;
        // SAFETY: the allocation satisfies the image's requirements.
        unsafe { device.bind_image_memory(image, image_alloc.memory(), image_alloc.offset()) }?;

        // -- Readback buffer (host-visible) ---------------------------------
        let buffer_info = vk::BufferCreateInfo::default()
            .size(byte_len as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid create info; destroyed before returning.
        let buffer = unsafe { device.create_buffer(&buffer_info, None) }?;
        // SAFETY: `buffer` was just created.
        let buffer_reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let buffer_alloc = allocator
            .allocate(&AllocationCreateDesc {
                name: "readback",
                requirements: buffer_reqs,
                location: MemoryLocation::GpuToCpu,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| VulkanError::Allocator(e.to_string()))?;
        // SAFETY: allocation satisfies the buffer's requirements.
        unsafe { device.bind_buffer_memory(buffer, buffer_alloc.memory(), buffer_alloc.offset()) }?;

        let result = self.record_and_submit_clear(image, buffer, width, height, clear_color);

        // Read the mapped readback memory on success.
        let pixels = result.map(|()| {
            let ptr = buffer_alloc
                .mapped_ptr()
                .expect("GpuToCpu allocation is mapped");
            // SAFETY: the submit fence was waited on, so the copy is complete;
            // the mapped region covers `byte_len` bytes.
            unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), byte_len).to_vec() }
        });

        // -- Teardown (always) ----------------------------------------------
        // SAFETY: no work is in flight (we waited on the fence); each object was
        // created above and is destroyed exactly once.
        unsafe {
            device.destroy_buffer(buffer, None);
            device.destroy_image(image, None);
        }
        let _ = allocator.free(buffer_alloc);
        let _ = allocator.free(image_alloc);

        pixels
    }

    /// Upload `pixels` into a `width`x`height` `R8G8B8A8` image and read them
    /// back, proving the texture data path (the basis of the GAL texture
    /// `set_data`/`get_data`). Returns the round-tripped pixels.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if any Vulkan call or allocation fails.
    ///
    /// # Panics
    ///
    /// Panics if a host-visible allocation is not mapped (always mapped by
    /// the allocator for `CpuToGpu`/`GpuToCpu`).
    #[allow(clippy::too_many_lines)] // Linear GPU resource setup + teardown.
    pub fn texture_round_trip(
        &self,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<Vec<u8>, VulkanError> {
        use gpu_allocator::MemoryLocation;
        use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};

        let device = &self.device;
        let byte_len = (width as usize) * (height as usize) * 4;
        assert_eq!(pixels.len(), byte_len, "pixel buffer size mismatch");

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create info; destroyed before returning.
        let image = unsafe { device.create_image(&image_info, None) }?;
        // SAFETY: image just created on this device.
        let image_reqs = unsafe { device.get_image_memory_requirements(image) };

        let mut allocator = self
            .allocator
            .as_ref()
            .expect("allocator")
            .lock()
            .expect("lock");
        let image_alloc = allocator
            .allocate(&AllocationCreateDesc {
                name: "rt_image",
                requirements: image_reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| VulkanError::Allocator(e.to_string()))?;
        // SAFETY: allocation satisfies the image requirements.
        unsafe { device.bind_image_memory(image, image_alloc.memory(), image_alloc.offset()) }?;

        // Host-visible staging (upload) and readback (download) buffers.
        let make_buffer = |allocator: &mut Allocator,
                           usage: vk::BufferUsageFlags,
                           location: MemoryLocation,
                           name: &'static str|
         -> Result<_, VulkanError> {
            let info = vk::BufferCreateInfo::default()
                .size(byte_len as u64)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            // SAFETY: valid create info; destroyed before returning.
            let buffer = unsafe { device.create_buffer(&info, None) }?;
            // SAFETY: buffer just created.
            let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
            let alloc = allocator
                .allocate(&AllocationCreateDesc {
                    name,
                    requirements: reqs,
                    location,
                    linear: true,
                    allocation_scheme: AllocationScheme::GpuAllocatorManaged,
                })
                .map_err(|e| VulkanError::Allocator(e.to_string()))?;
            // SAFETY: allocation satisfies the buffer requirements.
            unsafe { device.bind_buffer_memory(buffer, alloc.memory(), alloc.offset()) }?;
            Ok((buffer, alloc))
        };

        let (upload, upload_alloc) = make_buffer(
            &mut allocator,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryLocation::CpuToGpu,
            "rt_upload",
        )?;
        let (readback, readback_alloc) = make_buffer(
            &mut allocator,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
            "rt_readback",
        )?;

        // Write the source pixels into the upload buffer.
        let upload_ptr = upload_alloc.mapped_ptr().expect("CpuToGpu mapped");
        // SAFETY: the mapped region covers `byte_len` bytes; not aliased.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pixels.as_ptr(),
                upload_ptr.as_ptr().cast::<u8>(),
                byte_len,
            );
        }

        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        let regions = [region];

        let result = self.one_time_submit(|cmd| {
            let to_dst = image_barrier(
                image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            let to_src = image_barrier(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            // SAFETY: single-threaded recording; barriers order the upload copy
            // before the download copy.
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_dst],
                );
                device.cmd_copy_buffer_to_image(
                    cmd,
                    upload,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions,
                );
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_src],
                );
                device.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback,
                    &regions,
                );
            }
        });

        let out = result.map(|()| {
            let ptr = readback_alloc.mapped_ptr().expect("GpuToCpu mapped");
            // SAFETY: fence was waited on, so the copy is complete.
            unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), byte_len).to_vec() }
        });

        // SAFETY: no work in flight; each object destroyed exactly once.
        unsafe {
            device.destroy_buffer(readback, None);
            device.destroy_buffer(upload, None);
            device.destroy_image(image, None);
        }
        let _ = allocator.free(readback_alloc);
        let _ = allocator.free(upload_alloc);
        let _ = allocator.free(image_alloc);

        out
    }

    /// Draw a full-viewport triangle (via the embedded SPIR-V shaders) over a
    /// red-cleared `width`x`height` `R8G8B8A8` image and read it back. The
    /// fragment shader outputs solid green, so every covered texel reads back
    /// green -- the M10.6 "triangle on the Vulkan backend + pixel readback" gate
    /// exercising the full pipeline (shader modules -> pipeline -> draw).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if any Vulkan call or allocation fails.
    ///
    /// # Panics
    ///
    /// Panics if the readback allocation is not host-mapped.
    // Linear pipeline + render-target setup; viewport dims are small (cast safe).
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn draw_triangle_and_read_back(
        &self,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, VulkanError> {
        use crate::shaders::{TRIANGLE_FRAG_SPV, TRIANGLE_VERT_SPV};
        use gpu_allocator::MemoryLocation;
        use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};

        let device = &self.device;
        let byte_len = (width as usize) * (height as usize) * 4;

        // Render target image + readback buffer.
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create info; destroyed before returning.
        let image = unsafe { device.create_image(&image_info, None) }?;
        // SAFETY: image just created.
        let image_reqs = unsafe { device.get_image_memory_requirements(image) };
        let mut allocator = self
            .allocator
            .as_ref()
            .expect("allocator")
            .lock()
            .expect("lock");
        let image_alloc = allocator
            .allocate(&AllocationCreateDesc {
                name: "tri_image",
                requirements: image_reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| VulkanError::Allocator(e.to_string()))?;
        // SAFETY: allocation satisfies the image requirements.
        unsafe { device.bind_image_memory(image, image_alloc.memory(), image_alloc.offset()) }?;

        let buffer_info = vk::BufferCreateInfo::default()
            .size(byte_len as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid create info; destroyed before returning.
        let buffer = unsafe { device.create_buffer(&buffer_info, None) }?;
        // SAFETY: buffer just created.
        let buffer_reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let buffer_alloc = allocator
            .allocate(&AllocationCreateDesc {
                name: "tri_readback",
                requirements: buffer_reqs,
                location: MemoryLocation::GpuToCpu,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| VulkanError::Allocator(e.to_string()))?;
        // SAFETY: allocation satisfies the buffer requirements.
        unsafe { device.bind_buffer_memory(buffer, buffer_alloc.memory(), buffer_alloc.offset()) }?;

        // Image view, render pass (clear -> store, ending TRANSFER_SRC), framebuffer.
        let subresource = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(subresource);
        // SAFETY: valid create info; destroyed below.
        let view = unsafe { device.create_image_view(&view_info, None) }?;

        let attachment = vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        let attachments = [attachment];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)];
        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpass);
        // SAFETY: valid create info; destroyed below.
        let render_pass = unsafe { device.create_render_pass(&rp_info, None) }?;

        let views = [view];
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&views)
            .width(width)
            .height(height)
            .layers(1);
        // SAFETY: valid create info; destroyed below.
        let framebuffer = unsafe { device.create_framebuffer(&fb_info, None) }?;

        // Graphics pipeline from the embedded shaders.
        let make_module = |code: &[u32]| -> Result<vk::ShaderModule, VulkanError> {
            let info = vk::ShaderModuleCreateInfo::default().code(code);
            // SAFETY: valid SPIR-V (assembled offline); destroyed below.
            Ok(unsafe { device.create_shader_module(&info, None) }?)
        };
        let vert = make_module(TRIANGLE_VERT_SPV)?;
        let frag = make_module(TRIANGLE_FRAG_SPV)?;

        let layout_info = vk::PipelineLayoutCreateInfo::default();
        // SAFETY: valid create info; destroyed below.
        let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }?;

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewports = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissors = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        }];
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewports)
            .scissors(&scissors);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false)];
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let pipeline_info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .color_blend_state(&color_blend)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(0)];
        // SAFETY: valid create info referencing live objects.
        let pipeline =
            unsafe { device.create_graphics_pipelines(self.pipeline_cache, &pipeline_info, None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];

        // Record: clear to red, draw the (green) triangle, copy to the buffer.
        let clear_values = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [1.0, 0.0, 0.0, 1.0],
            },
        }];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .clear_values(&clear_values);
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })];

        let result = self.one_time_submit(|cmd| {
            // SAFETY: single-threaded recording into a fresh command buffer.
            unsafe {
                device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                device.cmd_draw(cmd, 3, 1, 0, 0);
                device.cmd_end_render_pass(cmd);
                device.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &copy,
                );
            }
        });

        let pixels = result.map(|()| {
            let ptr = buffer_alloc.mapped_ptr().expect("GpuToCpu mapped");
            // SAFETY: fence waited; the mapped region covers `byte_len`.
            unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), byte_len).to_vec() }
        });

        // SAFETY: no work in flight; each object destroyed exactly once.
        unsafe {
            device.destroy_pipeline(pipeline, None);
            device.destroy_pipeline_layout(layout, None);
            device.destroy_shader_module(frag, None);
            device.destroy_shader_module(vert, None);
            device.destroy_framebuffer(framebuffer, None);
            device.destroy_render_pass(render_pass, None);
            device.destroy_image_view(view, None);
            device.destroy_buffer(buffer, None);
            device.destroy_image(image, None);
        }
        let _ = allocator.free(buffer_alloc);
        let _ = allocator.free(image_alloc);

        pixels
    }

    /// Records the begin of each counter `query` into `cmd`. Transform-feedback
    /// stream queries (`indexed`) use `vkCmdBeginQueryIndexedEXT` on vertex stream
    /// 0; the rest use the ordinary `vkCmdBeginQuery`. Occlusion queries request
    /// precise counts when `precise` is set.
    ///
    /// # Safety
    ///
    /// `cmd` must be a command buffer in the recording state; each query's pool
    /// was reset and is not already active.
    #[cfg(test)]
    unsafe fn cmd_begin_counter_queries(
        &self,
        cmd: vk::CommandBuffer,
        queries: &[crate::queries::DrawQuery],
    ) {
        for q in queries {
            let flags = if q.precise {
                vk::QueryControlFlags::PRECISE
            } else {
                vk::QueryControlFlags::empty()
            };
            if q.indexed {
                let fp = self
                    .transform_feedback
                    .as_ref()
                    .expect("transform-feedback loader for an indexed counter query")
                    .fp();
                // SAFETY: `cmd` is recording; `fp` belongs to this device.
                unsafe { (fp.cmd_begin_query_indexed_ext)(cmd, q.pool, q.slot, flags, 0) };
            } else {
                // SAFETY: as above.
                unsafe { self.device.cmd_begin_query(cmd, q.pool, q.slot, flags) };
            }
        }
    }

    /// Records the end of each counter `query` into `cmd`, the counterpart of
    /// [`cmd_begin_counter_queries`](Self::cmd_begin_counter_queries).
    ///
    /// # Safety
    ///
    /// `cmd` must be a command buffer in the recording state; each query is
    /// currently active.
    #[cfg(test)]
    unsafe fn cmd_end_counter_queries(
        &self,
        cmd: vk::CommandBuffer,
        queries: &[crate::queries::DrawQuery],
    ) {
        for q in queries {
            if q.indexed {
                let fp = self
                    .transform_feedback
                    .as_ref()
                    .expect("transform-feedback loader for an indexed counter query")
                    .fp();
                // SAFETY: `cmd` is recording; `fp` belongs to this device.
                unsafe { (fp.cmd_end_query_indexed_ext)(cmd, q.pool, q.slot, 0) };
            } else {
                // SAFETY: as above.
                unsafe { self.device.cmd_end_query(cmd, q.pool, q.slot) };
            }
        }
    }

    /// Render to an existing `R8G8B8A8` color `image` (must allow
    /// `COLOR_ATTACHMENT`): clear to `clear_color`, bind a graphics pipeline
    /// built from `vert`/`frag` modules, and draw `vertex_count` vertices. The
    /// image is left in `GENERAL` layout (ready for sampling/readback). This is
    /// the reusable render core the GAL pipeline drives.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if any Vulkan call fails.
    #[cfg(test)]
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::too_many_arguments
    )]
    pub(crate) fn draw_to_image(
        &self,
        image: vk::Image,
        width: u32,
        height: u32,
        vert: vk::ShaderModule,
        frag: vk::ShaderModule,
        vertex_count: u32,
        clear_color: [f32; 4],
        sampled: &[SampledTexture],
        uniform_buffers: &[UniformBufferBinding],
        images: &[StorageImage],
        texel_buffers: &[TexelBuffer],
        tf_buffers: &[(vk::Buffer, vk::DeviceSize, vk::DeviceSize)],
        queries: &[crate::queries::DrawQuery],
        rasterizer: RasterizerState,
        blend: BlendState,
        viewport: Option<vk::Viewport>,
        scissor: Option<vk::Rect2D>,
        ia: InputAssembly,
        instance_count: u32,
        first_instance: u32,
    ) -> Result<(), VulkanError> {
        let device = &self.device;
        let subresource = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(subresource);
        // SAFETY: valid create info; destroyed below.
        let view = unsafe { device.create_image_view(&view_info, None) }?;

        let attachment = [vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::GENERAL)];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)];
        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachment)
            .subpasses(&subpass);
        // SAFETY: valid create info; destroyed below.
        let render_pass = unsafe { device.create_render_pass(&rp_info, None) }?;

        let views = [view];
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&views)
            .width(width)
            .height(height)
            .layers(1);
        // SAFETY: valid create info; destroyed below.
        let framebuffer = unsafe { device.create_framebuffer(&fb_info, None) }?;

        // Build a descriptor set (set 0) for any bound shader resources: sampled
        // textures as COMBINED_IMAGE_SAMPLER (the source image sampled in its
        // `GENERAL` layout) and uniform buffers as UNIFORM_BUFFER.
        let mut sampled_views: Vec<vk::ImageView> = Vec::new();
        let mut descriptor_set_layout = vk::DescriptorSetLayout::null();
        let mut descriptor_pool = vk::DescriptorPool::null();
        let mut descriptor_set = vk::DescriptorSet::null();
        if !sampled.is_empty()
            || !uniform_buffers.is_empty()
            || !images.is_empty()
            || !texel_buffers.is_empty()
        {
            let mut layout_bindings: Vec<vk::DescriptorSetLayoutBinding> = Vec::new();
            for s in sampled {
                layout_bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(s.binding)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::ALL_GRAPHICS),
                );
            }
            for u in uniform_buffers {
                layout_bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(u.binding)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::ALL_GRAPHICS),
                );
            }
            for im in images {
                layout_bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(im.binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::ALL_GRAPHICS),
                );
            }
            for tb in texel_buffers {
                layout_bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(tb.binding)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::ALL_GRAPHICS),
                );
            }
            let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
            // SAFETY: valid create info; destroyed in cleanup.
            descriptor_set_layout =
                unsafe { device.create_descriptor_set_layout(&dsl_info, None) }?;

            let mut pool_sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
            if !sampled.is_empty() {
                pool_sizes.push(
                    vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(u32::try_from(sampled.len()).unwrap_or(1)),
                );
            }
            if !uniform_buffers.is_empty() {
                pool_sizes.push(
                    vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::UNIFORM_BUFFER)
                        .descriptor_count(u32::try_from(uniform_buffers.len()).unwrap_or(1)),
                );
            }
            if !images.is_empty() {
                pool_sizes.push(
                    vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::STORAGE_IMAGE)
                        .descriptor_count(u32::try_from(images.len()).unwrap_or(1)),
                );
            }
            if !texel_buffers.is_empty() {
                pool_sizes.push(
                    vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .descriptor_count(u32::try_from(texel_buffers.len()).unwrap_or(1)),
                );
            }
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&pool_sizes);
            // SAFETY: valid create info; destroyed in cleanup.
            descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }?;

            let set_layouts = [descriptor_set_layout];
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptor_pool)
                .set_layouts(&set_layouts);
            // SAFETY: the pool has room for one set of this layout.
            descriptor_set = unsafe { device.allocate_descriptor_sets(&alloc_info) }?[0];

            let mut image_infos: Vec<vk::DescriptorImageInfo> = Vec::with_capacity(sampled.len());
            for s in sampled {
                let sub = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1);
                let vi = vk::ImageViewCreateInfo::default()
                    .image(s.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(sub);
                // SAFETY: valid create info; destroyed in cleanup.
                let iv = unsafe { device.create_image_view(&vi, None) }?;
                sampled_views.push(iv);
                image_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(iv)
                        .sampler(s.sampler)
                        .image_layout(vk::ImageLayout::GENERAL),
                );
            }
            let buffer_infos: Vec<vk::DescriptorBufferInfo> = uniform_buffers
                .iter()
                .map(|u| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(u.buffer)
                        .offset(u.offset)
                        .range(u.range)
                })
                .collect();

            let mut storage_image_infos: Vec<vk::DescriptorImageInfo> =
                Vec::with_capacity(images.len());
            for im in images {
                let sub = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1);
                let vi = vk::ImageViewCreateInfo::default()
                    .image(im.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(sub);
                // SAFETY: valid create info; destroyed in cleanup.
                let iv = unsafe { device.create_image_view(&vi, None) }?;
                sampled_views.push(iv);
                storage_image_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(iv)
                        .image_layout(vk::ImageLayout::GENERAL),
                );
            }

            let mut writes: Vec<vk::WriteDescriptorSet> = Vec::new();
            for (i, s) in sampled.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(descriptor_set)
                        .dst_binding(s.binding)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(std::slice::from_ref(&image_infos[i])),
                );
            }
            for (i, u) in uniform_buffers.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(descriptor_set)
                        .dst_binding(u.binding)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(std::slice::from_ref(&buffer_infos[i])),
                );
            }
            for (i, im) in images.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(descriptor_set)
                        .dst_binding(im.binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(std::slice::from_ref(&storage_image_infos[i])),
                );
            }
            let texel_views: Vec<vk::BufferView> = texel_buffers.iter().map(|tb| tb.view).collect();
            for (i, tb) in texel_buffers.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(descriptor_set)
                        .dst_binding(tb.binding)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(std::slice::from_ref(&texel_views[i])),
                );
            }
            // SAFETY: writes reference the live views/samplers/buffers + set.
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }

        let set_layouts: Vec<vk::DescriptorSetLayout> =
            if descriptor_set_layout == vk::DescriptorSetLayout::null() {
                Vec::new()
            } else {
                vec![descriptor_set_layout]
            };
        let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        // SAFETY: valid create info; destroyed below.
        let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }?;

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(ia.topology)
            .primitive_restart_enable(ia.primitive_restart);
        // The viewport/scissor default to the full render target; a recorded
        // `set_viewports`/`set_scissors` (passed as `Some`) overrides them.
        let viewports = [viewport.unwrap_or(vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        })];
        let scissors = [scissor.unwrap_or(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        })];
        // Depth-clip control: select the `[-1, 1]` clip depth range when the GAL
        // asked for it, chained onto the viewport state (only when the device
        // supports the extension; else the native `[0, 1]` range is used).
        let mut depth_clip = vk::PipelineViewportDepthClipControlCreateInfoEXT::default()
            .negative_one_to_one(rasterizer.negative_one_to_one);
        let mut viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewports)
            .scissors(&scissors);
        if self.depth_clip_control_supported() {
            viewport_state = viewport_state.push_next(&mut depth_clip);
        }
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            // Non-`FILL` polygon modes need the `fillModeNonSolid` feature; fall
            // back to `FILL` when it is unavailable (upstream leaves Vulkan polygon
            // mode unimplemented -- we apply it where the device supports it).
            .polygon_mode(if self.fill_mode_non_solid_supported() {
                rasterizer.polygon_mode
            } else {
                vk::PolygonMode::FILL
            })
            .cull_mode(rasterizer.cull_mode)
            .front_face(rasterizer.front_face)
            .rasterizer_discard_enable(rasterizer.discard)
            // `depthClampEnable` is only valid when the device feature is enabled.
            .depth_clamp_enable(rasterizer.depth_clamp && self.depth_clamp_supported())
            .depth_bias_enable(rasterizer.depth_bias.is_some())
            .depth_bias_constant_factor(rasterizer.depth_bias.map_or(0.0, |b| b.constant_factor))
            .depth_bias_clamp(rasterizer.depth_bias.map_or(0.0, |b| b.clamp))
            .depth_bias_slope_factor(rasterizer.depth_bias.map_or(0.0, |b| b.slope_factor))
            // A line width greater than 1 needs the `wideLines` feature; clamp to 1
            // when it is unavailable (Vulkan requires a valid `lineWidth`).
            .line_width(if self.wide_lines_supported() || rasterizer.line_width <= 1.0 {
                rasterizer.line_width
            } else {
                1.0
            });
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(blend.write_mask)
            .blend_enable(blend.enable)
            .src_color_blend_factor(blend.src_color)
            .dst_color_blend_factor(blend.dst_color)
            .color_blend_op(blend.color_op)
            .src_alpha_blend_factor(blend.src_alpha)
            .dst_alpha_blend_factor(blend.dst_alpha)
            .alpha_blend_op(blend.alpha_op)];
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
            // `logicOpEnable` is only valid when the device feature is enabled;
            // when set, blending is ignored for all attachments (Vulkan rule).
            .logic_op_enable(blend.logic_op_enable && self.logic_op_supported())
            .logic_op(blend.logic_op)
            .attachments(&blend_attachments)
            .blend_constants(blend.constant);
        let pipeline_info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .color_blend_state(&color_blend)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(0)];
        // SAFETY: valid create info referencing live objects.
        let pipeline =
            unsafe { device.create_graphics_pipelines(self.pipeline_cache, &pipeline_info, None) }
                .map_err(|(_, e)| VulkanError::Vk(e))
                .step_ctx(|| {
                    format!(
                        "draw: create graphics pipeline ({width}x{height}, vert={vert:?}, \
                 frag={frag:?}, vertex_count={vertex_count}, topology={:?}, \
                 sampled={}, ubos={}, images={}, texel_buffers={}, instances={instance_count})",
                        ia.topology,
                        sampled.len(),
                        uniform_buffers.len(),
                        images.len(),
                        texel_buffers.len()
                    )
                })?[0];

        let clear_values = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: clear_color,
            },
        }];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .clear_values(&clear_values);

        let result = self.one_time_submit(|cmd| {
            // SAFETY: single-threaded recording into a fresh command buffer.
            unsafe {
                // Counter queries (if any) are reset outside the render pass.
                for q in queries {
                    device.cmd_reset_query_pool(cmd, q.pool, q.slot, 1);
                }
                device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                if descriptor_set != vk::DescriptorSet::null() {
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        layout,
                        0,
                        &[descriptor_set],
                        &[],
                    );
                }
                // Counter queries begin first so they bracket the entire draw,
                // including any transform-feedback capture below (a
                // transform-feedback-stream query must span the feedback it
                // counts). Occlusion/pipeline-statistics queries spanning the
                // feedback is harmless (the feedback commands emit no samples).
                self.cmd_begin_counter_queries(cmd, queries);
                // Transform-feedback capture brackets the draw (inside the render
                // pass), capturing the `Xfb`-decorated outputs into the bound
                // feedback buffers. Only when the device supports it + buffers set.
                let tf = self
                    .transform_feedback
                    .as_ref()
                    .filter(|_| !tf_buffers.is_empty());
                if let Some(loader) = tf {
                    let bufs: Vec<vk::Buffer> = tf_buffers.iter().map(|b| b.0).collect();
                    let offs: Vec<vk::DeviceSize> = tf_buffers.iter().map(|b| b.1).collect();
                    let sizes: Vec<vk::DeviceSize> = tf_buffers.iter().map(|b| b.2).collect();
                    let count = u32::try_from(bufs.len()).unwrap_or(0);
                    // ash 0.38 exposes only the raw function pointers for this
                    // extension; call them directly.
                    (loader.fp().cmd_bind_transform_feedback_buffers_ext)(
                        cmd,
                        0,
                        count,
                        bufs.as_ptr(),
                        offs.as_ptr(),
                        sizes.as_ptr(),
                    );
                    (loader.fp().cmd_begin_transform_feedback_ext)(
                        cmd,
                        0,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                    );
                }
                device.cmd_draw(cmd, vertex_count, instance_count, 0, first_instance);
                if let Some(loader) = tf {
                    (loader.fp().cmd_end_transform_feedback_ext)(
                        cmd,
                        0,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                    );
                }
                self.cmd_end_counter_queries(cmd, queries);
                device.cmd_end_render_pass(cmd);
            }
        });

        // SAFETY: no work in flight; each object destroyed once (modules are
        // owned by the caller and intentionally not destroyed here).
        unsafe {
            device.destroy_pipeline(pipeline, None);
            device.destroy_pipeline_layout(layout, None);
            device.destroy_framebuffer(framebuffer, None);
            device.destroy_render_pass(render_pass, None);
            device.destroy_image_view(view, None);
            for iv in &sampled_views {
                device.destroy_image_view(*iv, None);
            }
            // Destroying a null pool/layout is a defined no-op (no textures bound).
            device.destroy_descriptor_pool(descriptor_pool, None);
            device.destroy_descriptor_set_layout(descriptor_set_layout, None);
        }
        result.step_ctx(|| {
            format!(
                "draw: record+submit ({width}x{height}, vertex_count={vertex_count}, \
                 instances={instance_count})"
            )
        })
    }

    /// Render an **indexed** draw into an existing `R8G8B8A8` color `image`
    /// (must allow `COLOR_ATTACHMENT`): build a pipeline with the given vertex
    /// `attributes` (each `(location, format, offset)` into a single binding of
    /// `vertex_stride` bytes), upload `vertex_data` + `index_data` to host-visible
    /// vertex/index buffers, clear to `clear_color`, and `vkCmdDrawIndexed`. The
    /// image is left in `GENERAL`. This is the reusable indexed-draw core behind
    /// the GAL pipeline's `draw_indexed`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if any Vulkan call or allocation fails.
    ///
    /// # Panics
    ///
    /// Panics if a host-visible allocation is not mapped (always mapped for
    /// `CpuToGpu`).
    #[cfg(test)]
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::too_many_arguments
    )]
    pub(crate) fn draw_indexed_to_image(
        &self,
        image: vk::Image,
        width: u32,
        height: u32,
        vert: vk::ShaderModule,
        frag: vk::ShaderModule,
        vertex_data: &[u8],
        vertex_stride: u32,
        attributes: &[(u32, vk::Format, u32)],
        index_data: &[u8],
        index_type: vk::IndexType,
        clear_color: [f32; 4],
        queries: &[crate::queries::DrawQuery],
        rasterizer: RasterizerState,
        blend: BlendState,
        depth_stencil: DepthStencilState,
        viewport: Option<vk::Viewport>,
        scissor: Option<vk::Rect2D>,
        ia: InputAssembly,
        instance_count: u32,
        first_instance: u32,
    ) -> Result<(), VulkanError> {
        let device = &self.device;

        // -- Host-visible vertex + index buffers ----------------------------
        let (vbuf, vbuf_alloc) = self
            .create_host_buffer(
                vertex_data.len(),
                vk::BufferUsageFlags::VERTEX_BUFFER,
                gpu_allocator::MemoryLocation::CpuToGpu,
            )
            .step_ctx(|| {
                format!(
                    "indexed draw: create vertex buffer (len={}, stride={vertex_stride})",
                    vertex_data.len()
                )
            })?;
        let vptr = vbuf_alloc.mapped_ptr().expect("CpuToGpu mapped");
        // SAFETY: the mapped region covers `vertex_data.len()` bytes; not aliased.
        unsafe {
            std::ptr::copy_nonoverlapping(
                vertex_data.as_ptr(),
                vptr.as_ptr().cast::<u8>(),
                vertex_data.len(),
            );
        }

        let index_bytes = index_data.len();
        let (ibuf, ibuf_alloc) = self
            .create_host_buffer(
                index_bytes,
                vk::BufferUsageFlags::INDEX_BUFFER,
                gpu_allocator::MemoryLocation::CpuToGpu,
            )
            .step_ctx(|| {
                format!(
                    "indexed draw: create index buffer (len={index_bytes}, type={index_type:?})"
                )
            })?;
        let iptr = ibuf_alloc.mapped_ptr().expect("CpuToGpu mapped");
        // SAFETY: the mapped region covers `index_bytes`; the index bytes are
        // already in guest/host little-endian order; not aliased.
        unsafe {
            std::ptr::copy_nonoverlapping(
                index_data.as_ptr(),
                iptr.as_ptr().cast::<u8>(),
                index_bytes,
            );
        }
        let index_size = match index_type {
            vk::IndexType::UINT8_KHR => 1,
            vk::IndexType::UINT16 => 2,
            _ => 4, // UINT32
        };
        let index_count = u32::try_from(index_bytes / index_size).unwrap_or(u32::MAX);

        // -- Render pass + framebuffer over `image` -------------------------
        let subresource = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(subresource);
        // SAFETY: valid create info; destroyed below.
        let view = unsafe { device.create_image_view(&view_info, None) }.step_ctx(|| {
            format!("indexed draw: create color view ({image:?}, {width}x{height})")
        })?;

        // Transient depth+stencil buffer: the indexed render core always attaches
        // one so a recorded depth/stencil test (`depth_stencil`) can take effect;
        // with the tests disabled (the default) it is inert. Per-draw allocation
        // matches the render core's no-caching model (a fresh render pass/pipeline
        // per draw). `D32_SFLOAT_S8_UINT` carries both a depth and a stencil aspect.
        let ds_format = vk::Format::D32_SFLOAT_S8_UINT;
        let (depth_image, depth_alloc) = self
            .create_depth_image(width, height, ds_format)
            .step_ctx(|| {
                format!("indexed draw: create depth image ({width}x{height} {ds_format:?})")
            })?;
        let depth_view_info = vk::ImageViewCreateInfo::default()
            .image(depth_image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(ds_format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                    .level_count(1)
                    .layer_count(1),
            );
        // SAFETY: valid create info; destroyed below.
        let depth_view = unsafe { device.create_image_view(&depth_view_info, None) }
            .step_ctx(|| format!("indexed draw: create depth view ({width}x{height})"))?;

        let attachment = [
            vk::AttachmentDescription::default()
                .format(vk::Format::R8G8B8A8_UNORM)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::GENERAL),
            vk::AttachmentDescription::default()
                .format(ds_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .stencil_load_op(vk::AttachmentLoadOp::CLEAR)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)];
        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachment)
            .subpasses(&subpass);
        // SAFETY: valid create info; destroyed below.
        let render_pass = unsafe { device.create_render_pass(&rp_info, None) }
            .step_ctx(|| "indexed draw: create render pass".to_string())?;

        let views = [view, depth_view];
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&views)
            .width(width)
            .height(height)
            .layers(1);
        // SAFETY: valid create info; destroyed below.
        let framebuffer = unsafe { device.create_framebuffer(&fb_info, None) }
            .step_ctx(|| format!("indexed draw: create framebuffer ({width}x{height})"))?;

        let layout_info = vk::PipelineLayoutCreateInfo::default();
        // SAFETY: valid create info; destroyed below.
        let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
            .step_ctx(|| "indexed draw: create pipeline layout".to_string())?;

        // -- Graphics pipeline with the requested vertex input --------------
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(c"main"),
        ];
        let bindings = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(vertex_stride)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attrs: Vec<vk::VertexInputAttributeDescription> = attributes
            .iter()
            .map(|&(location, format, offset)| {
                vk::VertexInputAttributeDescription::default()
                    .location(location)
                    .binding(0)
                    .format(format)
                    .offset(offset)
            })
            .collect();
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attrs);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(ia.topology)
            .primitive_restart_enable(ia.primitive_restart);
        // The viewport/scissor default to the full render target; a recorded
        // `set_viewports`/`set_scissors` (passed as `Some`) overrides them.
        let viewports = [viewport.unwrap_or(vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        })];
        let scissors = [scissor.unwrap_or(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        })];
        // Depth-clip control: select the `[-1, 1]` clip depth range when the GAL
        // asked for it, chained onto the viewport state (only when the device
        // supports the extension; else the native `[0, 1]` range is used).
        let mut depth_clip = vk::PipelineViewportDepthClipControlCreateInfoEXT::default()
            .negative_one_to_one(rasterizer.negative_one_to_one);
        let mut viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewports)
            .scissors(&scissors);
        if self.depth_clip_control_supported() {
            viewport_state = viewport_state.push_next(&mut depth_clip);
        }
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            // Non-`FILL` polygon modes need the `fillModeNonSolid` feature; fall
            // back to `FILL` when it is unavailable (upstream leaves Vulkan polygon
            // mode unimplemented -- we apply it where the device supports it).
            .polygon_mode(if self.fill_mode_non_solid_supported() {
                rasterizer.polygon_mode
            } else {
                vk::PolygonMode::FILL
            })
            .cull_mode(rasterizer.cull_mode)
            .front_face(rasterizer.front_face)
            .rasterizer_discard_enable(rasterizer.discard)
            // `depthClampEnable` is only valid when the device feature is enabled.
            .depth_clamp_enable(rasterizer.depth_clamp && self.depth_clamp_supported())
            .depth_bias_enable(rasterizer.depth_bias.is_some())
            .depth_bias_constant_factor(rasterizer.depth_bias.map_or(0.0, |b| b.constant_factor))
            .depth_bias_clamp(rasterizer.depth_bias.map_or(0.0, |b| b.clamp))
            .depth_bias_slope_factor(rasterizer.depth_bias.map_or(0.0, |b| b.slope_factor))
            // A line width greater than 1 needs the `wideLines` feature; clamp to 1
            // when it is unavailable (Vulkan requires a valid `lineWidth`).
            .line_width(if self.wide_lines_supported() || rasterizer.line_width <= 1.0 {
                rasterizer.line_width
            } else {
                1.0
            });
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(blend.write_mask)
            .blend_enable(blend.enable)
            .src_color_blend_factor(blend.src_color)
            .dst_color_blend_factor(blend.dst_color)
            .color_blend_op(blend.color_op)
            .src_alpha_blend_factor(blend.src_alpha)
            .dst_alpha_blend_factor(blend.dst_alpha)
            .alpha_blend_op(blend.alpha_op)];
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
            // `logicOpEnable` is only valid when the device feature is enabled;
            // when set, blending is ignored for all attachments (Vulkan rule).
            .logic_op_enable(blend.logic_op_enable && self.logic_op_supported())
            .logic_op(blend.logic_op)
            .attachments(&blend_attachments)
            .blend_constants(blend.constant);
        let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth_stencil.depth_test)
            .depth_write_enable(depth_stencil.depth_write)
            .depth_compare_op(depth_stencil.depth_compare)
            .stencil_test_enable(depth_stencil.stencil_test)
            .front(depth_stencil.stencil_front)
            .back(depth_stencil.stencil_back);
        let pipeline_info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil_state)
            .color_blend_state(&color_blend)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(0)];
        // SAFETY: valid create info referencing live objects.
        let pipeline =
            unsafe { device.create_graphics_pipelines(self.pipeline_cache, &pipeline_info, None) }
                .map_err(|(_, e)| VulkanError::Vk(e))
                .step_ctx(|| {
                    format!(
                        "indexed draw: create graphics pipeline ({width}x{height}, vert={vert:?}, \
                 frag={frag:?}, stride={vertex_stride}, attributes={attributes:?}, \
                 index_count={index_count} ({index_type:?}), topology={:?}, \
                 vertex_len={}, instances={instance_count})",
                        ia.topology,
                        vertex_data.len()
                    )
                })?[0];

        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: clear_color,
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .clear_values(&clear_values);

        let vbufs = [vbuf];
        let offsets = [0u64];
        let result = self
            .one_time_submit(|cmd| {
                // SAFETY: single-threaded recording into a fresh command buffer; the
                // bound buffers/pipeline outlive the submit (we wait on its fence).
                unsafe {
                    // Counter queries (if any) are reset outside the render pass.
                    for q in queries {
                        device.cmd_reset_query_pool(cmd, q.pool, q.slot, 1);
                    }
                    device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    device.cmd_bind_vertex_buffers(cmd, 0, &vbufs, &offsets);
                    device.cmd_bind_index_buffer(cmd, ibuf, 0, index_type);
                    self.cmd_begin_counter_queries(cmd, queries);
                    device.cmd_draw_indexed(cmd, index_count, instance_count, 0, 0, first_instance);
                    self.cmd_end_counter_queries(cmd, queries);
                    device.cmd_end_render_pass(cmd);
                }
            })
            .step_ctx(|| {
                format!(
                    "indexed draw: record+submit ({width}x{height}, index_count={index_count} \
                     ({index_type:?}), instances={instance_count})"
                )
            });

        // SAFETY: no work in flight; each object destroyed once (the shader
        // modules are owned by the caller and not destroyed here).
        unsafe {
            device.destroy_pipeline(pipeline, None);
            device.destroy_pipeline_layout(layout, None);
            device.destroy_framebuffer(framebuffer, None);
            device.destroy_render_pass(render_pass, None);
            device.destroy_image_view(depth_view, None);
            device.destroy_image_view(view, None);
        }
        self.destroy_image_alloc(depth_image, depth_alloc);
        self.destroy_buffer_alloc(ibuf, ibuf_alloc);
        self.destroy_buffer_alloc(vbuf, vbuf_alloc);
        result
    }

    /// Render an indexed draw with **depth testing** (`LESS` + depth write) into a
    /// fresh `R8G8B8A8` color target backed by a `D32_SFLOAT` depth buffer, then
    /// read the color back. Proves depth attachments + the depth test on the real
    /// GPU. `vertex_data` is `vec3 pos + vec3 color`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if any Vulkan call or allocation fails.
    ///
    /// # Panics
    ///
    /// Panics if the readback allocation is not host-mapped.
    #[cfg(test)] // Proves depth attachments; the GAL draw-path wiring is layered on later.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::too_many_arguments
    )]
    pub(crate) fn draw_indexed_depth_to_image(
        &self,
        width: u32,
        height: u32,
        vert: vk::ShaderModule,
        frag: vk::ShaderModule,
        vertex_data: &[u8],
        vertex_stride: u32,
        attributes: &[(u32, vk::Format, u32)],
        index_data: &[u8],
        index_type: vk::IndexType,
        clear_color: [f32; 4],
    ) -> Result<Vec<u8>, VulkanError> {
        use gpu_allocator::MemoryLocation;
        use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};

        let device = &self.device;
        let byte_len = width as usize * height as usize * 4;

        // Color target (+ transfer source for readback) and depth buffer.
        let (color, color_alloc) = self.create_color_image(
            width,
            height,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let depth_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create info; destroyed before returning.
        let depth = unsafe { device.create_image(&depth_info, None) }?;
        // SAFETY: just created on this device.
        let depth_reqs = unsafe { device.get_image_memory_requirements(depth) };
        let depth_alloc = self
            .allocator
            .as_ref()
            .expect("allocator")
            .lock()
            .expect("lock")
            .allocate(&AllocationCreateDesc {
                name: "depth",
                requirements: depth_reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| VulkanError::Allocator(e.to_string()))?;
        // SAFETY: the allocation satisfies the depth image's requirements.
        unsafe { device.bind_image_memory(depth, depth_alloc.memory(), depth_alloc.offset()) }?;

        // Host-visible vertex + index buffers + readback buffer.
        let (vbuf, vbuf_alloc) = self.create_host_buffer(
            vertex_data.len(),
            vk::BufferUsageFlags::VERTEX_BUFFER,
            MemoryLocation::CpuToGpu,
        )?;
        copy_into_mapped(&vbuf_alloc, vertex_data);
        let (ibuf, ibuf_alloc) = self.create_host_buffer(
            index_data.len(),
            vk::BufferUsageFlags::INDEX_BUFFER,
            MemoryLocation::CpuToGpu,
        )?;
        copy_into_mapped(&ibuf_alloc, index_data);
        let (readback, readback_alloc) = self.create_host_buffer(
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
        )?;

        let index_size = match index_type {
            vk::IndexType::UINT8_KHR => 1,
            vk::IndexType::UINT16 => 2,
            _ => 4,
        };
        let index_count = u32::try_from(index_data.len() / index_size).unwrap_or(u32::MAX);

        // Views.
        let color_view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(color)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )
        }?;
        let depth_view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(depth)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::D32_SFLOAT)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::DEPTH)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )
        }?;

        // Render pass: color + depth attachments.
        let attachments = [
            vk::AttachmentDescription::default()
                .format(vk::Format::R8G8B8A8_UNORM)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::GENERAL),
            vk::AttachmentDescription::default()
                .format(vk::Format::D32_SFLOAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)];
        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpass);
        // SAFETY: valid create info; destroyed below.
        let render_pass = unsafe { device.create_render_pass(&rp_info, None) }?;

        let views = [color_view, depth_view];
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&views)
            .width(width)
            .height(height)
            .layers(1);
        // SAFETY: valid create info; destroyed below.
        let framebuffer = unsafe { device.create_framebuffer(&fb_info, None) }?;
        let layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
        }?;

        // Pipeline with depth test (LESS + write) enabled.
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(c"main"),
        ];
        let bindings = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(vertex_stride)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attrs: Vec<vk::VertexInputAttributeDescription> = attributes
            .iter()
            .map(|&(location, format, offset)| {
                vk::VertexInputAttributeDescription::default()
                    .location(location)
                    .binding(0)
                    .format(format)
                    .offset(offset)
            })
            .collect();
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attrs);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewports = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissors = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        }];
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewports)
            .scissors(&scissors);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false)];
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let pipeline_info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(0)];
        // SAFETY: valid create info referencing live objects.
        let pipeline =
            unsafe { device.create_graphics_pipelines(self.pipeline_cache, &pipeline_info, None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];

        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: clear_color,
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .clear_values(&clear_values);
        let vbufs = [vbuf];
        let offsets = [0u64];
        let copy = [region_full(width, height)];

        let result = self.one_time_submit(|cmd| {
            // SAFETY: single-threaded recording; the bound objects outlive the
            // submit (we wait on its fence).
            unsafe {
                device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                device.cmd_bind_vertex_buffers(cmd, 0, &vbufs, &offsets);
                device.cmd_bind_index_buffer(cmd, ibuf, 0, index_type);
                device.cmd_draw_indexed(cmd, index_count, 1, 0, 0, 0);
                device.cmd_end_render_pass(cmd);
                cmd_barrier(
                    device,
                    cmd,
                    &general_barrier(
                        color,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    ),
                );
                device.cmd_copy_image_to_buffer(
                    cmd,
                    color,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback,
                    &copy,
                );
            }
        });

        let pixels = result.map(|()| {
            let ptr = readback_alloc.mapped_ptr().expect("GpuToCpu mapped");
            // SAFETY: fence waited; mapped region covers `byte_len`.
            unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), byte_len).to_vec() }
        });

        // SAFETY: no work in flight; each object destroyed once.
        unsafe {
            device.destroy_pipeline(pipeline, None);
            device.destroy_pipeline_layout(layout, None);
            device.destroy_framebuffer(framebuffer, None);
            device.destroy_render_pass(render_pass, None);
            device.destroy_image_view(depth_view, None);
            device.destroy_image_view(color_view, None);
            device.destroy_image(depth, None);
        }
        let _ = self
            .allocator
            .as_ref()
            .expect("allocator")
            .lock()
            .expect("lock")
            .free(depth_alloc);
        self.destroy_buffer_alloc(readback, readback_alloc);
        self.destroy_buffer_alloc(ibuf, ibuf_alloc);
        self.destroy_buffer_alloc(vbuf, vbuf_alloc);
        self.destroy_image_alloc(color, color_alloc);
        pixels
    }

    /// Apply a full-screen post-process pass (`vert`/`frag`, e.g. the embedded
    /// FXAA shaders) to `input_pixels` (a `width`x`height` `R8G8B8A8` image): the
    /// input is uploaded as a sampled texture bound at `set 0, binding 0`, a
    /// full-screen triangle samples it through `frag`, and the result is read
    /// back. The reusable post-processing core (FXAA/SMAA/FSR).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if any Vulkan call or allocation fails.
    ///
    /// # Panics
    ///
    /// Panics if `input_pixels.len() != width * height * 4`, or a readback
    /// allocation is not mapped.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn apply_post_process(
        &self,
        vert: vk::ShaderModule,
        frag: vk::ShaderModule,
        width: u32,
        height: u32,
        input_pixels: &[u8],
    ) -> Result<Vec<u8>, VulkanError> {
        let device = &self.device;
        let byte_len = width as usize * height as usize * 4;
        assert_eq!(input_pixels.len(), byte_len, "pixel size mismatch");

        // Input (sampled) + output (render target) images.
        let (input, input_alloc) = self.create_color_image(
            width,
            height,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        )?;
        let input_layout = self.upload_pixels(
            input,
            vk::ImageLayout::UNDEFINED,
            width,
            height,
            input_pixels,
        )?;
        let (output, output_alloc) = self.create_color_image(
            width,
            height,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let sampler = self.create_sampler(
            vk::Filter::LINEAR,
            vk::Filter::LINEAR,
            vk::SamplerAddressMode::CLAMP_TO_EDGE,
        )?;
        let (readback, readback_alloc) = self.create_host_buffer(
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuToCpu,
        )?;

        let view = |image| {
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                );
            // SAFETY: valid create info; destroyed below.
            unsafe { device.create_image_view(&info, None) }
        };
        let input_view = view(input)?;
        let output_view = view(output)?;

        // Descriptor set: one combined image sampler (the input texture).
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: valid create info; destroyed below.
        let dsl = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }?;
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: valid create info; destroyed below (frees its sets).
        let pool = unsafe { device.create_descriptor_pool(&pool_info, None) }?;
        let set_layouts = [dsl];
        let set_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&set_layouts);
        // SAFETY: valid allocate info; the set is freed with the pool.
        let set = unsafe { device.allocate_descriptor_sets(&set_alloc) }?[0];
        let image_infos = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(input_view)
            .image_layout(input_layout)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&image_infos)];
        // SAFETY: the set + image/sampler are live; the write is well-formed.
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        // Render pass + framebuffer over the output image.
        let attachment = [vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::GENERAL)];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)];
        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachment)
            .subpasses(&subpass);
        // SAFETY: valid create info; destroyed below.
        let render_pass = unsafe { device.create_render_pass(&rp_info, None) }?;
        let views = [output_view];
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&views)
            .width(width)
            .height(height)
            .layers(1);
        // SAFETY: valid create info; destroyed below.
        let framebuffer = unsafe { device.create_framebuffer(&fb_info, None) }?;
        let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        // SAFETY: valid create info; destroyed below.
        let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }?;

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewports = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissors = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        }];
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewports)
            .scissors(&scissors);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false)];
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let pipeline_info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .color_blend_state(&color_blend)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(0)];
        // SAFETY: valid create info referencing live objects.
        let pipeline =
            unsafe { device.create_graphics_pipelines(self.pipeline_cache, &pipeline_info, None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];

        let clear_values = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        }];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .clear_values(&clear_values);
        let sets = [set];
        let copy = [region_full(width, height)];

        let result = self.one_time_submit(|cmd| {
            // SAFETY: single-threaded recording; bound objects outlive the submit.
            unsafe {
                device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &sets,
                    &[],
                );
                device.cmd_draw(cmd, 3, 1, 0, 0);
                device.cmd_end_render_pass(cmd);
                cmd_barrier(
                    device,
                    cmd,
                    &general_barrier(
                        output,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    ),
                );
                device.cmd_copy_image_to_buffer(
                    cmd,
                    output,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback,
                    &copy,
                );
            }
        });

        let pixels = result.map(|()| {
            let ptr = readback_alloc.mapped_ptr().expect("GpuToCpu mapped");
            // SAFETY: fence waited; mapped region covers `byte_len`.
            unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), byte_len).to_vec() }
        });

        // SAFETY: no work in flight; each object destroyed once.
        unsafe {
            device.destroy_pipeline(pipeline, None);
            device.destroy_pipeline_layout(layout, None);
            device.destroy_framebuffer(framebuffer, None);
            device.destroy_render_pass(render_pass, None);
            device.destroy_descriptor_pool(pool, None);
            device.destroy_descriptor_set_layout(dsl, None);
            device.destroy_image_view(output_view, None);
            device.destroy_image_view(input_view, None);
        }
        self.destroy_sampler(sampler);
        self.destroy_buffer_alloc(readback, readback_alloc);
        self.destroy_image_alloc(output, output_alloc);
        self.destroy_image_alloc(input, input_alloc);
        pixels
    }

    /// Apply the embedded FXAA post-process to `input_pixels` (`R8G8B8A8`),
    /// returning the anti-aliased result. Convenience over
    /// [`Self::apply_post_process`] with the embedded `FXAA_VERT_SPV` /
    /// `FXAA_FRAG_SPV` shaders.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if shader creation or the pass fails.
    pub fn fxaa(
        &self,
        width: u32,
        height: u32,
        input_pixels: &[u8],
    ) -> Result<Vec<u8>, VulkanError> {
        let vert = self.create_shader_module(crate::shaders::FXAA_VERT_SPV)?;
        let frag = self.create_shader_module(crate::shaders::FXAA_FRAG_SPV)?;
        let result = self.apply_post_process(vert, frag, width, height, input_pixels);
        self.destroy_shader_module(frag);
        self.destroy_shader_module(vert);
        result
    }

    /// Dispatch the compute shader `comp` over `groups` (x, y, z) workgroups, with
    /// the given `storage_buffers` (each `(binding, buffer, byte_size)`) bound as
    /// `STORAGE_BUFFER`s in `set 0`. The results are left in the buffers (read
    /// them back via the buffer registry). The compute core behind the GAL
    /// pipeline's `dispatch_compute`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if any Vulkan call fails.
    #[cfg(test)]
    #[allow(clippy::too_many_lines)] // Linear descriptor + pipeline setup + teardown.
    pub(crate) fn dispatch_compute(
        &self,
        comp: vk::ShaderModule,
        storage_buffers: &[(u32, vk::Buffer, u64)],
        groups: [u32; 3],
    ) -> Result<(), VulkanError> {
        let device = &self.device;

        // Descriptor set layout: one storage buffer per provided binding.
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = storage_buffers
            .iter()
            .map(|&(binding, _, _)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: valid create info; destroyed below.
        let dsl = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }?;

        let descriptor_count = u32::try_from(storage_buffers.len().max(1)).unwrap_or(1);
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(descriptor_count)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: valid create info; destroyed below (frees its sets).
        let pool = unsafe { device.create_descriptor_pool(&pool_info, None) }?;

        let set_layouts = [dsl];
        let set_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&set_layouts);
        // SAFETY: valid allocate info; the set is freed with the pool.
        let set = unsafe { device.allocate_descriptor_sets(&set_alloc) }?[0];

        // One `DescriptorBufferInfo` per buffer (kept alive for the update call).
        let buffer_infos: Vec<[vk::DescriptorBufferInfo; 1]> = storage_buffers
            .iter()
            .map(|&(_, buffer, size)| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(0)
                    .range(size)]
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = storage_buffers
            .iter()
            .zip(&buffer_infos)
            .map(|(&(binding, _, _), info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        // SAFETY: the set/buffers are live; the writes are well-formed.
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        // SAFETY: valid create info; destroyed below.
        let pipeline_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }?;

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(comp)
            .name(c"main");
        let cp_infos = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout)];
        // SAFETY: valid create info referencing live objects.
        let pipeline =
            unsafe { device.create_compute_pipelines(self.pipeline_cache, &cp_infos, None) }
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];

        let sets = [set];
        let result = self.one_time_submit(|cmd| {
            // SAFETY: single-threaded recording; the dispatch writes the SSBOs,
            // then a barrier makes the writes visible to host read-back.
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline_layout,
                    0,
                    &sets,
                    &[],
                );
                device.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
        });

        // SAFETY: no work in flight; each object created above, destroyed once.
        unsafe {
            device.destroy_pipeline(pipeline, None);
            device.destroy_pipeline_layout(pipeline_layout, None);
            device.destroy_descriptor_pool(pool, None);
            device.destroy_descriptor_set_layout(dsl, None);
        }
        result
    }

    /// Record `record` onto the active batched command buffer (ending any open
    /// render pass), submit it, and wait for all in-flight GPU work to finish.
    /// Reuses the persistent [`CommandRecorder`](crate::cb_pool::CommandRecorder)
    /// pool so no command pool or fence is allocated per call.
    pub(crate) fn one_time_submit(
        &self,
        record: impl FnOnce(vk::CommandBuffer),
    ) -> Result<(), VulkanError> {
        let mut rec = self.recorder.lock();
        rec.end_render_pass_flush(self, crate::cb_pool::FlushRpCause::OneTime);
        let (_, cmd) = rec.ensure_recording(self)?;
        // SAFETY: `cmd` is recording.
        unsafe { self.checkpoint(cmd, CheckpointKind::ImageOps, 0) };
        record(cmd);
        rec.flush_and_wait(self)
    }

    /// Create a device-local image with arbitrary Vulkan format, dimensions,
    /// mip levels, array layers, sample count, and usage flags.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if image creation or allocation fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_image_2d(
        &self,
        width: u32,
        height: u32,
        depth: u32,
        image_type: vk::ImageType,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        levels: u32,
        layers: u32,
        samples: vk::SampleCountFlags,
        flags: vk::ImageCreateFlags,
    ) -> Result<(vk::Image, crate::memory::Allocation), VulkanError> {
        self.create_image_2d_with_hint(
            width,
            height,
            depth,
            image_type,
            format,
            usage,
            levels,
            layers,
            samples,
            flags,
            &[],
            false,
            false,
        )
    }

    /// Like [`Self::create_image_2d`]. If `flags` have `MUTABLE_FORMAT`, `view_formats` are
    /// all the formats of its views, or empty if they can have any compatible format.
    /// `is_sampler_hint` tells that the image is created to be sampled, even if `usage`
    /// would allow drawing to it. When `prefer_system_memory` is `true`, discrete GPUs
    /// allocate directly from GPU-accessible non-`DEVICE_LOCAL` system RAM.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if image creation or allocation fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_image_2d_with_hint(
        &self,
        width: u32,
        height: u32,
        depth: u32,
        image_type: vk::ImageType,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        levels: u32,
        layers: u32,
        samples: vk::SampleCountFlags,
        flags: vk::ImageCreateFlags,
        view_formats: &[vk::Format],
        is_sampler_hint: bool,
        prefer_system_memory: bool,
    ) -> Result<(vk::Image, crate::memory::Allocation), VulkanError> {
        use gpu_allocator::MemoryLocation;
        use gpu_allocator::vulkan::AllocationScheme;

        let max_dim = if image_type == vk::ImageType::TYPE_3D {
            2048u32
        } else {
            16_384u32
        };
        let w = width.clamp(1, max_dim);
        let h = height.clamp(1, max_dim);
        let d = depth.clamp(1, 2048);
        let layers = layers.clamp(1, 2048);
        let max_extent = w.max(h).max(if image_type == vk::ImageType::TYPE_3D {
            d
        } else {
            1
        });
        let max_mips = (32 - max_extent.leading_zeros()).max(1);
        let levels = levels.clamp(1, max_mips);
        let mut info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(format)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: d,
            })
            .mip_levels(levels)
            .array_layers(layers.max(1))
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(view_formats);
        if !view_formats.is_empty() && flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT) {
            info = info.push_next(&mut format_list);
        }
        // SAFETY: valid create info; ownership transferred to caller.
        let image = match unsafe { self.device.create_image(&info, None) } {
            Ok(img) => img,
            Err(vk::Result::ERROR_FEATURE_NOT_PRESENT)
                if flags.intersects(
                    vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE
                        | vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE,
                ) =>
            {
                let fallback_flags = flags
                    & !(vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE
                        | vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE);
                let fallback_info = info.flags(fallback_flags);
                // SAFETY: valid fallback create info; ownership transferred to caller.
                unsafe { self.device.create_image(&fallback_info, None) }?
            }
            Err(e) => return Err(e.into()),
        };
        // SAFETY: image created above on this device.
        let reqs = unsafe { self.device.get_image_memory_requirements(image) };
        let allocation = match self.allocate_resilient(
            image_allocation_name(
                usage,
                image_type,
                levels,
                layers,
                reqs.size,
                is_sampler_hint,
            ),
            reqs,
            MemoryLocation::GpuOnly,
            false,
            AllocationScheme::DedicatedImage(image),
            Some(MemoryLocation::CpuToGpu),
            is_proactively_routable_sampled_image(
                usage,
                image_type,
                levels,
                layers,
                is_sampler_hint,
            ),
            prefer_system_memory,
            if is_dedicated_rt_format(format, usage) {
                DedicatedThresholdClass::AttachmentRtFormat
            } else {
                DedicatedThresholdClass::Standard
            },
        ) {
            Ok(alloc) => alloc,
            Err(e) => {
                // SAFETY: image is not bound or referenced anywhere.
                unsafe { self.device.destroy_image(image, None) };
                return Err(e);
            }
        };
        // SAFETY: allocation satisfies image memory requirements.
        if let Err(e) = unsafe {
            self.device
                .bind_image_memory(image, allocation.memory(), allocation.offset())
        } {
            self.destroy_image_alloc(image, allocation);
            return Err(e.into());
        }
        // Defensively clear any stale MSAA slice views/framebuffers if the
        // driver reused a previously destroyed `VkImage` handle value.
        let stale_msaa = self
            .msaa_copy
            .lock()
            .as_mut()
            .map(|c| c.invalidate_image(image))
            .unwrap_or_default();
        for res in stale_msaa {
            self.defer_drop(res, 0);
        }
        Ok((image, allocation))
    }

    /// Create a `VkImageView` for `image`, chaining `VkImageViewUsageCreateInfo`
    /// when `usage` is non-empty so views over `EXTENDED_USAGE` images only
    /// claim usages supported by `format` (`VUID-VkImageViewCreateInfo-usage-02274`).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if `vkCreateImageView` fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_image_view(
        &self,
        image: vk::Image,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        swizzle: vk::ComponentMapping,
        base_level: u32,
        level_count: u32,
        base_layer: u32,
        layer_count: u32,
        usage: vk::ImageUsageFlags,
    ) -> Result<vk::ImageView, VulkanError> {
        let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let mut info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(format)
            .components(swizzle)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(base_level)
                    .level_count(level_count.max(1))
                    .base_array_layer(base_layer)
                    .layer_count(layer_count.max(1)),
            );
        if !usage.is_empty() {
            info = info.push_next(&mut usage_info);
        }
        // SAFETY: `image` is live on this device; caller manages view lifetime.
        let view = unsafe { self.device.create_image_view(&info, None) }?;
        self.live_handles.lock().insert_image_view(view);
        Ok(view)
    }

    /// Transition an image from `old_layout` to `GENERAL` on the active batched
    /// command buffer (no CPU wait).
    pub(crate) fn transition_image_to_general(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        level_count: u32,
        layer_count: u32,
    ) -> Result<(), VulkanError> {
        if old_layout == vk::ImageLayout::GENERAL {
            return Ok(());
        }
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(old_layout)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .level_count(level_count.max(1))
                    .layer_count(layer_count.max(1)),
            );
        let device = &self.device;
        self.record_batched(|cmd| {
            // SAFETY: `cmd` is recording outside a render pass.
            unsafe { cmd_barrier(device, cmd, &barrier) };
        })
    }

    /// Build a subresource-scoped `VkImageMemoryBarrier` targeting `(aspect, level, layer)`.
    fn subresource_barrier(
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        level: u32,
        layer: u32,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
    ) -> vk::ImageMemoryBarrier<'static> {
        #[cfg(test)]
        note_barrier(old_layout, new_layout);
        vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(single_subresource(aspect, level, layer))
    }

    /// Copy `width`x`height` texels from `src` `(src_level, src_layer)` to `dst`
    /// `(dst_level, dst_layer)` with matching `aspect`, leaving `src` in
    /// `src_final_layout` and `dst` in `dst_final_layout`.
    /// Used by `VulkanTexture::copy_to` and `copy_to_layer`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if command submission fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_image(
        &self,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        src_final_layout: vk::ImageLayout,
        src_aspect: vk::ImageAspectFlags,
        src_level: u32,
        src_layer: u32,
        src_z: i32,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        dst_final_layout: vk::ImageLayout,
        dst_aspect: vk::ImageAspectFlags,
        dst_level: u32,
        dst_layer: u32,
        dst_z: i32,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Result<(), VulkanError> {
        self.copy_image_region(
            (
                src, src_layout, src_aspect, src_level, src_layer, 0, 0, src_z,
            ),
            (
                dst, dst_layout, dst_aspect, dst_level, dst_layer, 0, 0, dst_z,
            ),
            src_final_layout,
            dst_final_layout,
            width,
            height,
            depth,
        )
    }

    /// Copy a sub-rectangle `(src_x, src_y, src_z)` -> `(dst_x, dst_y, dst_z)`
    /// of extent `(width, height, depth)` between two images using
    /// `vkCmdCopyImage`, leaving `src` in `src_final_layout` and `dst` in
    /// `dst_final_layout`. Safe when `src == dst`; a copy within one subresource
    /// leaves it in `dst_final_layout`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if command submission fails.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn copy_image_region(
        &self,
        src: (
            vk::Image,
            vk::ImageLayout,
            vk::ImageAspectFlags,
            u32,
            u32,
            i32,
            i32,
            i32,
        ),
        dst: (
            vk::Image,
            vk::ImageLayout,
            vk::ImageAspectFlags,
            u32,
            u32,
            i32,
            i32,
            i32,
        ),
        src_final_layout: vk::ImageLayout,
        dst_final_layout: vk::ImageLayout,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Result<(), VulkanError> {
        let (src, src_layout, src_aspect, src_level, src_layer, src_x, src_y, src_z) = src;
        let (dst, dst_layout, dst_aspect, dst_level, dst_layer, dst_x, dst_y, dst_z) = dst;
        let device = &self.device;
        let src_sub = vk::ImageSubresourceLayers::default()
            .aspect_mask(src_aspect)
            .mip_level(src_level)
            .base_array_layer(src_layer)
            .layer_count(1);
        let dst_sub = vk::ImageSubresourceLayers::default()
            .aspect_mask(dst_aspect)
            .mip_level(dst_level)
            .base_array_layer(dst_layer)
            .layer_count(1);
        let regions = [vk::ImageCopy::default()
            .src_subresource(src_sub)
            .src_offset(vk::Offset3D {
                x: src_x,
                y: src_y,
                z: src_z,
            })
            .dst_subresource(dst_sub)
            .dst_offset(vk::Offset3D {
                x: dst_x,
                y: dst_y,
                z: dst_z,
            })
            .extent(vk::Extent3D {
                width,
                height,
                depth: depth.max(1),
            })];
        let same_subresource = src == dst && src_level == dst_level && src_layer == dst_layer;
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            ryujinx_common::performance_counter::perf_prof::record_vk_img_transfer();
        }
        let stages = image_access_stages(src_aspect | dst_aspect);
        self.record_batched(|cmd| {
            if same_subresource {
                let to_gen = Self::subresource_barrier(
                    src,
                    src_aspect,
                    src_level,
                    src_layer,
                    src_layout,
                    vk::ImageLayout::GENERAL,
                );
                let to_final = final_barrier(
                    src,
                    single_subresource(src_aspect, src_level, src_layer),
                    vk::ImageLayout::GENERAL,
                    dst_final_layout,
                );
                // SAFETY: recorded onto the active command buffer outside a render pass.
                unsafe {
                    device.cmd_pipeline_barrier(
                        cmd,
                        stages,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_gen],
                    );
                    device.cmd_copy_image(
                        cmd,
                        src,
                        vk::ImageLayout::GENERAL,
                        dst,
                        vk::ImageLayout::GENERAL,
                        &regions,
                    );
                    cmd_final_barriers(device, cmd, [to_final]);
                }
            } else {
                let to_src = Self::subresource_barrier(
                    src,
                    src_aspect,
                    src_level,
                    src_layer,
                    src_layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                let to_dst = Self::subresource_barrier(
                    dst,
                    dst_aspect,
                    dst_level,
                    dst_layer,
                    dst_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
                let to_final = [
                    final_barrier(
                        src,
                        single_subresource(src_aspect, src_level, src_layer),
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        src_final_layout,
                    ),
                    final_barrier(
                        dst,
                        single_subresource(dst_aspect, dst_level, dst_layer),
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        dst_final_layout,
                    ),
                ];
                // SAFETY: recorded onto the active command buffer outside a render pass.
                unsafe {
                    device.cmd_pipeline_barrier(
                        cmd,
                        stages,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_src, to_dst],
                    );
                    device.cmd_copy_image(
                        cmd,
                        src,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &regions,
                    );
                    cmd_final_barriers(device, cmd, to_final);
                }
            }
        })?;
        Ok(())
    }

    /// Copy a single-aspect image slice between mismatched aspects (e.g.
    /// `D32_SFLOAT <-> R32_SFLOAT` or `D16_UNORM <-> R16_UNORM`) via a
    /// transient device-local staging buffer on the GPU (`vkCmdCopyImageToBuffer`
    /// -> buffer barrier -> `vkCmdCopyBufferToImage`), leaving `src` in
    /// `src_final_layout` and `dst` in `dst_final_layout` with zero CPU stall.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if buffer allocation or command recording fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_image_via_buffer(
        &self,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        src_final_layout: vk::ImageLayout,
        src_aspect: vk::ImageAspectFlags,
        src_level: u32,
        src_layer: u32,
        src_z: i32,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        dst_final_layout: vk::ImageLayout,
        dst_aspect: vk::ImageAspectFlags,
        dst_level: u32,
        dst_layer: u32,
        dst_z: i32,
        width: u32,
        height: u32,
        bytes_per_pixel: u32,
    ) -> Result<(), VulkanError> {
        let byte_len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(bytes_per_pixel as usize);
        if byte_len == 0 {
            return Ok(());
        }
        let (scratch, alloc) = self.create_host_buffer(
            byte_len,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuOnly,
        )?;
        let device = &self.device;
        let src_region = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(src_aspect)
                    .mip_level(src_level)
                    .base_array_layer(src_layer)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D {
                x: 0,
                y: 0,
                z: src_z,
            })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })];
        let dst_region = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(dst_aspect)
                    .mip_level(dst_level)
                    .base_array_layer(dst_layer)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D {
                x: 0,
                y: 0,
                z: dst_z,
            })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })];
        let to_src = Self::subresource_barrier(
            src,
            src_aspect,
            src_level,
            src_layer,
            src_layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        let to_dst = Self::subresource_barrier(
            dst,
            dst_aspect,
            dst_level,
            dst_layer,
            dst_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let buf_barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(scratch)
            .offset(0)
            .size(byte_len as u64);
        let to_final = [
            final_barrier(
                src,
                single_subresource(src_aspect, src_level, src_layer),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                src_final_layout,
            ),
            final_barrier(
                dst,
                single_subresource(dst_aspect, dst_level, dst_layer),
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                dst_final_layout,
            ),
        ];
        let stages = image_access_stages(src_aspect | dst_aspect);
        let res = self.record_batched(|cmd| {
            // SAFETY: recorded onto the active command buffer outside a render pass;
            // `scratch` is deferred for destruction after this submission retires.
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    stages,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_src, to_dst],
                );
                device.cmd_copy_image_to_buffer(
                    cmd,
                    src,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    scratch,
                    &src_region,
                );
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[buf_barrier],
                    &[],
                );
                device.cmd_copy_buffer_to_image(
                    cmd,
                    scratch,
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &dst_region,
                );
                cmd_final_barriers(device, cmd, to_final);
            }
        });
        self.defer_drop(
            crate::cb_pool::DeferredResource::Buffer(scratch, Some(alloc)),
            byte_len as u64,
        );
        res
    }

    /// Resolve a multisampled color image region `(src_x, src_y, src_z)` into a
    /// single-sampled destination image `(dst_x, dst_y, dst_z)` of matching
    /// Vulkan format via `vkCmdResolveImage`, leaving `src` in `src_final_layout` and
    /// `dst` in `dst_final_layout`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if command submission fails.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn resolve_image(
        &self,
        src: (vk::Image, vk::ImageLayout, u32, u32, i32, i32, i32),
        dst: (vk::Image, vk::ImageLayout, u32, u32, i32, i32, i32),
        src_final_layout: vk::ImageLayout,
        dst_final_layout: vk::ImageLayout,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Result<(), VulkanError> {
        let (src, src_layout, src_level, src_layer, src_x, src_y, src_z) = src;
        let (dst, dst_layout, dst_level, dst_layer, dst_x, dst_y, dst_z) = dst;
        let device = &self.device;
        let src_sub = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .mip_level(src_level)
            .base_array_layer(src_layer)
            .layer_count(1);
        let dst_sub = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .mip_level(dst_level)
            .base_array_layer(dst_layer)
            .layer_count(1);
        let regions = [vk::ImageResolve::default()
            .src_subresource(src_sub)
            .src_offset(vk::Offset3D {
                x: src_x,
                y: src_y,
                z: src_z,
            })
            .dst_subresource(dst_sub)
            .dst_offset(vk::Offset3D {
                x: dst_x,
                y: dst_y,
                z: dst_z,
            })
            .extent(vk::Extent3D {
                width,
                height,
                depth: depth.max(1),
            })];
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            ryujinx_common::performance_counter::perf_prof::record_vk_img_transfer();
        }
        let stages = image_access_stages(vk::ImageAspectFlags::COLOR);
        self.record_batched(|cmd| {
            let to_src = Self::subresource_barrier(
                src,
                vk::ImageAspectFlags::COLOR,
                src_level,
                src_layer,
                src_layout,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            let to_dst = Self::subresource_barrier(
                dst,
                vk::ImageAspectFlags::COLOR,
                dst_level,
                dst_layer,
                dst_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            let to_final = [
                final_barrier(
                    src,
                    single_subresource(vk::ImageAspectFlags::COLOR, src_level, src_layer),
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_final_layout,
                ),
                final_barrier(
                    dst,
                    single_subresource(vk::ImageAspectFlags::COLOR, dst_level, dst_layer),
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    dst_final_layout,
                ),
            ];
            // SAFETY: recorded onto the active command buffer outside a render pass.
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    stages,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_src, to_dst],
                );
                device.cmd_resolve_image(
                    cmd,
                    src,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions,
                );
                cmd_final_barriers(device, cmd, to_final);
            }
        })?;
        Ok(())
    }

    /// [`Self::blit_image_to_layouts`] that leaves both images in `GENERAL`, where
    /// `VulkanPipeline::draw_texture` expects them.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if command submission fails.
    pub(crate) fn blit_image(
        &self,
        src: (
            vk::Image,
            vk::ImageLayout,
            vk::ImageAspectFlags,
            u32,
            u32,
            i32,
        ),
        dst: (
            vk::Image,
            vk::ImageLayout,
            vk::ImageAspectFlags,
            u32,
            u32,
            i32,
        ),
        src_region: [i32; 4],
        dst_region: [i32; 4],
        linear: bool,
    ) -> Result<(), VulkanError> {
        self.blit_image_to_layouts(
            src,
            dst,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            src_region,
            dst_region,
            linear,
        )
    }

    /// Blit `src_region` of `src` (currently `src_layout`) into `dst_region` of
    /// `dst` (currently `dst_layout`) with optional `linear` filtering (scaling),
    /// leaving `src` in `src_final_layout` and `dst` in `dst_final_layout`. A blit
    /// within one subresource leaves it in `dst_final_layout`. Each region is
    /// `[x0, y0, x1, y1]`. Used by `VulkanTexture::copy_to_region`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if command submission fails.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn blit_image_to_layouts(
        &self,
        src: (
            vk::Image,
            vk::ImageLayout,
            vk::ImageAspectFlags,
            u32,
            u32,
            i32,
        ),
        dst: (
            vk::Image,
            vk::ImageLayout,
            vk::ImageAspectFlags,
            u32,
            u32,
            i32,
        ),
        src_final_layout: vk::ImageLayout,
        dst_final_layout: vk::ImageLayout,
        src_region: [i32; 4],
        dst_region: [i32; 4],
        linear: bool,
    ) -> Result<(), VulkanError> {
        let (src, src_layout, src_aspect, src_level, src_layer, src_z) = src;
        let (dst, dst_layout, dst_aspect, dst_level, dst_layer, dst_z) = dst;
        let device = &self.device;
        let src_sub = vk::ImageSubresourceLayers::default()
            .aspect_mask(src_aspect)
            .mip_level(src_level)
            .base_array_layer(src_layer)
            .layer_count(1);
        let dst_sub = vk::ImageSubresourceLayers::default()
            .aspect_mask(dst_aspect)
            .mip_level(dst_level)
            .base_array_layer(dst_layer)
            .layer_count(1);
        let regions = [vk::ImageBlit::default()
            .src_subresource(src_sub)
            .src_offsets([
                vk::Offset3D {
                    x: src_region[0],
                    y: src_region[1],
                    z: src_z,
                },
                vk::Offset3D {
                    x: src_region[2],
                    y: src_region[3],
                    z: src_z.saturating_add(1),
                },
            ])
            .dst_subresource(dst_sub)
            .dst_offsets([
                vk::Offset3D {
                    x: dst_region[0],
                    y: dst_region[1],
                    z: dst_z,
                },
                vk::Offset3D {
                    x: dst_region[2],
                    y: dst_region[3],
                    z: dst_z.saturating_add(1),
                },
            ])];
        let filter = if linear && src_aspect == vk::ImageAspectFlags::COLOR {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        let same_subresource = src == dst && src_level == dst_level && src_layer == dst_layer;
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            ryujinx_common::performance_counter::perf_prof::record_vk_img_transfer();
        }
        let stages = image_access_stages(src_aspect | dst_aspect);
        self.record_batched(|cmd| {
            if same_subresource {
                let to_gen = Self::subresource_barrier(
                    src,
                    src_aspect,
                    src_level,
                    src_layer,
                    src_layout,
                    vk::ImageLayout::GENERAL,
                );
                let to_final = final_barrier(
                    src,
                    single_subresource(src_aspect, src_level, src_layer),
                    vk::ImageLayout::GENERAL,
                    dst_final_layout,
                );
                // SAFETY: recorded onto the active command buffer outside a render pass.
                unsafe {
                    device.cmd_pipeline_barrier(
                        cmd,
                        stages,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_gen],
                    );
                    device.cmd_blit_image(
                        cmd,
                        src,
                        vk::ImageLayout::GENERAL,
                        dst,
                        vk::ImageLayout::GENERAL,
                        &regions,
                        filter,
                    );
                    cmd_final_barriers(device, cmd, [to_final]);
                }
            } else {
                let to_src = Self::subresource_barrier(
                    src,
                    src_aspect,
                    src_level,
                    src_layer,
                    src_layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                let to_dst = Self::subresource_barrier(
                    dst,
                    dst_aspect,
                    dst_level,
                    dst_layer,
                    dst_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
                let to_final = [
                    final_barrier(
                        src,
                        single_subresource(src_aspect, src_level, src_layer),
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        src_final_layout,
                    ),
                    final_barrier(
                        dst,
                        single_subresource(dst_aspect, dst_level, dst_layer),
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        dst_final_layout,
                    ),
                ];
                // SAFETY: recorded onto the active command buffer outside a render pass.
                unsafe {
                    device.cmd_pipeline_barrier(
                        cmd,
                        stages,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_src, to_dst],
                    );
                    device.cmd_blit_image(
                        cmd,
                        src,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &regions,
                        filter,
                    );
                    cmd_final_barriers(device, cmd, to_final);
                }
            }
        })?;
        Ok(())
    }

    /// Create a `width`x`height` `R8G8B8A8_UNORM` device-local color image with
    /// `usage`, returning the image and its backing allocation. Caller owns both
    /// (free via [`destroy_image_alloc`]).
    pub(crate) fn create_color_image(
        &self,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
    ) -> Result<(vk::Image, crate::memory::Allocation), VulkanError> {
        use gpu_allocator::MemoryLocation;
        use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};

        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create info; ownership transferred to the caller.
        let image = unsafe { self.device.create_image(&info, None) }?;
        // SAFETY: image just created on this device.
        let reqs = unsafe { self.device.get_image_memory_requirements(image) };
        let allocation = self
            .allocator
            .as_ref()
            .expect("allocator")
            .lock()
            .expect("lock")
            .allocate(&AllocationCreateDesc {
                name: "texture",
                requirements: reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| VulkanError::Allocator(e.to_string()))?;
        // SAFETY: the allocation satisfies the image's requirements.
        unsafe {
            self.device
                .bind_image_memory(image, allocation.memory(), allocation.offset())
        }?;
        Ok((image, allocation))
    }

    /// Destroy an image and free its allocation (the inverse of
    /// [`create_color_image`]).
    pub(crate) fn destroy_image_alloc(
        &self,
        image: vk::Image,
        allocation: crate::memory::Allocation,
    ) {
        let sampled = allocation.is_sampled_vram();
        let spilled = allocation.is_spilled();
        if sampled {
            self.release_sampled_vram_bytes(allocation.size());
        }
        if spilled {
            self.release_spilled_bytes(allocation.size());
        }
        if !sampled && !spilled {
            self.release_routed_allocation(&allocation);
        }
        // Destroy any remaining cached MSAA slice framebuffers/views referencing
        // `image` before destroying `image` itself (GPU is already done with `image`).
        let stale_msaa = self
            .msaa_copy
            .lock()
            .as_mut()
            .map(|c| c.invalidate_image(image))
            .unwrap_or_default();
        for res in stale_msaa {
            match res {
                crate::cb_pool::DeferredResource::Framebuffer(fb) => {
                    // SAFETY: `image` is being destroyed so no GPU work uses `fb`.
                    unsafe { self.device.destroy_framebuffer(fb, None) };
                }
                crate::cb_pool::DeferredResource::ImageView(v) => {
                    // SAFETY: `image` is being destroyed so no GPU work uses `v`.
                    unsafe { self.device.destroy_image_view(v, None) };
                }
                _ => {}
            }
        }
        // SAFETY: `image` was created by this device and is destroyed once.
        unsafe { self.device.destroy_image(image, None) };
        if let Some(allocator) = self.allocator.as_ref() {
            let _ = allocator.lock().expect("lock").free(allocation);
        }
    }

    /// Upload `pixels` into `image` (transitioning from `old_layout`), leaving it
    /// in `GENERAL`. Batched on the active command buffer (no CPU wait; staging
    /// buffer is deferred until fence retirement).
    pub(crate) fn upload_pixels(
        &self,
        image: impl Into<UploadImage>,
        old_layout: vk::ImageLayout,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<vk::ImageLayout, VulkanError> {
        self.upload_image_bytes(
            image,
            old_layout,
            vk::ImageLayout::GENERAL,
            vk::ImageAspectFlags::COLOR,
            ryujinx_graphics_gal::Format::R8G8B8A8Unorm,
            vk::Format::R8G8B8A8_UNORM,
            width,
            height,
            1,
            0,
            0,
            0,
            pixels,
        )
    }

    /// Allocate `byte_len` bytes of staging memory for a chunk of an upload, as the buffer
    /// with the offset and the pointer to write to. The fourth value owns the buffer if the
    /// chunk does not fit in the staging ring, which never happens if the upload is hoisted.
    ///
    /// The image is back in its old layout if this fails.
    fn alloc_upload_staging(
        &self,
        rec: &mut crate::cb_pool::CommandRecorder,
        transition: &UploadTransition,
        byte_len: usize,
    ) -> Result<UploadStaging, VulkanError> {
        let alloc = |rec: &mut crate::cb_pool::CommandRecorder| {
            #[cfg(test)]
            spend_upload_staging_budget()?;
            // The ring keeps the memory until the current submission retires. The
            // `defer_drop` of the previous chunk may have submitted the last one.
            if transition.hoisted.is_none() {
                rec.ensure_recording(self)?;
            }
            if let Some((buf, off, ptr)) = rec.alloc_staging(self, byte_len, 256)? {
                return Ok((buf, off, ptr, None));
            }
            if transition.hoisted.is_some() {
                return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY.into());
            }
            let (buf, alloc) = self.create_host_buffer(
                byte_len,
                vk::BufferUsageFlags::TRANSFER_SRC,
                self.host_buffer_location(),
            )?;
            let ptr = alloc
                .mapped_ptr()
                .expect("host staging mapped")
                .as_ptr()
                .cast::<u8>();
            Ok((buf, 0, ptr, Some((buf, alloc))))
        };
        alloc(rec).inspect_err(|_| transition.roll_back(self, rec))
    }

    /// Format-agnostic batched upload of `data` into `(level, layer)` of `image`,
    /// leaving it in `final_layout`. Safe for arbitrary color/compressed/depth formats
    /// (zero-pads staging buffer if `data` is shorter than the Vulkan-required
    /// subresource byte size so `vkCmdCopyBufferToImage` never reads OOB).
    ///
    /// Honors `HOST_STRIDE_ALIGNMENT = 4` when `data` uses host-aligned row
    /// strides (as produced by `ryujinx-graphics-texture`), while remaining
    /// compatible with tightly packed callers when `data.len() < aligned_bytes`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn upload_image_bytes(
        &self,
        image: impl Into<UploadImage>,
        old_layout: vk::ImageLayout,
        final_layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        gal_format: ryujinx_graphics_gal::Format,
        vk_format: vk::Format,
        width: u32,
        height: u32,
        depth: u32,
        level: u32,
        layer: u32,
        z_offset: i32,
        data: &[u8],
    ) -> Result<vk::ImageLayout, VulkanError> {
        let depth = depth.max(1);
        if data.is_empty() || width == 0 || height == 0 {
            return Ok(old_layout);
        }
        let image = image.into();
        let range = single_subresource(aspect, level, layer);

        // Combined Depth+Stencil formats must upload DEPTH (4 BPP) and STENCIL
        // (1 BPP) as two distinct `VkBufferImageCopy` regions (Vulkan forbids
        // combining both aspects in one copy, and D32FS8/S8D24/AMD fallback
        // require unpacking).
        let texel_count = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(depth as usize);
        if let Some((depth_plane, stencil_plane)) = crate::format_table::unpack_depth_stencil_planes(
            gal_format,
            vk_format,
            aspect,
            data,
            texel_count,
        ) {
            let depth_len = depth_plane.len();
            let stencil_off = (depth_len + 15) & !15;
            let byte_len = stencil_off + stencil_plane.len();
            let row_texels = width as usize;
            let max_strip_bytes: usize = 4 * 1024 * 1024;
            let strip_rows = if depth == 1 && byte_len > max_strip_bytes {
                let raw = (max_strip_bytes / row_texels.saturating_mul(5).max(1))
                    .clamp(1, height as usize);
                let aligned = if raw >= 16 { raw & !15 } else { raw };
                u32::try_from(aligned.max(1)).unwrap_or(1)
            } else {
                height
            };
            // The planes of every strip are aligned on their own.
            let total_len = byte_len + 16 * (height.div_ceil(strip_rows.max(1)) as usize);
            let mut rec = self.recorder.lock();
            let mut transition = UploadTransition::start(
                self,
                &mut rec,
                &image,
                range,
                (old_layout, final_layout),
                total_len,
            );
            let mut y0 = 0u32;
            while y0 < height {
                let rows = strip_rows.min(height - y0);
                let tex_start = (y0 as usize)
                    .saturating_mul(row_texels)
                    .saturating_mul(depth as usize);
                let tex_cnt = (rows as usize)
                    .saturating_mul(row_texels)
                    .saturating_mul(depth as usize);
                let d_slice = &depth_plane[tex_start * 4..(tex_start + tex_cnt) * 4];
                let s_slice = &stencil_plane[tex_start..tex_start + tex_cnt];
                let s_off = (d_slice.len() + 15) & !15;
                let chunk_bytes = s_off + s_slice.len();
                let (staging, staging_offset, dst_ptr, dedicated_staging) =
                    self.alloc_upload_staging(&mut rec, &transition, chunk_bytes)?;
                // SAFETY: staging covers `chunk_bytes` bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(d_slice.as_ptr(), dst_ptr, d_slice.len());
                    std::ptr::copy_nonoverlapping(
                        s_slice.as_ptr(),
                        dst_ptr.add(s_off),
                        s_slice.len(),
                    );
                }
                if let Some((_, ref alloc)) = dedicated_staging {
                    self.flush_allocation(alloc, 0, chunk_bytes as u64);
                }
                let depth_region = vk::BufferImageCopy::default()
                    .buffer_offset(staging_offset)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::DEPTH)
                            .mip_level(level)
                            .base_array_layer(layer)
                            .layer_count(1),
                    )
                    .image_offset(vk::Offset3D {
                        x: 0,
                        y: i32::try_from(y0).unwrap_or(0),
                        z: z_offset,
                    })
                    .image_extent(vk::Extent3D {
                        width,
                        height: rows,
                        depth,
                    });
                let stencil_region = vk::BufferImageCopy::default()
                    .buffer_offset(staging_offset + s_off as u64)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::STENCIL)
                            .mip_level(level)
                            .base_array_layer(layer)
                            .layer_count(1),
                    )
                    .image_offset(vk::Offset3D {
                        x: 0,
                        y: i32::try_from(y0).unwrap_or(0),
                        z: z_offset,
                    })
                    .image_extent(vk::Extent3D {
                        width,
                        height: rows,
                        depth,
                    });
                transition.copy(self, &mut rec, staging, &[depth_region, stencil_region])?;
                if let Some((buf, alloc)) = dedicated_staging {
                    rec.defer_drop(
                        self,
                        crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                        chunk_bytes as u64,
                    );
                }
                y0 += rows;
            }
            transition.finish(self, &mut rec)?;
            drop(rec);
            return Ok(final_layout);
        }

        let (bw, bh, bpb) = crate::format_table::vk_format_block_info(vk_format);
        let blocks_x = width.div_ceil(bw) as usize;
        let blocks_y = height.div_ceil(bh) as usize;
        let tight_row = blocks_x * (bpb as usize);
        let aligned_row = crate::format_table::vk_format_aligned_row_stride(vk_format, width);
        let tight_bytes = tight_row * blocks_y * (depth as usize);
        let aligned_bytes = aligned_row * blocks_y * (depth as usize);
        let use_aligned = aligned_row != tight_row && data.len() >= aligned_bytes;

        let (buffer_row_length, byte_len, repack_rows) = if use_aligned {
            if aligned_row % (bpb as usize) == 0 {
                let row_texels =
                    u32::try_from((aligned_row / (bpb as usize)) * (bw as usize)).unwrap_or(0);
                (row_texels, data.len().max(aligned_bytes), false)
            } else {
                (0, tight_bytes, true)
            }
        } else {
            (0, data.len().max(tight_bytes), false)
        };

        let copy_aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspect
        };

        let mut rec = self.recorder.lock();
        let mut transition = UploadTransition::start(
            self,
            &mut rec,
            &image,
            range,
            (old_layout, final_layout),
            byte_len,
        );

        // Stream `> 8 MiB` color/compressed uploads in `4 MiB` block-row-aligned
        // strips through `StagingRing` (mirroring the depth-stencil strip loop)
        // to avoid dedicated staging buffer allocation churn and peak RAM spikes.
        let strip_upload_threshold: usize = 8 * 1024 * 1024;
        let max_strip_bytes: usize = 4 * 1024 * 1024;
        let dst_row_stride = if use_aligned && !repack_rows {
            aligned_row
        } else {
            tight_row
        };
        let src_row_stride = if use_aligned { aligned_row } else { tight_row };

        if byte_len > strip_upload_threshold && dst_row_stride > 0 && blocks_y > 0 {
            let slice_dst_bytes = blocks_y.saturating_mul(dst_row_stride);
            let slice_src_bytes = blocks_y.saturating_mul(src_row_stride);

            if depth > 1 && slice_dst_bytes <= max_strip_bytes {
                let z_step = u32::try_from(
                    (max_strip_bytes / slice_dst_bytes.max(1)).clamp(1, depth as usize),
                )
                .unwrap_or(1);
                let mut z0 = 0u32;
                while z0 < depth {
                    let z_cnt = z_step.min(depth - z0);
                    let chunk_bytes = (z_cnt as usize).saturating_mul(slice_dst_bytes);
                    let (staging, staging_offset, dst_ptr, dedicated_staging) =
                        self.alloc_upload_staging(&mut rec, &transition, chunk_bytes)?;
                    // SAFETY: staging covers `chunk_bytes` bytes; non-overlapping.
                    unsafe {
                        if repack_rows {
                            let start_row = (z0 as usize).saturating_mul(blocks_y);
                            let total_rows = (z_cnt as usize).saturating_mul(blocks_y);
                            for r in 0..total_rows {
                                let src_off = (start_row + r).saturating_mul(aligned_row);
                                let dst_off = r.saturating_mul(tight_row);
                                let avail = data.len().saturating_sub(src_off).min(tight_row);
                                if avail > 0 {
                                    std::ptr::copy_nonoverlapping(
                                        data.as_ptr().add(src_off),
                                        dst_ptr.add(dst_off),
                                        avail,
                                    );
                                }
                                if tight_row > avail {
                                    std::ptr::write_bytes(
                                        dst_ptr.add(dst_off + avail),
                                        0,
                                        tight_row - avail,
                                    );
                                }
                            }
                        } else {
                            let src_off = (z0 as usize).saturating_mul(slice_src_bytes);
                            let avail = data.len().saturating_sub(src_off).min(chunk_bytes);
                            if avail > 0 {
                                std::ptr::copy_nonoverlapping(
                                    data.as_ptr().add(src_off),
                                    dst_ptr,
                                    avail,
                                );
                            }
                            if chunk_bytes > avail {
                                std::ptr::write_bytes(dst_ptr.add(avail), 0, chunk_bytes - avail);
                            }
                        }
                    }
                    if let Some((_, ref alloc)) = dedicated_staging {
                        self.flush_allocation(alloc, 0, chunk_bytes as u64);
                    }
                    let region = [vk::BufferImageCopy::default()
                        .buffer_offset(staging_offset)
                        .buffer_row_length(buffer_row_length)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(copy_aspect)
                                .mip_level(level)
                                .base_array_layer(layer)
                                .layer_count(1),
                        )
                        .image_offset(vk::Offset3D {
                            x: 0,
                            y: 0,
                            z: z_offset.saturating_add(i32::try_from(z0).unwrap_or(0)),
                        })
                        .image_extent(vk::Extent3D {
                            width,
                            height,
                            depth: z_cnt,
                        })];
                    transition.copy(self, &mut rec, staging, &region)?;
                    if let Some((buf, alloc)) = dedicated_staging {
                        rec.defer_drop(
                            self,
                            crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                            chunk_bytes as u64,
                        );
                    }
                    z0 += z_cnt;
                }
            } else {
                let strip_block_rows = (max_strip_bytes / dst_row_stride).clamp(1, blocks_y);
                for z in 0..depth {
                    let slice_src_base = (z as usize).saturating_mul(slice_src_bytes);
                    let mut by = 0usize;
                    while by < blocks_y {
                        let b_rows = strip_block_rows.min(blocks_y - by);
                        let y0 = u32::try_from(by.saturating_mul(bh as usize)).unwrap_or(0);
                        let rows = u32::try_from(b_rows.saturating_mul(bh as usize))
                            .unwrap_or_else(|_| height.saturating_sub(y0))
                            .min(height.saturating_sub(y0))
                            .max(1);
                        let chunk_bytes = b_rows.saturating_mul(dst_row_stride);
                        let (staging, staging_offset, dst_ptr, dedicated_staging) =
                            self.alloc_upload_staging(&mut rec, &transition, chunk_bytes)?;
                        // SAFETY: staging covers `chunk_bytes` bytes; non-overlapping.
                        unsafe {
                            if repack_rows {
                                for r in 0..b_rows {
                                    let src_off = slice_src_base
                                        .saturating_add((by + r).saturating_mul(aligned_row));
                                    let dst_off = r.saturating_mul(tight_row);
                                    let avail = data.len().saturating_sub(src_off).min(tight_row);
                                    if avail > 0 {
                                        std::ptr::copy_nonoverlapping(
                                            data.as_ptr().add(src_off),
                                            dst_ptr.add(dst_off),
                                            avail,
                                        );
                                    }
                                    if tight_row > avail {
                                        std::ptr::write_bytes(
                                            dst_ptr.add(dst_off + avail),
                                            0,
                                            tight_row - avail,
                                        );
                                    }
                                }
                            } else {
                                let src_off = slice_src_base
                                    .saturating_add(by.saturating_mul(src_row_stride));
                                let avail = data.len().saturating_sub(src_off).min(chunk_bytes);
                                if avail > 0 {
                                    std::ptr::copy_nonoverlapping(
                                        data.as_ptr().add(src_off),
                                        dst_ptr,
                                        avail,
                                    );
                                }
                                if chunk_bytes > avail {
                                    std::ptr::write_bytes(
                                        dst_ptr.add(avail),
                                        0,
                                        chunk_bytes - avail,
                                    );
                                }
                            }
                        }
                        if let Some((_, ref alloc)) = dedicated_staging {
                            self.flush_allocation(alloc, 0, chunk_bytes as u64);
                        }
                        let region = [vk::BufferImageCopy::default()
                            .buffer_offset(staging_offset)
                            .buffer_row_length(buffer_row_length)
                            .image_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(copy_aspect)
                                    .mip_level(level)
                                    .base_array_layer(layer)
                                    .layer_count(1),
                            )
                            .image_offset(vk::Offset3D {
                                x: 0,
                                y: i32::try_from(y0).unwrap_or(0),
                                z: z_offset.saturating_add(i32::try_from(z).unwrap_or(0)),
                            })
                            .image_extent(vk::Extent3D {
                                width,
                                height: rows,
                                depth: 1,
                            })];
                        transition.copy(self, &mut rec, staging, &region)?;
                        if let Some((buf, alloc)) = dedicated_staging {
                            rec.defer_drop(
                                self,
                                crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                                chunk_bytes as u64,
                            );
                        }
                        by += b_rows;
                    }
                }
            }

            transition.finish(self, &mut rec)?;
            drop(rec);
            return Ok(final_layout);
        }

        // Fast path: sub-allocate from the persistently-mapped staging ring
        // (zero `vkCreateBuffer` / allocator / `vkDestroyBuffer` churn).
        let (staging, staging_offset, dst_ptr, dedicated_staging) =
            self.alloc_upload_staging(&mut rec, &transition, byte_len)?;

        // SAFETY: mapped region covers `byte_len`; not aliased.
        unsafe {
            if repack_rows {
                let total_rows = blocks_y * (depth as usize);
                for r in 0..total_rows {
                    let src_off = r * aligned_row;
                    let dst_off = r * tight_row;
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().add(src_off),
                        dst_ptr.add(dst_off),
                        tight_row,
                    );
                }
            } else {
                let copy_len = data.len().min(byte_len);
                std::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr, copy_len);
                if byte_len > copy_len {
                    std::ptr::write_bytes(dst_ptr.add(copy_len), 0, byte_len - copy_len);
                }
            }
        }
        if let Some((_, ref alloc)) = dedicated_staging {
            self.flush_allocation(alloc, 0, byte_len as u64);
        }

        let region = [vk::BufferImageCopy::default()
            .buffer_offset(staging_offset)
            .buffer_row_length(buffer_row_length)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(copy_aspect)
                    .mip_level(level)
                    .base_array_layer(layer)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D {
                x: 0,
                y: 0,
                z: z_offset,
            })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth,
            })];
        transition.copy(self, &mut rec, staging, &region)?;
        if let Some((buf, alloc)) = dedicated_staging {
            rec.defer_drop(
                self,
                crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                byte_len as u64,
            );
        }
        transition.finish(self, &mut rec)?;
        drop(rec);
        Ok(final_layout)
    }

    /// Transition `range` of `image` from `UNDEFINED` to `new_layout` ahead of the active
    /// command buffer, if that keeps a render pass open. Returns whether it did.
    pub(crate) fn try_hoist_initialization(
        &self,
        image: &UploadImage,
        range: vk::ImageSubresourceRange,
        new_layout: vk::ImageLayout,
    ) -> bool {
        let old_layout = vk::ImageLayout::UNDEFINED;
        let aspect = range.aspect_mask;
        let mut rec = self.recorder.lock();
        let Some(hoisted) = rec.try_hoist_image_upload(self, image, aspect, old_layout, 0) else {
            return false;
        };
        #[cfg(test)]
        note_barrier(old_layout, new_layout);
        let (src_stages, src_access) = hoisted.follows;
        let (dst_stages, dst_access) = next_image_use(new_layout, aspect);
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image.image)
            .subresource_range(range);
        rec.push_hoisted_barrier(hoisted, &barrier, (src_stages, dst_stages));
        rec.bump_layout_transition_gen();
        true
    }

    /// Upload multiple `(level, layer, z_offset, width, height, depth, data)`
    /// subresources into `image` with ONE leading `old_layout -> TRANSFER_DST_OPTIMAL`
    /// barrier, chunked staging copies (honoring 4-byte `HOST_STRIDE_ALIGNMENT`),
    /// and ONE trailing `TRANSFER_DST_OPTIMAL -> final_layout` barrier.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::type_complexity
    )]
    pub(crate) fn upload_image_subresources_batch(
        &self,
        image: impl Into<UploadImage>,
        old_layout: vk::ImageLayout,
        final_layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        vk_format: vk::Format,
        base_level: u32,
        level_count: u32,
        base_layer: u32,
        layer_count: u32,
        slices: &[(u32, u32, i32, u32, u32, u32, &[u8])],
    ) -> Result<vk::ImageLayout, VulkanError> {
        const MAX_CHUNK_BYTES: usize = 8 * 1024 * 1024;
        if slices.is_empty() {
            return Ok(old_layout);
        }
        let image = image.into();
        let (bw, bh, bpb) = crate::format_table::vk_format_block_info(vk_format);
        let copy_aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspect
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(base_level)
            .level_count(level_count.max(1))
            .base_array_layer(base_layer)
            .layer_count(layer_count.max(1));

        let compute_slice_layout = |w: u32, h: u32, d: u32, data_len: usize| {
            let blocks_x = w.div_ceil(bw) as usize;
            let blocks_y = h.div_ceil(bh) as usize;
            let tight_row = blocks_x * (bpb as usize);
            let aligned_row = crate::format_table::vk_format_aligned_row_stride(vk_format, w);
            let tight_bytes = tight_row * blocks_y * (d as usize);
            let aligned_bytes = aligned_row * blocks_y * (d as usize);
            let use_aligned = aligned_row != tight_row && data_len >= aligned_bytes;
            let (buffer_row_length, byte_len, repack_rows) = if use_aligned {
                if aligned_row % (bpb as usize) == 0 {
                    let row_texels =
                        u32::try_from((aligned_row / (bpb as usize)) * (bw as usize)).unwrap_or(0);
                    (row_texels, data_len.max(aligned_bytes), false)
                } else {
                    (0, tight_bytes, true)
                }
            } else {
                (0, data_len.max(tight_bytes), false)
            };
            (
                buffer_row_length,
                byte_len,
                repack_rows,
                aligned_row,
                tight_row,
                blocks_y,
            )
        };

        let total_len = slices
            .iter()
            .map(|&(_, _, _, w, h, d, data)| {
                let (_, byte_len, _, _, _, _) = compute_slice_layout(w, h, d, data.len());
                byte_len.next_multiple_of(16)
            })
            .sum();

        let mut rec = self.recorder.lock();
        let mut transition = UploadTransition::start(
            self,
            &mut rec,
            &image,
            range,
            (old_layout, final_layout),
            total_len,
        );

        let mut idx = 0usize;
        while idx < slices.len() {
            let mut chunk_bytes = 0usize;
            let mut end = idx;
            while end < slices.len() {
                let (_, _, _, w, h, d, data) = slices[end];
                let (_, byte_len, _, _, _, _) = compute_slice_layout(w, h, d, data.len());
                let sz = (byte_len + 15) & !15;
                if end > idx && chunk_bytes + sz > MAX_CHUNK_BYTES {
                    break;
                }
                chunk_bytes += sz;
                end += 1;
            }
            if chunk_bytes == 0 {
                idx = end;
                continue;
            }

            let (staging, staging_offset, dst_ptr, dedicated_staging) =
                self.alloc_upload_staging(&mut rec, &transition, chunk_bytes)?;

            let mut copies: Vec<vk::BufferImageCopy> = Vec::with_capacity(end - idx);
            let mut cursor = 0usize;
            for &(level, layer, z_offset, w, h, d, data) in &slices[idx..end] {
                let (buffer_row_length, byte_len, repack_rows, aligned_row, tight_row, blocks_y) =
                    compute_slice_layout(w, h, d, data.len());
                if byte_len == 0 || w == 0 || h == 0 || d == 0 {
                    continue;
                }
                let aligned_len = (byte_len + 15) & !15;
                // SAFETY: mapped region covers `chunk_bytes`; slices do not overlap.
                unsafe {
                    let slice_dst = dst_ptr.add(cursor);
                    if repack_rows {
                        let total_rows = blocks_y * (d as usize);
                        for r in 0..total_rows {
                            let src_off = r * aligned_row;
                            let dst_off = r * tight_row;
                            std::ptr::copy_nonoverlapping(
                                data.as_ptr().add(src_off),
                                slice_dst.add(dst_off),
                                tight_row,
                            );
                        }
                    } else {
                        let copy_len = data.len().min(byte_len);
                        if copy_len > 0 {
                            std::ptr::copy_nonoverlapping(data.as_ptr(), slice_dst, copy_len);
                        }
                        if byte_len > copy_len {
                            std::ptr::write_bytes(slice_dst.add(copy_len), 0, byte_len - copy_len);
                        }
                    }
                }
                copies.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(staging_offset + cursor as u64)
                        .buffer_row_length(buffer_row_length)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(copy_aspect)
                                .mip_level(level)
                                .base_array_layer(layer)
                                .layer_count(1),
                        )
                        .image_offset(vk::Offset3D {
                            x: 0,
                            y: 0,
                            z: z_offset,
                        })
                        .image_extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: d,
                        }),
                );
                cursor += aligned_len;
            }
            if let Some((_, ref alloc)) = dedicated_staging {
                self.flush_allocation(alloc, 0, chunk_bytes as u64);
            }
            if !copies.is_empty() {
                transition.copy(self, &mut rec, staging, &copies)?;
            }
            if let Some((buf, alloc)) = dedicated_staging {
                rec.defer_drop(
                    self,
                    crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                    chunk_bytes as u64,
                );
            }
            idx = end;
        }

        transition.finish(self, &mut rec)?;
        drop(rec);
        Ok(final_layout)
    }

    /// Upload `pixels` into the `width`x`height` sub-region at `(x, y)` of
    /// `(level, layer)` of `image` (currently `old_layout`), leaving it in
    /// `final_layout`. Uses `vk_format` to size and zero-pad the staging buffer.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if the upload fails.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn upload_pixels_region(
        &self,
        image: impl Into<UploadImage>,
        old_layout: vk::ImageLayout,
        final_layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        gal_format: ryujinx_graphics_gal::Format,
        vk_format: vk::Format,
        level: u32,
        layer: u32,
        offset: (i32, i32, i32),
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<vk::ImageLayout, VulkanError> {
        let min_bytes = crate::format_table::vk_format_image_byte_size(vk_format, width, height);
        if pixels.is_empty() || min_bytes == 0 || width == 0 || height == 0 {
            return Ok(old_layout);
        }
        let image = image.into();
        let range = single_subresource(aspect, level, layer);
        let texel_count = (width as usize).saturating_mul(height as usize);
        if let Some((depth_plane, stencil_plane)) = crate::format_table::unpack_depth_stencil_planes(
            gal_format,
            vk_format,
            aspect,
            pixels,
            texel_count,
        ) {
            let depth_len = depth_plane.len();
            let stencil_off = (depth_len + 15) & !15;
            let byte_len = stencil_off + stencil_plane.len();
            let mut rec = self.recorder.lock();
            let mut transition = UploadTransition::start(
                self,
                &mut rec,
                &image,
                range,
                (old_layout, final_layout),
                byte_len,
            );
            let (staging, staging_offset, dst_ptr, dedicated_staging) =
                self.alloc_upload_staging(&mut rec, &transition, byte_len)?;
            // SAFETY: staging covers `byte_len` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(depth_plane.as_ptr(), dst_ptr, depth_len);
                std::ptr::copy_nonoverlapping(
                    stencil_plane.as_ptr(),
                    dst_ptr.add(stencil_off),
                    stencil_plane.len(),
                );
            }
            if let Some((_, ref alloc)) = dedicated_staging {
                self.flush_allocation(alloc, 0, byte_len as u64);
            }
            let regions = [
                vk::BufferImageCopy::default()
                    .buffer_offset(staging_offset)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::DEPTH)
                            .mip_level(level)
                            .base_array_layer(layer)
                            .layer_count(1),
                    )
                    .image_offset(vk::Offset3D {
                        x: offset.0,
                        y: offset.1,
                        z: offset.2,
                    })
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    }),
                vk::BufferImageCopy::default()
                    .buffer_offset(staging_offset + stencil_off as u64)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::STENCIL)
                            .mip_level(level)
                            .base_array_layer(layer)
                            .layer_count(1),
                    )
                    .image_offset(vk::Offset3D {
                        x: offset.0,
                        y: offset.1,
                        z: offset.2,
                    })
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    }),
            ];
            transition.copy(self, &mut rec, staging, &regions)?;
            if let Some((buf, alloc)) = dedicated_staging {
                rec.defer_drop(
                    self,
                    crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                    byte_len as u64,
                );
            }
            transition.finish(self, &mut rec)?;
            drop(rec);
            return Ok(final_layout);
        }
        let byte_len = pixels.len().max(min_bytes);
        let copy_aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspect
        };
        let mut rec = self.recorder.lock();
        let mut transition = UploadTransition::start(
            self,
            &mut rec,
            &image,
            range,
            (old_layout, final_layout),
            byte_len,
        );
        let (staging, staging_offset, dst_ptr, dedicated_staging) =
            self.alloc_upload_staging(&mut rec, &transition, byte_len)?;

        // SAFETY: mapped region covers `byte_len` >= `pixels.len()`; not aliased.
        unsafe {
            std::ptr::copy_nonoverlapping(pixels.as_ptr(), dst_ptr, pixels.len());
            if byte_len > pixels.len() {
                std::ptr::write_bytes(dst_ptr.add(pixels.len()), 0, byte_len - pixels.len());
            }
        }
        if let Some((_, ref alloc)) = dedicated_staging {
            self.flush_allocation(alloc, 0, byte_len as u64);
        }

        let region = [vk::BufferImageCopy::default()
            .buffer_offset(staging_offset)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(copy_aspect)
                    .mip_level(level)
                    .base_array_layer(layer)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D {
                x: offset.0,
                y: offset.1,
                z: offset.2,
            })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })];
        transition.copy(self, &mut rec, staging, &region)?;
        if let Some((buf, alloc)) = dedicated_staging {
            rec.defer_drop(
                self,
                crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                byte_len as u64,
            );
        }
        transition.finish(self, &mut rec)?;
        drop(rec);
        Ok(final_layout)
    }

    /// Upload a batch of `(level, layer, x, y, z, width, height, pixels)` regions
    /// into `image` with a single leading `old_layout -> TRANSFER_DST_OPTIMAL`
    /// barrier and a single trailing `TRANSFER_DST_OPTIMAL -> final_layout` barrier,
    /// packing up to 16 MiB of tile data per staging buffer & `vkCmdCopyBufferToImage`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn upload_pixels_regions_batch(
        &self,
        image: impl Into<UploadImage>,
        old_layout: vk::ImageLayout,
        final_layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        vk_format: vk::Format,
        levels: u32,
        layers: u32,
        regions: &[(u32, u32, i32, i32, i32, u32, u32, &[u8])],
    ) -> Result<vk::ImageLayout, VulkanError> {
        const MAX_CHUNK_BYTES: usize = 8 * 1024 * 1024;
        if regions.is_empty() {
            return Ok(old_layout);
        }
        let image = image.into();
        let copy_aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspect
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(0)
            .level_count(levels.max(1))
            .base_array_layer(0)
            .layer_count(layers.max(1));
        let total_len = regions
            .iter()
            .map(|&(_, _, _, _, _, w, h, pixels)| {
                let min_b = crate::format_table::vk_format_image_byte_size(vk_format, w, h);
                pixels.len().max(min_b).next_multiple_of(16)
            })
            .sum();

        let mut rec = self.recorder.lock();
        let mut transition = UploadTransition::start(
            self,
            &mut rec,
            &image,
            range,
            (old_layout, final_layout),
            total_len,
        );

        let mut idx = 0usize;
        while idx < regions.len() {
            let mut chunk_bytes = 0usize;
            let mut end = idx;
            while end < regions.len() {
                let (_, _, _, _, _, w, h, pixels) = regions[end];
                let min_b = crate::format_table::vk_format_image_byte_size(vk_format, w, h);
                let sz = (pixels.len().max(min_b) + 15) & !15;
                if end > idx && chunk_bytes + sz > MAX_CHUNK_BYTES {
                    break;
                }
                chunk_bytes += sz;
                end += 1;
            }
            if chunk_bytes == 0 {
                idx = end;
                continue;
            }

            let (staging, staging_offset, dst_ptr, dedicated_staging) =
                self.alloc_upload_staging(&mut rec, &transition, chunk_bytes)?;

            let mut copies: Vec<vk::BufferImageCopy> = Vec::with_capacity(end - idx);
            let mut cursor = 0usize;
            for &(level, layer, x, y, z, w, h, pixels) in &regions[idx..end] {
                let min_b = crate::format_table::vk_format_image_byte_size(vk_format, w, h);
                let raw_len = pixels.len().max(min_b);
                if raw_len == 0 || w == 0 || h == 0 {
                    continue;
                }
                let aligned_len = (raw_len + 15) & !15;
                // SAFETY: mapped region covers `chunk_bytes`; slices do not overlap.
                unsafe {
                    if !pixels.is_empty() {
                        std::ptr::copy_nonoverlapping(
                            pixels.as_ptr(),
                            dst_ptr.add(cursor),
                            pixels.len(),
                        );
                    }
                    if raw_len > pixels.len() {
                        std::ptr::write_bytes(
                            dst_ptr.add(cursor + pixels.len()),
                            0,
                            raw_len - pixels.len(),
                        );
                    }
                }
                copies.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(staging_offset + cursor as u64)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(copy_aspect)
                                .mip_level(level)
                                .base_array_layer(layer)
                                .layer_count(1),
                        )
                        .image_offset(vk::Offset3D { x, y, z })
                        .image_extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: 1,
                        }),
                );
                cursor += aligned_len;
            }
            if let Some((_, ref alloc)) = dedicated_staging {
                self.flush_allocation(alloc, 0, chunk_bytes as u64);
            }
            if !copies.is_empty() {
                transition.copy(self, &mut rec, staging, &copies)?;
            }
            if let Some((buf, alloc)) = dedicated_staging {
                rec.defer_drop(
                    self,
                    crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                    chunk_bytes as u64,
                );
            }
            idx = end;
        }

        transition.finish(self, &mut rec)?;
        drop(rec);
        Ok(final_layout)
    }

    /// Copy `(level, layer)` (`width`x`height`) of `image` (currently `src_layout`)
    /// into the `copy_bytes` bytes of `buffer` at `buffer_offset`, leaving the image in
    /// `final_layout`. Batched on the active command buffer (no CPU stall).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if command recording fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_image_to_buffer(
        &self,
        image: vk::Image,
        src_layout: vk::ImageLayout,
        final_layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        level: u32,
        layer: u32,
        z_offset: i32,
        buffer: vk::Buffer,
        buffer_offset: u64,
        copy_bytes: u64,
        buffer_row_length: u32,
        width: u32,
        height: u32,
    ) -> Result<vk::ImageLayout, VulkanError> {
        let device = &self.device;
        let copy_aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspect
        };
        let region = [vk::BufferImageCopy::default()
            .buffer_offset(buffer_offset)
            .buffer_row_length(buffer_row_length)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(copy_aspect)
                    .mip_level(level)
                    .base_array_layer(layer)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D {
                x: 0,
                y: 0,
                z: z_offset,
            })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })];
        self.record_batched_with_buffers(|cmd| {
            let to_src = Self::subresource_barrier(
                image,
                aspect,
                level,
                layer,
                src_layout,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            let (to_final, final_stages) = final_barrier(
                image,
                single_subresource(aspect, level, layer),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                final_layout,
            );
            let buf_barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::MEMORY_READ
                        | vk::AccessFlags::MEMORY_WRITE
                        | vk::AccessFlags::HOST_READ,
                )
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(buffer)
                .offset(buffer_offset)
                .size(copy_bytes);
            let dst_stages = final_stages
                | crate::buffer::buffer_pipeline_stages(self)
                | vk::PipelineStageFlags::HOST;
            // SAFETY: `cmd` is recording outside a render pass.
            unsafe {
                self.checkpoint(cmd, CheckpointKind::Copy, 0);
                cmd_barrier(device, cmd, &to_src);
                device.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &region,
                );
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    dst_stages,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[buf_barrier],
                    &[to_final],
                );
            }
        })?;
        Ok(final_layout)
    }

    /// Download raw host-aligned bytes (`HOST_STRIDE_ALIGNMENT = 4`) of a
    /// `(base_level..base_level+levels)` x `(base_layer..base_layer+layers)`
    /// range of `image` back to host memory, leaving the subresources in
    /// `final_layout`. Submits the active batched commands together with the copy, and
    /// waits for that submission only.
    ///
    /// Matches `ryujinx-graphics-texture`'s linear layout: mip levels outer
    /// (`0..levels`), array layers inner (`0..layers`), depth slices inner,
    /// with each row padded to `HOST_STRIDE_ALIGNMENT` (4 bytes).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn download_image_subresources(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        final_layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        gal_format: ryujinx_graphics_gal::Format,
        vk_format: vk::Format,
        width: u32,
        height: u32,
        depth: u32,
        base_level: u32,
        levels: u32,
        base_layer: u32,
        layers: u32,
        z_offset: i32,
    ) -> Result<(Vec<u8>, vk::ImageLayout), VulkanError> {
        let levels = levels.max(1);
        let layers = layers.max(1);
        let depth = depth.max(1);
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(base_level)
            .level_count(levels)
            .base_array_layer(base_layer)
            .layer_count(layers);

        // Combined Depth+Stencil download: copy DEPTH (4 BPP) and STENCIL
        // (1 BPP) planes separately and repack into guest format layout.
        if aspect.contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
            && matches!(
                gal_format,
                ryujinx_graphics_gal::Format::D32FloatS8Uint
                    | ryujinx_graphics_gal::Format::S8UintD24Unorm
                    | ryujinx_graphics_gal::Format::D24UnormS8Uint
            )
        {
            let mut slice_texels = Vec::with_capacity((levels as usize) * (layers as usize));
            let mut total_texels = 0usize;
            for lvl in 0..levels {
                let w = (width >> lvl).max(1);
                let h = (height >> lvl).max(1);
                let d = (depth >> lvl).max(1);
                let count = (w as usize)
                    .saturating_mul(h as usize)
                    .saturating_mul(d as usize);
                for lyr in 0..layers {
                    slice_texels.push((lvl, lyr, w, h, d, count));
                    total_texels = total_texels.saturating_add(count);
                }
            }
            if total_texels == 0 {
                return Ok((Vec::new(), old_layout));
            }
            let depth_total_bytes = total_texels * 4;
            let stencil_base_off = (depth_total_bytes + 15) & !15;
            let total_bytes = stencil_base_off + total_texels;
            let mut regions = Vec::with_capacity(slice_texels.len() * 2);
            let mut d_off = 0usize;
            let mut s_off = stencil_base_off;
            for &(lvl, lyr, w, h, d, count) in &slice_texels {
                regions.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(d_off as u64)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::DEPTH)
                                .mip_level(base_level + lvl)
                                .base_array_layer(base_layer + lyr)
                                .layer_count(1),
                        )
                        .image_offset(vk::Offset3D {
                            x: 0,
                            y: 0,
                            z: z_offset,
                        })
                        .image_extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: d,
                        }),
                );
                regions.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(s_off as u64)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::STENCIL)
                                .mip_level(base_level + lvl)
                                .base_array_layer(base_layer + lyr)
                                .layer_count(1),
                        )
                        .image_offset(vk::Offset3D {
                            x: 0,
                            y: 0,
                            z: z_offset,
                        })
                        .image_extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: d,
                        }),
                );
                d_off += count * 4;
                s_off += count;
            }
            let data = self.read_image_regions(
                image,
                old_layout,
                final_layout,
                range,
                &regions,
                total_bytes,
                |raw| {
                    crate::format_table::pack_depth_stencil_planes(
                        gal_format,
                        vk_format,
                        &raw[..depth_total_bytes],
                        &raw[stencil_base_off..stencil_base_off + total_texels],
                        total_texels,
                    )
                },
            )?;
            return Ok((data, final_layout));
        }

        let (bw, bh, bpb) = crate::format_table::vk_format_block_info(vk_format);
        let copy_aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspect
        };

        let mut regions = Vec::with_capacity((levels as usize) * (layers as usize));
        let mut total_bytes = 0usize;
        let mut needs_cpu_pad = false;

        for lvl in 0..levels {
            let w = (width >> lvl).max(1);
            let h = (height >> lvl).max(1);
            let d = (depth >> lvl).max(1);
            let blocks_x = w.div_ceil(bw) as usize;
            let blocks_y = h.div_ceil(bh) as usize;
            let tight_row = blocks_x * (bpb as usize);
            let aligned_row = crate::format_table::vk_format_aligned_row_stride(vk_format, w);
            let slice_bytes = if aligned_row == tight_row {
                tight_row * blocks_y * (d as usize)
            } else if aligned_row % (bpb as usize) == 0 {
                aligned_row * blocks_y * (d as usize)
            } else {
                needs_cpu_pad = true;
                tight_row * blocks_y * (d as usize)
            };
            let row_texels = if aligned_row != tight_row && aligned_row % (bpb as usize) == 0 {
                u32::try_from((aligned_row / (bpb as usize)) * (bw as usize)).unwrap_or(0)
            } else {
                0
            };
            for lyr in 0..layers {
                regions.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(total_bytes as u64)
                        .buffer_row_length(row_texels)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(copy_aspect)
                                .mip_level(base_level + lvl)
                                .base_array_layer(base_layer + lyr)
                                .layer_count(1),
                        )
                        .image_offset(vk::Offset3D {
                            x: 0,
                            y: 0,
                            z: z_offset,
                        })
                        .image_extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: d,
                        }),
                );
                total_bytes += slice_bytes;
            }
        }

        if total_bytes == 0 {
            return Ok((Vec::new(), old_layout));
        }

        let read = |raw: &[u8]| {
            if !needs_cpu_pad {
                return raw.to_vec();
            }
            let mut padded = Vec::new();
            let mut src_off = 0usize;
            for lvl in 0..levels {
                let w = (width >> lvl).max(1);
                let h = (height >> lvl).max(1);
                let d = (depth >> lvl).max(1);
                let blocks_x = w.div_ceil(bw) as usize;
                let blocks_y = h.div_ceil(bh) as usize;
                let tight_row = blocks_x * (bpb as usize);
                let aligned_row = crate::format_table::vk_format_aligned_row_stride(vk_format, w);
                let row_gap = aligned_row - tight_row;
                for _ in 0..layers {
                    for _ in 0..(blocks_y * (d as usize)) {
                        padded.extend_from_slice(&raw[src_off..src_off + tight_row]);
                        padded.resize(padded.len() + row_gap, 0);
                        src_off += tight_row;
                    }
                }
            }
            padded
        };
        let data = self.read_image_regions(
            image,
            old_layout,
            final_layout,
            range,
            &regions,
            total_bytes,
            read,
        )?;
        Ok((data, final_layout))
    }

    /// Copy `regions` of `image`, which lie in `range`, to the CPU, and pass their
    /// `total_bytes` bytes to `read`. Leaves `range` in `final_layout`.
    ///
    /// Waits only for the submission with the copy, and without the recorder lock, so
    /// other threads can keep recording.
    #[allow(clippy::too_many_arguments)]
    fn read_image_regions<T>(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        final_layout: vk::ImageLayout,
        range: vk::ImageSubresourceRange,
        regions: &[vk::BufferImageCopy],
        total_bytes: usize,
        read: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, VulkanError> {
        let mut guard = self.image_readback_staging.lock();
        if guard.as_ref().is_none_or(|(_, _, cap)| *cap < total_bytes) {
            if let Some((buf, alloc, _)) = guard.take() {
                self.destroy_buffer_alloc(buf, alloc);
            }
            let cap = total_bytes.max(65_536);
            let (buf, alloc) = self.create_host_buffer(
                cap,
                vk::BufferUsageFlags::TRANSFER_DST,
                gpu_allocator::MemoryLocation::GpuToCpu,
            )?;
            *guard = Some((buf, alloc, cap));
        }
        let (staging, alloc, cap) = guard.as_ref().expect("allocated above");
        let is_oversized = *cap > MAX_RETAINED_READBACK_BYTES;
        let result = self
            .copy_image_regions_and_wait(
                image,
                old_layout,
                final_layout,
                range,
                regions,
                *staging,
                total_bytes as u64,
            )
            .and_then(|()| {
                self.invalidate_allocation(alloc, 0, total_bytes as u64);
                let ptr = alloc
                    .mapped_ptr()
                    .ok_or(VulkanError::Vk(vk::Result::ERROR_MEMORY_MAP_FAILED))?;
                // SAFETY: the copy completed and the mapping covers `total_bytes`.
                let raw =
                    unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), total_bytes) };
                Ok(read(raw))
            });
        if is_oversized || result.is_err() {
            if let Some((buf, alloc, cap)) = guard.take() {
                if result.is_ok() {
                    self.destroy_buffer_alloc(buf, alloc);
                } else {
                    // The copy may still be pending.
                    self.defer_drop(
                        crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                        cap as u64,
                    );
                }
            }
        }
        result
    }

    /// Record a copy of `regions` of `image`, which lie in `range`, into the first
    /// `total_bytes` bytes of `staging`, submit it, and wait for that submission.
    #[allow(clippy::too_many_arguments)]
    fn copy_image_regions_and_wait(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        final_layout: vk::ImageLayout,
        range: vk::ImageSubresourceRange,
        regions: &[vk::BufferImageCopy],
        staging: vk::Buffer,
        total_bytes: u64,
    ) -> Result<(), VulkanError> {
        let device = &self.device;
        let to_src = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .old_layout(old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);
        let (to_final, final_stages) = final_barrier(
            image,
            range,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            final_layout,
        );
        let to_host = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(staging)
            .offset(0)
            .size(total_bytes);

        let mut rec = self.recorder.lock();
        rec.end_render_pass_flush(self, crate::cb_pool::FlushRpCause::ImageDownload);
        let (_, cmd) = rec.ensure_recording(self)?;
        // SAFETY: `cmd` is recording outside a render pass, and the caller keeps
        // `staging` until the submission retires.
        unsafe {
            self.checkpoint(cmd, CheckpointKind::ImageOps, 0);
            cmd_barrier(device, cmd, &to_src);
            device.cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                staging,
                regions,
            );
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                final_stages | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &[to_host],
                &[to_final],
            );
        }
        let sub_id = rec
            .flush(self)?
            .ok_or(VulkanError::Vk(vk::Result::ERROR_UNKNOWN))?;
        if self.timeline_sem == vk::Semaphore::null() {
            return rec.wait_submission(self, sub_id);
        }
        drop(rec);
        self.wait_timeline_value(sub_id, 7)
    }

    /// Download raw host-aligned bytes of `(level, layer)` of `image` of `vk_format`
    /// back to host memory (submits active batched commands first), leaving it in
    /// `final_layout`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn download_image_bytes(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        final_layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        gal_format: ryujinx_graphics_gal::Format,
        vk_format: vk::Format,
        width: u32,
        height: u32,
        depth: u32,
        level: u32,
        layer: u32,
        z_offset: i32,
    ) -> Result<(Vec<u8>, vk::ImageLayout), VulkanError> {
        self.download_image_subresources(
            image,
            old_layout,
            final_layout,
            aspect,
            gal_format,
            vk_format,
            width,
            height,
            depth,
            level,
            1,
            layer,
            1,
            z_offset,
        )
    }

    /// Download `image`'s pixels (transitioning from `old_layout`), leaving it in
    /// `GENERAL`. Returns the pixels and the new layout.
    #[cfg(test)]
    pub(crate) fn download_pixels(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, vk::ImageLayout), VulkanError> {
        let byte_len = (width as usize) * (height as usize) * 4;
        let (readback, readback_alloc) = self.create_host_buffer(
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuToCpu,
        )?;

        let region = [region_full(width, height)];
        let device = &self.device;
        let result = self.one_time_submit(|cmd| {
            let to_src = general_barrier(image, old_layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let to_general = general_barrier(
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::GENERAL,
            );
            // SAFETY: single-threaded recording; barriers order the copy.
            unsafe {
                cmd_barrier(device, cmd, &to_src);
                device.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback,
                    &region,
                );
                cmd_barrier(device, cmd, &to_general);
            }
        });

        let data = result.map(|()| {
            self.invalidate_allocation(&readback_alloc, 0, byte_len as u64);
            let ptr = readback_alloc.mapped_ptr().expect("GpuToCpu mapped");
            // SAFETY: fence waited; mapped region covers `byte_len`.
            unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), byte_len).to_vec() }
        });
        self.destroy_buffer_alloc(readback, readback_alloc);
        data.map(|d| (d, vk::ImageLayout::GENERAL))
    }

    /// Create a `width`x`height` depth/stencil image in `format`, usable as a
    /// depth-stencil attachment and a transfer source (for readback).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if image creation or allocation fails.
    #[cfg(test)]
    pub(crate) fn create_depth_image(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<(vk::Image, crate::memory::Allocation), VulkanError> {
        use gpu_allocator::MemoryLocation;
        use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};

        let usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create info; ownership transferred to the caller.
        let image = unsafe { self.device.create_image(&info, None) }?;
        // SAFETY: image just created on this device.
        let reqs = unsafe { self.device.get_image_memory_requirements(image) };
        let allocation = self
            .allocator
            .as_ref()
            .expect("allocator")
            .lock()
            .expect("lock")
            .allocate(&AllocationCreateDesc {
                name: "depth-texture",
                requirements: reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| VulkanError::Allocator(e.to_string()))?;
        // SAFETY: the allocation satisfies the image's requirements.
        unsafe {
            self.device
                .bind_image_memory(image, allocation.memory(), allocation.offset())
        }?;
        Ok((image, allocation))
    }

    /// Read back a depth image's depth aspect as row-major `f32`s (valid for
    /// `D32_SFLOAT`-style formats). `old_layout` is the current tracked layout.
    ///
    /// Test-only: verifies depth clears/renders; the production depth readback
    /// path (GAL `Texture::get_data` for depth) is not part of this surface yet.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if the GPU submission fails.
    #[cfg(test)]
    pub(crate) fn download_depth(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        width: u32,
        height: u32,
    ) -> Result<Vec<f32>, VulkanError> {
        let byte_len = (width as usize) * (height as usize) * 4;
        let (readback, readback_alloc) = self.create_host_buffer(
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuToCpu,
        )?;
        let region = [vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::DEPTH)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })];
        let device = &self.device;
        let result = self.one_time_submit(|cmd| {
            let to_src = depth_stencil_barrier(
                image,
                old_layout,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageAspectFlags::DEPTH,
            );
            let to_general = depth_stencil_barrier(
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::ImageAspectFlags::DEPTH,
            );
            // SAFETY: single-threaded recording; barriers order the copy.
            unsafe {
                cmd_barrier(device, cmd, &to_src);
                device.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback,
                    &region,
                );
                cmd_barrier(device, cmd, &to_general);
            }
        });
        let data = result.map(|()| {
            self.invalidate_allocation(&readback_alloc, 0, byte_len as u64);
            let ptr = readback_alloc.mapped_ptr().expect("GpuToCpu mapped");
            // SAFETY: fence waited; mapped region covers `byte_len` bytes.
            let bytes = unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), byte_len) };
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<f32>>()
        });
        self.destroy_buffer_alloc(readback, readback_alloc);
        data
    }

    /// Query cached `UNIFORM_TEXEL_BUFFER` / `STORAGE_TEXEL_BUFFER` support bits
    /// for `format`. Core formats (`0..=256`) are memoized lock-free on first
    /// use; extended formats fall back to `format_table`.
    #[inline]
    fn texel_buffer_format_bits(&self, format: vk::Format) -> u8 {
        if format == vk::Format::UNDEFINED {
            return TEXEL_FMT_CACHE_KNOWN;
        }
        let cache_slot = usize::try_from(format.as_raw())
            .ok()
            .and_then(|idx| self.texel_buffer_format_support.get(idx));
        if let Some(slot) = cache_slot {
            let cached = slot.load(std::sync::atomic::Ordering::Relaxed);
            if (cached & TEXEL_FMT_CACHE_KNOWN) != 0 {
                return cached;
            }
        }
        let mut bits = TEXEL_FMT_CACHE_KNOWN;
        if crate::format_table::buffer_vk_format_supports(
            &self.instance,
            self.physical_device,
            vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER,
            format,
        ) {
            bits |= TEXEL_FMT_CACHE_UNIFORM;
        }
        if crate::format_table::buffer_vk_format_supports(
            &self.instance,
            self.physical_device,
            vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER,
            format,
        ) {
            bits |= TEXEL_FMT_CACHE_STORAGE;
        }
        if let Some(slot) = cache_slot {
            slot.store(bits, std::sync::atomic::Ordering::Relaxed);
        }
        bits
    }

    /// Cached check for `VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT`.
    #[inline]
    fn supports_uniform_texel_buffer_format(&self, format: vk::Format) -> bool {
        (self.texel_buffer_format_bits(format) & TEXEL_FMT_CACHE_UNIFORM) != 0
    }

    /// Cached check for `UNIFORM_TEXEL_BUFFER` or `STORAGE_TEXEL_BUFFER` support.
    #[inline]
    fn supports_any_texel_buffer_format(&self, format: vk::Format) -> bool {
        (self.texel_buffer_format_bits(format)
            & (TEXEL_FMT_CACHE_UNIFORM | TEXEL_FMT_CACHE_STORAGE))
            != 0
    }

    /// Create a texel `VkBufferView` over `buffer` without registering it in
    /// `live_handles` or `buffer_view_cache`.
    fn create_buffer_view_raw(
        &self,
        buffer: vk::Buffer,
        format: vk::Format,
        offset: vk::DeviceSize,
        range: vk::DeviceSize,
    ) -> Result<vk::BufferView, VulkanError> {
        if !self.supports_any_texel_buffer_format(format) {
            return Err(VulkanError::Vk(vk::Result::ERROR_FORMAT_NOT_SUPPORTED));
        }
        let (_, _, bpb) = crate::format_table::vk_format_block_info(format);
        let elem_bytes = u64::from(bpb.max(1));
        let max_bytes = u64::from(self.max_texel_buffer_elements).saturating_mul(elem_bytes);
        let clamped_range = range.min(max_bytes);
        let aligned_range = (clamped_range / elem_bytes) * elem_bytes;
        if aligned_range == 0 {
            return Err(VulkanError::Vk(vk::Result::ERROR_VALIDATION_FAILED_EXT));
        }
        let info = vk::BufferViewCreateInfo::default()
            .buffer(buffer)
            .format(format)
            .offset(offset)
            .range(aligned_range);
        // SAFETY: valid create info; the returned view is owned by the caller.
        Ok(unsafe { self.device.create_buffer_view(&info, None) }?)
    }

    /// Create an untracked `UNIFORM_TEXEL_BUFFER` `VkBufferView` for a staging
    /// mirror slice owned by a `StagingChunk`. Never touches `live_handles` or
    /// `buffer_view_cache` and never bumps `live_handles_gen`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if the format is unsupported or view creation fails.
    pub(crate) fn create_untracked_uniform_texel_buffer_view(
        &self,
        buffer: vk::Buffer,
        format: vk::Format,
        offset: vk::DeviceSize,
        aligned_range: vk::DeviceSize,
    ) -> Result<vk::BufferView, VulkanError> {
        if !self.supports_uniform_texel_buffer_format(format) {
            return Err(VulkanError::Vk(vk::Result::ERROR_FORMAT_NOT_SUPPORTED));
        }
        if aligned_range == 0 {
            return Err(VulkanError::Vk(vk::Result::ERROR_VALIDATION_FAILED_EXT));
        }
        let info = vk::BufferViewCreateInfo::default()
            .buffer(buffer)
            .format(format)
            .offset(offset)
            .range(aligned_range);
        // SAFETY: valid create info; the returned view is owned by the caller's `StagingChunk`.
        Ok(unsafe { self.device.create_buffer_view(&info, None) }?)
    }

    /// Create a texel `VkBufferView` over `buffer` for a buffer texture.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if view creation fails.
    pub(crate) fn create_buffer_view(
        &self,
        buffer: vk::Buffer,
        format: vk::Format,
        offset: vk::DeviceSize,
        range: vk::DeviceSize,
    ) -> Result<vk::BufferView, VulkanError> {
        let view = self.create_buffer_view_raw(buffer, format, offset, range)?;
        self.live_handles.lock().insert_buffer_view(view);
        Ok(view)
    }

    /// Look up or create a cached texel `VkBufferView` keyed by
    /// `(buffer, format, offset, aligned_range)`.
    ///
    /// Returns `(view, is_cached)`:
    /// - When `is_cached` is `true`, the device owns `view` and retires it
    ///   automatically when `buffer` is dropped/destroyed — callers MUST NOT
    ///   `defer_drop` `view`.
    /// - When `is_cached` is `false` (cache cap reached), the caller owns
    ///   `view` and must `defer_drop` it when replaced or dropped.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if view creation fails or the aligned range is empty.
    pub(crate) fn get_or_create_cached_buffer_view(
        &self,
        buffer: vk::Buffer,
        format: vk::Format,
        offset: vk::DeviceSize,
        range: vk::DeviceSize,
    ) -> Result<(vk::BufferView, bool), VulkanError> {
        let (_, _, bpb) = crate::format_table::vk_format_block_info(format);
        let elem_bytes = u64::from(bpb.max(1));
        let max_bytes = u64::from(self.max_texel_buffer_elements).saturating_mul(elem_bytes);
        let aligned_range = (range.min(max_bytes) / elem_bytes) * elem_bytes;
        if aligned_range == 0 {
            return Err(VulkanError::Vk(vk::Result::ERROR_VALIDATION_FAILED_EXT));
        }
        let is_very_low_vram = self.is_very_low_vram_discrete();
        let is_low_vram = self.is_low_vram_device();
        let cur_frame = self.frame_number();
        let key = (format, offset, aligned_range);
        let (existing, can_cache, evicted) = {
            let mut cache = self.buffer_view_cache.lock();
            let res = cache.get_touch_pin(buffer, key, cur_frame).map_or_else(
                || {
                    let evicted = if cache.has_capacity_for(buffer, is_very_low_vram, is_low_vram) {
                        Vec::new()
                    } else {
                        cache.evict_cold(buffer, cur_frame, is_very_low_vram, is_low_vram)
                    };
                    let can_cache = cache.has_capacity_for(buffer, is_very_low_vram, is_low_vram);
                    (None, can_cache, evicted)
                },
                |existing| (Some(existing), true, Vec::new()),
            );
            drop(cache);
            res
        };
        if !evicted.is_empty() {
            let mut rec = self.recorder.lock();
            for stale_view in evicted {
                rec.defer_drop(
                    self,
                    crate::cb_pool::DeferredResource::BufferView(stale_view),
                    0,
                );
            }
        }
        if let Some(existing) = existing {
            return Ok((existing, true));
        }
        if !can_cache {
            let view = self.create_buffer_view(buffer, format, offset, aligned_range)?;
            return Ok((view, false));
        }
        let view = self.create_buffer_view_raw(buffer, format, offset, aligned_range)?;
        let mut duplicate = false;
        let result = {
            let mut cache = self.buffer_view_cache.lock();
            let res = cache.get_touch_pin(buffer, key, cur_frame).map_or_else(
                || {
                    self.live_handles.lock().insert_buffer_view(view);
                    if cache.has_capacity_for(buffer, is_very_low_vram, is_low_vram) {
                        cache.insert_pinned(buffer, key, view, cur_frame);
                        (view, true)
                    } else {
                        (view, false)
                    }
                },
                |existing| {
                    duplicate = true;
                    (existing, true)
                },
            );
            drop(cache);
            res
        };
        if duplicate {
            // SAFETY: `view` was just created above, never registered in
            // `live_handles`, and never exposed to any caller or GPU command.
            unsafe { self.device.destroy_buffer_view(view, None) };
        }
        Ok(result)
    }

    /// Look up or create a dedicated per-`StagingChunk` staging-mirror
    /// `VkBufferView`, returning `None` (without creating/destroying a view or
    /// bumping `live_handles_gen`) if creation fails or the chunk view cap is full.
    #[must_use]
    pub(crate) fn get_or_create_staging_buffer_view(
        &self,
        buffer: vk::Buffer,
        format: vk::Format,
        offset: vk::DeviceSize,
        range: vk::DeviceSize,
    ) -> Option<vk::BufferView> {
        self.recorder
            .lock()
            .get_or_create_staging_mirror_view(self, buffer, offset, range, format)
    }

    /// Release one live-texture pin on a cached `VkBufferView` so it becomes
    /// eligible for cold LRU eviction once no live texture references it.
    pub(crate) fn release_cached_buffer_view(&self, view: vk::BufferView) {
        if view != vk::BufferView::null() {
            self.buffer_view_cache.lock().unpin(view);
        }
    }

    /// Remove and return all cached `VkBufferView` handles owned by `buffer`.
    pub(crate) fn take_cached_buffer_views(&self, buffer: vk::Buffer) -> Vec<vk::BufferView> {
        self.buffer_view_cache.lock().take_for_buffer(buffer)
    }

    /// Immediately unregister and destroy all cached `VkBufferView` handles
    /// owned by `buffer`. Caller guarantees no in-flight GPU work or persistent
    /// descriptor set references them.
    pub(crate) fn destroy_cached_buffer_views_for_buffer(&self, buffer: vk::Buffer) {
        let views = self.take_cached_buffer_views(buffer);
        for view in views {
            let resource = crate::cb_pool::DeferredResource::BufferView(view);
            self.unregister_deferred_handle(&resource);
            // SAFETY: caller guarantees GPU work referencing `buffer` and its views has retired.
            unsafe { self.device.destroy_buffer_view(view, None) };
        }
    }

    /// Total number of `VkBufferView` handles currently resident in the device cache.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn cached_buffer_view_count(&self) -> usize {
        self.buffer_view_cache.lock().total_views
    }

    /// Create a host-visible buffer + allocation of `byte_len` bytes.
    pub(crate) fn create_host_buffer(
        &self,
        byte_len: usize,
        usage: vk::BufferUsageFlags,
        location: gpu_allocator::MemoryLocation,
    ) -> Result<(vk::Buffer, crate::memory::Allocation), VulkanError> {
        self.create_host_buffer_aligned(byte_len, usage, location, 1)
    }

    /// Create a host-visible buffer + allocation with minimum backing-memory
    /// offset/size alignment `min_alignment` (use `65_536` for `SPARSE_COMPATIBLE`
    /// buffers so `vkQueueBindSparse` memory offsets are always page-aligned).
    pub(crate) fn create_host_buffer_aligned(
        &self,
        byte_len: usize,
        usage: vk::BufferUsageFlags,
        location: gpu_allocator::MemoryLocation,
        min_alignment: u64,
    ) -> Result<(vk::Buffer, crate::memory::Allocation), VulkanError> {
        use gpu_allocator::vulkan::AllocationScheme;
        let align = min_alignment.max(1);
        let device_local = location == gpu_allocator::MemoryLocation::GpuOnly;
        let (buffer, reqs) = self.create_unbound_buffer(byte_len, usage, align, device_local)?;
        let fallback = match location {
            gpu_allocator::MemoryLocation::GpuToCpu => {
                Some(gpu_allocator::MemoryLocation::CpuToGpu)
            }
            gpu_allocator::MemoryLocation::CpuToGpu => {
                Some(gpu_allocator::MemoryLocation::GpuToCpu)
            }
            _ => Some(gpu_allocator::MemoryLocation::CpuToGpu),
        };
        // Sparse-compatible backing allocations must NOT use
        // `VkMemoryDedicatedAllocateInfo` (VUID-VkSparseMemoryBind-memory-01098).
        let dedicated_scheme = if align > 1 {
            AllocationScheme::GpuAllocatorManaged
        } else {
            AllocationScheme::DedicatedBuffer(buffer)
        };
        let allocation = match self.allocate_resilient(
            "host_buffer",
            reqs,
            location,
            true,
            dedicated_scheme,
            fallback,
            false,
            false,
            DedicatedThresholdClass::Standard,
        ) {
            Ok(alloc) => alloc,
            Err(e) => {
                // SAFETY: buffer is not bound or referenced anywhere.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        // SAFETY: the allocation satisfies the buffer's requirements.
        if let Err(e) = unsafe {
            self.device
                .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())
        } {
            self.destroy_buffer_alloc(buffer, allocation);
            return Err(e.into());
        }
        Ok((buffer, allocation))
    }

    /// Create a buffer without memory, returning it with its requirements widened
    /// to `align`. The transfer queue can only read it if it is `device_local`.
    fn create_unbound_buffer(
        &self,
        byte_len: usize,
        usage: vk::BufferUsageFlags,
        align: u64,
        device_local: bool,
    ) -> Result<(vk::Buffer, vk::MemoryRequirements), VulkanError> {
        let len = byte_len.max(1) as u64;
        let families = self.shared_buffer_families().filter(|_| device_local);
        let mut info = vk::BufferCreateInfo::default()
            .size(if align > 1 {
                len.div_ceil(align).saturating_mul(align)
            } else {
                len
            })
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if let Some(families) = &families {
            info = info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        }
        // SAFETY: valid create info; ownership transferred to the caller.
        let buffer = unsafe { self.device.create_buffer(&info, None) }?;
        // SAFETY: buffer just created.
        let mut reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        if align > 1 {
            reqs.alignment = reqs.alignment.max(align);
            reqs.size = reqs.size.div_ceil(align).saturating_mul(align);
        }
        Ok((buffer, reqs))
    }

    /// Create a guest buffer in `DEVICE_LOCAL` memory, or return `None` when it has
    /// to live in host memory instead.
    ///
    /// Unlike [`Self::create_host_buffer_aligned`] this never reclaims memory or
    /// spills: falling back to host memory is cheaper than either. The caller owes
    /// a [`Self::release_vram_buffer`] of `byte_len` once the buffer is deleted.
    pub(crate) fn try_create_vram_buffer(
        &self,
        byte_len: usize,
        usage: vk::BufferUsageFlags,
        min_alignment: u64,
        explicit_device_memory: bool,
    ) -> Option<(vk::Buffer, crate::memory::Allocation)> {
        if !self.reserve_vram_buffer(byte_len as u64, explicit_device_memory) {
            return None;
        }
        let prefer_rebar = !explicit_device_memory && self.full_rebar_vram;
        let created = self.create_vram_buffer(byte_len, usage, min_alignment.max(1), prefer_rebar);
        if created.is_none() {
            self.release_vram_buffer(byte_len as u64);
        }
        created
    }

    fn create_vram_buffer(
        &self,
        byte_len: usize,
        usage: vk::BufferUsageFlags,
        align: u64,
        prefer_rebar: bool,
    ) -> Option<(vk::Buffer, crate::memory::Allocation)> {
        use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};
        const DEDICATED_BYTES: u64 = 4 * 1024 * 1024;

        let (buffer, reqs) = self
            .create_unbound_buffer(byte_len, usage, align, true)
            .ok()?;
        // Memory backing sparse buffers must not be a dedicated allocation
        // (VUID-VkSparseMemoryBind-memory-01098).
        let dedicated =
            align == 1 && reqs.size >= DEDICATED_BYTES && self.max_memory_allocation_count >= 4096;
        let allocation_scheme = if dedicated {
            AllocationScheme::DedicatedBuffer(buffer)
        } else {
            AllocationScheme::GpuAllocatorManaged
        };
        let allocation = {
            let mut allocator = self
                .allocator
                .as_ref()
                .expect("allocator")
                .lock()
                .expect("lock");
            let mut rebar_alloc = None;
            if prefer_rebar {
                if let Ok(alloc) = allocator.allocate(&AllocationCreateDesc {
                    name: "guest_buffer_rebar",
                    requirements: reqs,
                    location: gpu_allocator::MemoryLocation::CpuToGpu,
                    linear: true,
                    allocation_scheme,
                }) {
                    let required_rebar = vk::MemoryPropertyFlags::DEVICE_LOCAL
                        | vk::MemoryPropertyFlags::HOST_VISIBLE;
                    if alloc.memory_properties().contains(required_rebar)
                        && alloc.mapped_ptr().is_some()
                    {
                        rebar_alloc = Some(alloc);
                    } else {
                        let _ = allocator.free(alloc);
                    }
                }
            }
            let result = rebar_alloc.map_or_else(
                || {
                    allocator.allocate(&AllocationCreateDesc {
                        name: "guest_buffer",
                        requirements: reqs,
                        location: gpu_allocator::MemoryLocation::GpuOnly,
                        linear: true,
                        allocation_scheme,
                    })
                },
                Ok,
            );
            drop(allocator);
            result
        };
        let Ok(allocation) = allocation else {
            // SAFETY: `buffer` was never bound or used.
            unsafe { self.device.destroy_buffer(buffer, None) };
            return None;
        };
        let bound = allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            // SAFETY: the allocation satisfies the requirements of `buffer`.
            && unsafe {
                self.device
                    .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())
            }
            .is_ok();
        if !bound {
            self.destroy_buffer_alloc(buffer, allocation);
            return None;
        }
        Some((buffer, allocation))
    }

    /// Copy `len` bytes at `offset` of `src` back to the CPU without touching the
    /// batched command recorder, so other threads can keep recording. With a transfer
    /// queue, the copy does not wait for queued graphics work either.
    ///
    /// Only sees writes of submissions that have already retired. `src` must be a
    /// device-local buffer, and the caller keeps it alive during the call.
    pub(crate) fn read_retired_buffer(
        &self,
        src: vk::Buffer,
        offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, VulkanError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        if self.timeline_sem == vk::Semaphore::null() {
            return Err(VulkanError::Vk(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        }
        let mut guard = self.buffer_readback.lock();
        if guard.is_none() {
            let family = self
                .transfer_queue
                .as_ref()
                .map_or(self.queue_family_index, |&(_, family, _)| family);
            *guard = Some(BufferReadback::new(&self.device, family)?);
        }
        let ctx = guard.as_mut().expect("initialized above");
        if ctx.staging.as_ref().is_none_or(|&(_, _, cap)| cap < len) {
            if let Some((buf, alloc, _)) = ctx.staging.take() {
                self.destroy_buffer_alloc(buf, alloc);
            }
            let cap = len.max(65_536);
            let (buf, alloc) = self.create_host_buffer(
                cap,
                vk::BufferUsageFlags::TRANSFER_DST,
                gpu_allocator::MemoryLocation::GpuToCpu,
            )?;
            ctx.staging = Some((buf, alloc, cap));
        }
        let (staging, alloc, cap) = ctx.staging.as_ref().expect("allocated above");

        let dev = &self.device;
        let cmd = ctx.cmd;
        let region = [vk::BufferCopy {
            src_offset: offset as u64,
            dst_offset: 0,
            size: len as u64,
        }];
        let to_host = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(*staging)
            .offset(0)
            .size(len as u64)];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the previous use of `cmd` was waited on below, its pool allows
        // resets, and both buffers cover the copied range.
        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            dev.begin_command_buffer(cmd, &begin_info)?;
            // Checkpoints track the progress of the graphics queue.
            if self.transfer_queue.is_none() {
                self.checkpoint(cmd, CheckpointKind::Readback, 0);
            }
            dev.cmd_copy_buffer(cmd, src, *staging, &region);
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &to_host,
                &[],
            );
            dev.end_command_buffer(cmd)?;
        }
        // Waiting on the timeline value of the last retired submission returns at
        // once and makes everything written up to it visible to the copy, without
        // a barrier that would also wait for newer work.
        let cmds = [cmd];
        let wait_sems = [self.timeline_sem];
        let wait_vals = [self.retired_submission_id_fast()];
        let wait_stages = [vk::PipelineStageFlags::TRANSFER];
        let mut timeline_info =
            vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_vals);
        let submit = [vk::SubmitInfo::default()
            .command_buffers(&cmds)
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .push_next(&mut timeline_info)];
        let submitted = if let Some((queue, _, lock)) = &self.transfer_queue {
            let _queue_access = lock.lock();
            // SAFETY: queue access is synchronized through `lock`; `cmd` is executable
            // and the fence unsignaled.
            unsafe { dev.queue_submit(*queue, &submit, ctx.fence) }
        } else {
            let _rec = self.recorder.lock();
            // SAFETY: queue access is synchronized through `self.recorder`; `cmd` is
            // executable and the fence unsignaled.
            unsafe { dev.queue_submit(self.queue, &submit, ctx.fence) }
        };
        submitted.inspect_err(|&err| self.note_device_lost(err, "readback queue_submit"))?;
        // SAFETY: the fence was submitted above.
        self.wait_for_gpu("readback wait_for_fences", |timeout| unsafe {
            dev.wait_for_fences(&[ctx.fence], true, timeout)
        })?;
        // SAFETY: the fence has signaled, so nothing uses it anymore.
        unsafe { dev.reset_fences(&[ctx.fence]) }?;
        self.invalidate_allocation(alloc, 0, len as u64);
        let ptr = alloc
            .mapped_ptr()
            .ok_or(VulkanError::Vk(vk::Result::ERROR_MEMORY_MAP_FAILED))?;
        // SAFETY: the copy completed and the mapping covers `len` bytes.
        let data = unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), len).to_vec() };
        if *cap > MAX_RETAINED_READBACK_BYTES {
            if let Some((buf, alloc, _)) = ctx.staging.take() {
                self.destroy_buffer_alloc(buf, alloc);
            }
        }
        drop(guard);
        Ok(data)
    }

    /// Creates a zero-copy virtual sparse `VkBuffer` and binds its 64 KiB pages
    /// onto existing backing `VkDeviceMemory` ranges via `vkQueueBindSparse`.
    pub(crate) fn create_sparse_buffer(
        &self,
        byte_len: usize,
        usage: vk::BufferUsageFlags,
        binds: &[vk::SparseMemoryBind],
    ) -> Result<vk::Buffer, VulkanError> {
        let info = vk::BufferCreateInfo::default()
            .flags(
                vk::BufferCreateFlags::SPARSE_BINDING
                    | vk::BufferCreateFlags::SPARSE_RESIDENCY
                    | vk::BufferCreateFlags::SPARSE_ALIASED,
            )
            .size(byte_len.max(65_536) as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid sparse create info; destroyed on error below or owned by caller.
        let buffer = unsafe { self.device.create_buffer(&info, None) }?;
        self.has_sparse_buffers
            .store(true, std::sync::atomic::Ordering::Release);
        if !binds.is_empty() {
            let buf_bind = [vk::SparseBufferMemoryBindInfo::default()
                .buffer(buffer)
                .binds(binds)];
            let bind = vk::BindSparseInfo::default().buffer_binds(&buf_bind);
            if let Err(err) = self.queue_bind_sparse(bind, false) {
                // SAFETY: buffer was not exposed externally.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(err);
            }
        }
        Ok(buffer)
    }

    /// Finds a `DEVICE_LOCAL` (falling back to any) memory type index matching `type_bits`.
    pub(crate) fn find_device_local_memory_type(&self, type_bits: u32) -> Option<u32> {
        // SAFETY: `physical_device` came from `instance`.
        let props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
        let count = (props.memory_type_count as usize).min(props.memory_types.len());
        for (i, mt) in props.memory_types[..count].iter().enumerate() {
            if (type_bits & (1u32 << i)) != 0
                && mt
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            {
                return u32::try_from(i).ok();
            }
        }
        for i in 0..count {
            if (type_bits & (1u32 << i)) != 0 {
                return u32::try_from(i).ok();
            }
        }
        None
    }

    /// Creates a 2D / 2D-array sparse virtual `VkImage` (`SPARSE_BINDING | SPARSE_RESIDENCY`)
    /// with zero upfront VRAM allocation, returning `(image, mem_reqs, sparse_reqs)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_sparse_image_2d(
        &self,
        width: u32,
        height: u32,
        vk_format: vk::Format,
        usage: vk::ImageUsageFlags,
        levels: u32,
        layers: u32,
        extra_flags: vk::ImageCreateFlags,
    ) -> Result<
        (
            vk::Image,
            vk::MemoryRequirements,
            Vec<vk::SparseImageMemoryRequirements>,
        ),
        VulkanError,
    > {
        if !self.sparse_image_2d_supported() {
            return Err(VulkanError::Vk(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        }
        // Verify driver sparse support for this format/usage/tiling combination.
        // SAFETY: `physical_device` came from `instance`.
        let sparse_fmt_props = unsafe {
            self.instance
                .get_physical_device_sparse_image_format_properties(
                    self.physical_device,
                    vk_format,
                    vk::ImageType::TYPE_2D,
                    vk::SampleCountFlags::TYPE_1,
                    usage,
                    vk::ImageTiling::OPTIMAL,
                )
        };
        if sparse_fmt_props.is_empty() {
            return Err(VulkanError::Vk(vk::Result::ERROR_FORMAT_NOT_SUPPORTED));
        }

        let mut flags = vk::ImageCreateFlags::SPARSE_BINDING
            | vk::ImageCreateFlags::SPARSE_RESIDENCY
            | extra_flags;
        // Include `SPARSE_ALIASED` when supported so drivers can alias zero/shared slabs.
        // SAFETY: `physical_device` came from `instance`.
        let phys_feats = unsafe {
            self.instance
                .get_physical_device_features(self.physical_device)
        };
        if phys_feats.sparse_residency_aliased != 0 {
            flags |= vk::ImageCreateFlags::SPARSE_ALIASED;
        }
        // Only keep `MUTABLE_FORMAT` if the physical device approves it with sparse flags.
        let try_mutable = flags | vk::ImageCreateFlags::MUTABLE_FORMAT;
        // SAFETY: `physical_device` came from `instance`.
        if unsafe {
            self.instance.get_physical_device_image_format_properties(
                self.physical_device,
                vk_format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                try_mutable,
            )
        }
        .is_ok()
        {
            flags = try_mutable;
        }

        let info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            })
            .mip_levels(levels.max(1))
            .array_layers(layers.max(1))
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid sparse image create info; caller owns and defers destruction.
        let image = unsafe { self.device.create_image(&info, None) }?;
        // SAFETY: `image` was just created on `self.device`.
        let mem_reqs = unsafe { self.device.get_image_memory_requirements(image) };
        // SAFETY: `image` was created with `SPARSE_RESIDENCY`.
        let sparse_reqs = unsafe { self.device.get_image_sparse_memory_requirements(image) };
        if sparse_reqs.is_empty() {
            // SAFETY: `image` has not been exposed externally.
            unsafe { self.device.destroy_image(image, None) };
            return Err(VulkanError::Vk(vk::Result::ERROR_FORMAT_NOT_SUPPORTED));
        }
        let stale_msaa = self
            .msaa_copy
            .lock()
            .as_mut()
            .map(|c| c.invalidate_image(image))
            .unwrap_or_default();
        for res in stale_msaa {
            self.defer_drop(res, 0);
        }
        Ok((image, mem_reqs, sparse_reqs))
    }

    /// Finds a non-`DEVICE_LOCAL` memory type index matching `type_bits` for
    /// overflow system-RAM spilling (preferring GPU-accessible non-`HOST_VISIBLE`
    /// system RAM such as NVIDIA `memoryTypes[0]` over host-visible types).
    pub(crate) fn find_non_device_local_memory_type(&self, type_bits: u32) -> Option<u32> {
        let masked = type_bits & self.non_device_local_type_mask;
        if masked == 0 {
            return None;
        }
        // SAFETY: `physical_device` came from `instance`.
        let props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
        let count = (props.memory_type_count as usize).min(props.memory_types.len());
        for (i, mt) in props.memory_types[..count].iter().enumerate() {
            if (masked & (1u32 << i)) != 0
                && !mt
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            {
                return u32::try_from(i).ok();
            }
        }
        for i in 0..count {
            if (masked & (1u32 << i)) != 0 {
                return u32::try_from(i).ok();
            }
        }
        None
    }

    /// Allocates a raw non-dedicated `VkDeviceMemory` slab for sparse page bindings.
    pub(crate) fn allocate_raw_memory(
        &self,
        size: u64,
        memory_type_index: u32,
    ) -> Result<vk::DeviceMemory, VulkanError> {
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type_index);
        // SAFETY: valid allocate info; caller frees via `DeferredResource::SparseImage`.
        Ok(unsafe { self.device.allocate_memory(&info, None) }?)
    }

    /// Allocates a sparse image backing slab with staged OOM recovery and
    /// optional fallback to a non-`DEVICE_LOCAL` system-RAM memory type. On 4 GiB
    /// GPUs, slabs go there before they take the VRAM reserved for render targets.
    pub(crate) fn allocate_sparse_memory_resilient(
        &self,
        size: u64,
        primary_type: u32,
        fallback_type: Option<u32>,
    ) -> Result<vk::DeviceMemory, VulkanError> {
        let allocate_fallback = || {
            let mem = self.allocate_raw_memory(size, fallback_type?).ok()?;
            let cnt = self
                .vram_spill_count
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
            let total_bytes = self
                .vram_spill_bytes
                .fetch_add(size, std::sync::atomic::Ordering::Relaxed)
                + size;
            if cnt == 1 {
                let (used_mib, budget_mib) = self.vram_usage_mib();
                tracing::info!(
                    slab_bytes = size,
                    used_mib,
                    budget_mib,
                    total_spill_mib = total_bytes / (1024 * 1024),
                    "VRAM full; spilling sparse texture slab to system memory"
                );
            }
            Some(mem)
        };
        if fallback_type.is_some() && self.is_very_low_vram_discrete() {
            let is_reserved = || {
                let (used_mib, budget_mib) = self.vram_usage_mib();
                // Project the full slab size (at least `RT_RESERVE_MIN_TEXTURE_BYTES`
                // since slabs hold many small textures).
                rt_reserve_applies(size.max(RT_RESERVE_MIN_TEXTURE_BYTES), used_mib, budget_mib)
            };
            if is_reserved() {
                self.reclaim_vram_nonblocking();
                if self.graphics_prewarm.has_live_handles()
                    && self.graphics_prewarm.trim_live_handles() > 0
                {
                    self.vram_budget_cache.lock().2 = 0;
                }
                if is_reserved() {
                    if let Some(mem) = allocate_fallback() {
                        return Ok(mem);
                    }
                }
            }
        }
        let allocate_primary = || -> Result<vk::DeviceMemory, VulkanError> {
            let mem = self.allocate_raw_memory(size, primary_type)?;
            self.record_sparse_vram_alloc(mem, size);
            Ok(mem)
        };
        if let Ok(mem) = allocate_primary() {
            return Ok(mem);
        }
        let _ = self.reclaim_nonblocking();
        if let Ok(mem) = allocate_primary() {
            return Ok(mem);
        }
        let reclaimed_full = self.reclaim_memory_under_pressure_throttled();
        if reclaimed_full {
            if let Ok(mem) = allocate_primary() {
                return Ok(mem);
            }
        }
        if let Some(mem) = allocate_fallback() {
            return Ok(mem);
        }
        if !reclaimed_full {
            self.reclaim_memory_under_pressure();
            if let Ok(mem) = allocate_primary() {
                return Ok(mem);
            }
            if let Some(mem) = allocate_fallback() {
                return Ok(mem);
            }
        }
        allocate_primary()
    }

    /// Submits `bind`, and returns the value that `sparse_timeline_sem` has afterwards
    /// (see [`Self::is_sparse_bind_done`]). When Vulkan 1.2 timeline semaphores are
    /// available, signals `sparse_timeline_sem` asynchronously and attaches a GPU-side wait
    /// to the next `vkQueueSubmit` (zero CPU fence stall!). Falls back to a fence wait only
    /// when timeline semaphores are unavailable, and returns 0.
    ///
    /// With `after_gpu_work`, the GPU first finishes everything submitted so far.
    fn queue_bind_sparse(
        &self,
        bind: vk::BindSparseInfo<'_>,
        after_gpu_work: bool,
    ) -> Result<u64, VulkanError> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        let mut rec = self.recorder.lock();
        // The id of a submission that failed is used again, so this one was submitted.
        let last_submission = rec.current_submission_id().saturating_sub(1);
        if self.sparse_timeline_sem == vk::Semaphore::null()
            || self.timeline_sem == vk::Semaphore::null()
        {
            if after_gpu_work {
                rec.wait_submission(self, last_submission)?;
            }
            // SAFETY: valid fence create info; destroyed immediately below.
            let fence = unsafe {
                self.device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            }?;
            // SAFETY: queue access externally synchronized via `self.recorder`; every bound
            // memory range is aligned and live.
            let res = unsafe { self.device.queue_bind_sparse(self.queue, &[bind], fence) };
            drop(rec);
            let wait_res = if res.is_ok() {
                // SAFETY: `fence` was submitted to `queue_bind_sparse` above.
                unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) }
            } else {
                Ok(())
            };
            // SAFETY: fence wait completed (or submit failed); safe to destroy.
            unsafe { self.device.destroy_fence(fence, None) };
            res.and(wait_res)?;
            return Ok(0);
        }

        // Binds can overtake each other if only some of them have to wait. The timeline
        // would go backwards then, and a chunk that is in use again could be unbound last.
        let wait_sems = [self.sparse_timeline_sem, self.timeline_sem];
        let wait_vals = [self.last_sparse_unbind_val.load(Acquire), last_submission];
        let waits =
            usize::from(self.is_sparse_bind_done(wait_vals[0]))..1 + usize::from(after_gpu_work);
        // Allocate strictly monotonic signal value while holding `recorder`
        // so queue submission order matches timeline value order.
        let sig_val = self.sparse_timeline_val.fetch_add(1, AcqRel) + 1;
        let sig_sems = [self.sparse_timeline_sem];
        let sig_vals = [sig_val];
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_vals[waits.clone()])
            .signal_semaphore_values(&sig_vals);
        let bind = bind
            .wait_semaphores(&wait_sems[waits])
            .signal_semaphores(&sig_sems)
            .push_next(&mut timeline_info);
        // SAFETY: queue access externally synchronized via `self.recorder`; every bound
        // memory range is aligned and live; timeline signal values are strictly monotonic,
        // and everything to wait for was submitted before.
        unsafe {
            self.device
                .queue_bind_sparse(self.queue, &[bind], vk::Fence::null())
        }
        .inspect_err(|&err| self.note_device_lost(err, "queue_bind_sparse"))?;
        self.pending_sparse_wait_val.fetch_max(sig_val, Release);
        if after_gpu_work {
            self.last_sparse_unbind_val.store(sig_val, Release);
        }
        drop(rec);
        Ok(sig_val)
    }

    /// Whether the GPU has executed the bind that [`Self::bind_sparse_image_memory`] or
    /// [`Self::unbind_sparse_image_memory`] returned `value` for.
    pub(crate) fn is_sparse_bind_done(&self, value: u64) -> bool {
        value == 0
            // SAFETY: `sparse_timeline_sem` is live, and not null if there is a value.
            || unsafe {
                self.device
                    .get_semaphore_counter_value(self.sparse_timeline_sem)
            }
            .is_ok_and(|reached| reached >= value)
    }

    /// Waits until [`Self::is_sparse_bind_done`]. That only takes long if the bind itself
    /// waits for work that has not finished.
    pub(crate) fn wait_for_sparse_bind(&self, value: u64) {
        if self.is_sparse_bind_done(value) {
            return;
        }
        let sems = [self.sparse_timeline_sem];
        let vals = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        // SAFETY: `sparse_timeline_sem` is a valid timeline semaphore and the bind has
        // already been submitted; `wait_semaphores` requires no external sync.
        let waited = self.wait_for_gpu("sparse bind", |timeout| unsafe {
            self.device.wait_semaphores(&info, timeout)
        });
        if let Err(err) = waited {
            tracing::warn!(%err, "waiting for a sparse bind failed");
        }
    }

    /// Binds one or more sparse image blocks and/or opaque mip-tail ranges via
    /// `vkQueueBindSparse`. The next submission waits for that on the GPU. Returns what
    /// [`Self::is_sparse_bind_done`] takes.
    pub(crate) fn bind_sparse_image_memory(
        &self,
        image: vk::Image,
        image_binds: &[vk::SparseImageMemoryBind],
        opaque_binds: &[vk::SparseMemoryBind],
    ) -> Result<u64, VulkanError> {
        self.queue_image_binds(image, image_binds, opaque_binds, false)
    }

    /// Like [`Self::bind_sparse_image_memory`], for binds of null memory. The GPU finishes
    /// everything submitted so far before it unbinds what was there. That can be bound to
    /// something else right away, and freed once [`Self::is_sparse_bind_done`].
    pub(crate) fn unbind_sparse_image_memory(
        &self,
        image: vk::Image,
        image_binds: &[vk::SparseImageMemoryBind],
        opaque_binds: &[vk::SparseMemoryBind],
    ) -> Result<u64, VulkanError> {
        self.queue_image_binds(image, image_binds, opaque_binds, true)
    }

    fn queue_image_binds(
        &self,
        image: vk::Image,
        image_binds: &[vk::SparseImageMemoryBind],
        opaque_binds: &[vk::SparseMemoryBind],
        after_gpu_work: bool,
    ) -> Result<u64, VulkanError> {
        if image_binds.is_empty() && opaque_binds.is_empty() {
            return Ok(0);
        }
        #[cfg(test)]
        if let Some(err) = SPARSE_BIND_FAILURE.take() {
            return Err(err.into());
        }
        let img_bind_info = [vk::SparseImageMemoryBindInfo::default()
            .image(image)
            .binds(image_binds)];
        let opaque_bind_info = [vk::SparseImageOpaqueMemoryBindInfo::default()
            .image(image)
            .binds(opaque_binds)];
        let mut bind = vk::BindSparseInfo::default();
        if !image_binds.is_empty() {
            bind = bind.image_binds(&img_bind_info);
        }
        if !opaque_binds.is_empty() {
            bind = bind.image_opaque_binds(&opaque_bind_info);
        }
        self.queue_bind_sparse(bind, after_gpu_work)
    }

    /// Has [`Self::release_unused_sparse_memory`] take care of `image`.
    pub(crate) fn queue_sparse_release(&self, image: &Arc<parking_lot::Mutex<SparseImageState>>) {
        self.sparse_releases.lock().push(Arc::downgrade(image));
    }

    /// Unbinds and frees the sparse memory that is not needed anymore, as far as the GPU is
    /// done with it. Does not wait for that. Called once per frame, without `self.recorder`.
    pub(crate) fn release_unused_sparse_memory(&self) {
        let mut images = std::mem::take(&mut *self.sparse_releases.lock());
        if images.is_empty() {
            return;
        }
        images.retain(|image| {
            image.upgrade().is_some_and(|image| {
                // If the image is in use right now, it has to wait for the next frame.
                let state = image.try_lock();
                state.is_none_or(|mut state| state.release_unused())
            })
        });
        self.sparse_releases.lock().append(&mut images);
    }

    /// Imports an aligned, OS-committed host memory slice zero-copy as a
    /// `VkBuffer` + `VkDeviceMemory` via `VK_EXT_external_memory_host`.
    pub(crate) fn create_external_host_buffer(
        &self,
        host_ptr: usize,
        byte_len: usize,
        usage: vk::BufferUsageFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
        let Some(ref ext_host) = self.external_memory_host else {
            return Err(VulkanError::Vk(vk::Result::ERROR_EXTENSION_NOT_PRESENT));
        };
        let align = usize::try_from(self.min_imported_host_pointer_alignment).unwrap_or(0);
        if align == 0
            || host_ptr == 0
            || byte_len == 0
            || host_ptr % align != 0
            || byte_len % align != 0
        {
            return Err(VulkanError::Vk(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE));
        }

        let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let buf_info = vk::BufferCreateInfo::default()
            .size(byte_len as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buf_info);
        // SAFETY: valid create info; destroyed on error below or owned by caller.
        let buffer = unsafe { self.device.create_buffer(&buf_info, None) }?;
        // SAFETY: buffer just created.
        let reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        if reqs.size > byte_len as u64 {
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Err(VulkanError::Vk(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE));
        }

        let mut host_props = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: `host_ptr` is aligned and committed for `byte_len` bytes per caller contract.
        if let Err(e) = unsafe {
            (ext_host.fp().get_memory_host_pointer_properties_ext)(
                self.device.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                host_ptr as *const core::ffi::c_void,
                &raw mut host_props,
            )
            .result()
        } {
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Err(e.into());
        }

        let compatible = reqs.memory_type_bits & host_props.memory_type_bits;
        if compatible == 0 {
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Err(VulkanError::Vk(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE));
        }

        let mem_props = &self.mem_props;
        let mut chosen_type: Option<u32> = None;
        let mut best_score = 0u32;
        for idx in 0..mem_props.memory_type_count {
            if (compatible & (1u32 << idx)) == 0 {
                continue;
            }
            let flags = mem_props.memory_types[idx as usize].property_flags;
            let mut score = 1u32;
            if flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT) {
                score += 4;
            }
            if flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                score += 8;
            }
            if flags.contains(vk::MemoryPropertyFlags::HOST_CACHED) {
                score += 2;
            }
            if score > best_score {
                best_score = score;
                chosen_type = Some(idx);
            }
        }
        let Some(memory_type_index) = chosen_type else {
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Err(VulkanError::Vk(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE));
        };

        let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
            .host_pointer(host_ptr as *mut core::ffi::c_void);
        let mut alloc_flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(byte_len as u64)
            .memory_type_index(memory_type_index)
            .push_next(&mut import_info);
        if self.buffer_device_address_supported() {
            alloc_info = alloc_info.push_next(&mut alloc_flags);
        }
        // SAFETY: `host_ptr..+byte_len` is committed, aligned, and outlives the buffer.
        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e.into());
            }
        };
        // SAFETY: `memory` satisfies `reqs` for `buffer`.
        if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            return Err(e.into());
        }
        Ok((buffer, memory))
    }

    /// Create a host sampler with the given filters and address mode (a minimal
    /// mapping used by the internal `draw_texture` blit; the GAL sampler builds a
    /// full `SamplerCreateInfo` and uses [`create_sampler_from`](Self::create_sampler_from)).
    pub(crate) fn create_sampler(
        &self,
        mag: vk::Filter,
        min: vk::Filter,
        address: vk::SamplerAddressMode,
    ) -> Result<vk::Sampler, VulkanError> {
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(mag)
            .min_filter(min)
            .address_mode_u(address)
            .address_mode_v(address)
            .address_mode_w(address)
            .max_lod(vk::LOD_CLAMP_NONE);
        self.create_sampler_from(&info)
    }

    /// Create or share a refcounted `vk::Sampler` keyed by its exact state so
    /// thousands of identical guest sampler descriptors share one Vulkan object.
    pub(crate) fn acquire_cached_sampler(
        &self,
        key: SamplerCacheKey,
        info: &vk::SamplerCreateInfo,
    ) -> Result<vk::Sampler, VulkanError> {
        {
            let mut cache = self.sampler_cache.lock();
            if let Some((sampler, ref_count)) = cache.get_mut(&key) {
                *ref_count += 1;
                return Ok(*sampler);
            }
        }
        let sampler = self.create_sampler_from(info)?;
        let existing = {
            let mut cache = self.sampler_cache.lock();
            if let Some((existing, ref_count)) = cache.get_mut(&key) {
                *ref_count += 1;
                Some(*existing)
            } else {
                cache.insert(key, (sampler, 1));
                None
            }
        };
        if let Some(out) = existing {
            self.destroy_sampler(sampler);
            return Ok(out);
        }
        Ok(sampler)
    }

    /// Decrement the refcount for a cached `vk::Sampler`. Keeps up to 2,048
    /// unique samplers resident across ring-buffer TSC overwrites so repeated
    /// sampler binds never thrash `vkCreateSampler`/`vkDestroySampler`, bump
    /// `live_handles_gen`, or evict persistent descriptor sets (all cached
    /// samplers are destroyed cleanly in `VulkanDevice::drop`).
    pub(crate) fn release_cached_sampler(&self, key: SamplerCacheKey) {
        const SAMPLER_CACHE_RESIDENT_CAP: usize = 2048;
        let destroy = {
            let mut cache = self.sampler_cache.lock();
            if let Some((_, ref_count)) = cache.get_mut(&key) {
                *ref_count = ref_count.saturating_sub(1);
                if *ref_count == 0 && cache.len() > SAMPLER_CACHE_RESIDENT_CAP {
                    cache.remove(&key).map(|(sampler, _)| sampler)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(sampler) = destroy {
            self.defer_drop(crate::cb_pool::DeferredResource::Sampler(sampler), 0);
        }
    }

    /// Create a host sampler from a fully-built `vk::SamplerCreateInfo` (the GAL
    /// `Sampler` maps the whole `SamplerCreateInfo` and calls this).
    pub(crate) fn create_sampler_from(
        &self,
        info: &vk::SamplerCreateInfo,
    ) -> Result<vk::Sampler, VulkanError> {
        // SAFETY: valid create info; the sampler is owned by the caller.
        let sampler = unsafe { self.device.create_sampler(info, None) }?;
        self.live_handles.lock().samplers.insert(sampler.as_raw());
        Ok(sampler)
    }

    /// Destroy a host sampler.
    pub(crate) fn destroy_sampler(&self, sampler: vk::Sampler) {
        self.live_handles.lock().samplers.remove(&sampler.as_raw());
        // SAFETY: `sampler` was created by this device and is destroyed once.
        unsafe { self.device.destroy_sampler(sampler, None) };
    }

    /// Create a shader module from SPIR-V words.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if the SPIR-V is rejected by the driver.
    pub(crate) fn create_shader_module(
        &self,
        spirv: &[u32],
    ) -> Result<vk::ShaderModule, VulkanError> {
        let info = vk::ShaderModuleCreateInfo::default().code(spirv);
        // SAFETY: valid create info; the module is owned by the caller.
        let module = unsafe { self.device.create_shader_module(&info, None) }?;
        crate::pipeline_cache::record_pre_compile_shader_module(module, spirv);
        Ok(module)
    }

    /// Destroy a shader module.
    pub(crate) fn destroy_shader_module(&self, module: vk::ShaderModule) {
        crate::pipeline_cache::forget_pre_compile_shader_module(module);
        // SAFETY: `module` was created by this device and is destroyed once.
        unsafe { self.device.destroy_shader_module(module, None) };
    }

    /// Destroy a buffer and free its allocation.
    pub(crate) fn destroy_buffer_alloc(
        &self,
        buffer: vk::Buffer,
        allocation: crate::memory::Allocation,
    ) {
        let sampled = allocation.is_sampled_vram();
        let spilled = allocation.is_spilled();
        if sampled {
            self.release_sampled_vram_bytes(allocation.size());
        }
        if spilled {
            self.release_spilled_bytes(allocation.size());
        }
        if !sampled && !spilled {
            self.release_routed_allocation(&allocation);
        }
        self.destroy_cached_buffer_views_for_buffer(buffer);
        // SAFETY: `buffer` created by this device, destroyed once.
        unsafe { self.device.destroy_buffer(buffer, None) };
        if let Some(allocator) = self.allocator.as_ref() {
            let _ = allocator.lock().expect("lock").free(allocation);
        }
    }

    /// Record a render pass that clears `image`, copy it into `buffer`, submit,
    /// and wait for completion. Helper for [`clear_and_read_back`], which holds
    /// the recorder lock.
    fn record_and_submit_clear(
        &self,
        image: vk::Image,
        buffer: vk::Buffer,
        width: u32,
        height: u32,
        clear_color: [f32; 4],
    ) -> Result<(), VulkanError> {
        let device = &self.device;
        let subresource = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);

        // Image view + render pass (clear -> store, ending in TRANSFER_SRC).
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(subresource);
        // SAFETY: valid create info; destroyed below.
        let view = unsafe { device.create_image_view(&view_info, None) }?;

        let attachment = vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        let attachments = [attachment];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)];
        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpass);
        // SAFETY: valid create info; destroyed below.
        let render_pass = unsafe { device.create_render_pass(&rp_info, None) }?;

        let views = [view];
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&views)
            .width(width)
            .height(height)
            .layers(1);
        // SAFETY: valid create info; destroyed below.
        let framebuffer = unsafe { device.create_framebuffer(&fb_info, None) }?;

        // Command pool + buffer.
        let pool_info =
            vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family_index);
        // SAFETY: valid create info; destroyed below.
        let pool = unsafe { device.create_command_pool(&pool_info, None) }?;
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: valid allocate info.
        let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }?[0];

        let clear = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: clear_color,
            },
        };
        let clear_values = [clear];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .clear_values(&clear_values);

        let copy = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        let copies = [copy];

        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);

        // SAFETY: single-threaded recording into a freshly allocated command
        // buffer; the render pass clears the image (ending in TRANSFER_SRC) and
        // we then copy it to the host-visible buffer.
        unsafe {
            device.begin_command_buffer(cmd, &begin)?;
            device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            device.cmd_end_render_pass(cmd);
            device.cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &copies,
            );
            device.end_command_buffer(cmd)?;
        }

        // SAFETY: valid create info; destroyed below.
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        // SAFETY: the command buffer is fully recorded; we wait on `fence`.
        let submit_result = unsafe {
            device
                .queue_submit(self.queue, &submit, fence)
                .and_then(|()| device.wait_for_fences(&[fence], true, u64::MAX))
        };

        // SAFETY: the queue is idle once the fence signals; every object was
        // created above and is destroyed exactly once.
        unsafe {
            device.destroy_fence(fence, None);
            device.destroy_command_pool(pool, None);
            device.destroy_framebuffer(framebuffer, None);
            device.destroy_render_pass(render_pass, None);
            device.destroy_image_view(view, None);
        }

        submit_result.map_err(Into::into)
    }
}

impl VulkanDevice {
    /// Tear down a lost device: save the pipeline caches, which do not need the GPU, and
    /// leave everything else to the end of the process. Nothing on the GPU can be used
    /// again, and the NVIDIA driver was seen to crash on the way out after a hang.
    fn abandon(&mut self) {
        tracing::warn!("the Vulkan device was lost; leaking it at shutdown");
        self.driver_cache.save_at_exit();
        self.recorder.lock().abandon();
        // Its blocks are freed when it is dropped.
        std::mem::forget(self.allocator.take());
        std::mem::forget(self.entry.clone());
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        // 0. Join background worker threads before destroying any Vulkan handles.
        //    Queued compiles are dropped; ones already running are kept, so that
        //    their result still makes it into `vulkan_pso.bin`.
        let prewarm_idle = self.stop_prewarm(PREWARM_DRAIN_TIMEOUT);
        self.pso_cache.lock().cancel_queued_compiles();
        if let Some(mut pool) = self.sync_gpl_worker.take() {
            pool.shutdown();
        }
        if let Some(mut pool) = self.worker_pool.take() {
            pool.shutdown();
        }
        if self.is_device_lost() {
            self.abandon();
            return;
        }
        // 1. Drain all in-flight command buffers and reclaim deferred drops.
        self.recorder.lock().destroy(self);
        if let Some(checkpoints) = self.checkpoints.take() {
            // SAFETY: all GPU work completed in `recorder.destroy` and all worker
            // threads were joined above.
            unsafe { checkpoints.destroy(&self.device) };
        }
        if self.timeline_sem != vk::Semaphore::null() {
            // SAFETY: all GPU work completed in `recorder.destroy`.
            unsafe { self.device.destroy_semaphore(self.timeline_sem, None) };
        }
        if self.sparse_timeline_sem != vk::Semaphore::null() {
            let _ = self.wait_idle();
            // SAFETY: the device is idle.
            unsafe {
                self.device
                    .destroy_semaphore(self.sparse_timeline_sem, None);
            };
        }
        let readback = self.buffer_readback.lock().take();
        if let Some(readback) = readback {
            // SAFETY: every readback was waited on before its call returned.
            unsafe {
                self.device.destroy_fence(readback.fence, None);
                self.device.destroy_command_pool(readback.pool, None);
            }
            if let Some((buf, alloc, _)) = readback.staging {
                self.destroy_buffer_alloc(buf, alloc);
            }
        }
        let image_staging = self.image_readback_staging.lock().take();
        if let Some((buf, alloc, _)) = image_staging {
            self.destroy_buffer_alloc(buf, alloc);
        }
        // 2. Destroy cached pipelines, layouts, framebuffers, render passes, and samplers.
        let msaa_copy = self.msaa_copy.lock().take();
        if let Some(mut msaa_copy) = msaa_copy {
            msaa_copy.destroy(self);
        }
        self.pso_cache().destroy(self);
        if prewarm_idle {
            self.layout_cache.lock().destroy(self);
        }
        self.rp_cache.lock().destroy(self);
        for (_, (sampler, _)) in self.sampler_cache.lock().drain() {
            self.destroy_sampler(sampler);
        }
        let cached_views = self.buffer_view_cache.lock().drain_all();
        for view in cached_views {
            // SAFETY: all GPU work completed in `recorder.destroy` above.
            unsafe { self.device.destroy_buffer_view(view, None) };
        }
        // 3. Destroy fallback dummy resources while the allocator is still live.
        if let Some(allocator) = self.allocator.as_ref() {
            self.dummy.destroy(&self.device, allocator);
        }
        // 4. Persist `vulkan_pso.bin` before teardown.
        self.driver_cache.save_at_exit();
        // 5. The allocator must be dropped before the device it allocated from.
        self.allocator = None;
        if !prewarm_idle {
            // The driver is stuck in a very long compile. Leave it the device, the
            // caches, the layouts, and the loaded driver library instead of delaying
            // exit any further.
            tracing::warn!("prewarm pipeline still compiling at shutdown; leaking the device");
            std::mem::forget(self.entry.clone());
            return;
        }
        // SAFETY: GPU is completely idle and all child objects are destroyed.
        unsafe {
            self.driver_cache.destroy();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Build a color-image layout-transition barrier for the supported transitions
/// (`UNDEFINED -> TRANSFER_DST`, `TRANSFER_DST -> TRANSFER_SRC`).
fn image_barrier(
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) -> vk::ImageMemoryBarrier<'static> {
    let (src_access, dst_access) = match (old, new) {
        (vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL) => {
            (vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE)
        }
        (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL) => (
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        ),
        _ => (vk::AccessFlags::empty(), vk::AccessFlags::empty()),
    };
    vk::ImageMemoryBarrier::default()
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
        .dst_access_mask(dst_access)
}

/// A conservative color-image layout-transition barrier for any old/new layout
/// (over-synchronizes with `MEMORY_READ|MEMORY_WRITE` access; paired with the
/// stages chosen by [`cmd_barrier`]).
fn general_barrier(
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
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
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
}

/// A conservative depth/stencil-image layout-transition barrier for `aspect`
/// (mirrors [`general_barrier`] but for non-color aspects; paired with the stages
/// chosen by [`cmd_barrier`]).
#[cfg(test)]
fn depth_stencil_barrier(
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    aspect: vk::ImageAspectFlags,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .level_count(1)
                .layer_count(1),
        )
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
}

/// A sampled-texture binding for a draw: the GLSL `set=0` binding index, the
/// source image (sampled in its `GENERAL` layout), and the sampler.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct SampledTexture {
    pub binding: u32,
    pub image: vk::Image,
    pub sampler: vk::Sampler,
}

/// A uniform-buffer binding for a draw: the `set=0` binding index and the buffer
/// range bound there as a `UNIFORM_BUFFER` descriptor.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct UniformBufferBinding {
    pub binding: u32,
    pub buffer: vk::Buffer,
    pub offset: vk::DeviceSize,
    pub range: vk::DeviceSize,
}

/// A storage-image binding for a draw: the `set=0` binding index and the image
/// bound there as a `STORAGE_IMAGE` descriptor (load/store in `GENERAL`).
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct StorageImage {
    pub binding: u32,
    pub image: vk::Image,
}

/// A buffer-texture binding for a draw: the `set=0` binding index and the texel
/// `VkBufferView` bound there as a `UNIFORM_TEXEL_BUFFER` (a `samplerBuffer`).
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct TexelBuffer {
    pub binding: u32,
    pub view: vk::BufferView,
}

/// Input-assembly state applied to a draw's graphics pipeline. The GAL pipeline
/// records these from `set_primitive_topology`/`set_primitive_restart`; the render
/// core feeds them to `VkPipelineInputAssemblyStateCreateInfo`.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct InputAssembly {
    /// How vertices are assembled into primitives.
    pub topology: vk::PrimitiveTopology,
    /// Whether the index-buffer max value restarts the primitive (strip/fan
    /// topologies only). Vulkan uses the fixed type-max restart index.
    pub primitive_restart: bool,
}

#[cfg(test)]
impl Default for InputAssembly {
    /// The render core's historical fixed state: a triangle list, no restart.
    fn default() -> Self {
        Self {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            primitive_restart: false,
        }
    }
}

/// Depth bias (polygon offset) parameters recorded from `set_depth_bias`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DepthBias {
    /// Constant depth bias (Vulkan `depthBiasConstantFactor`; the GAL `units`).
    pub constant_factor: f32,
    /// The maximum (or minimum) depth bias magnitude (`depthBiasClamp`).
    pub clamp: f32,
    /// Slope-scaled depth bias (`depthBiasSlopeFactor`; the GAL `factor`).
    pub slope_factor: f32,
}

/// Fixed-function rasterization state applied to a draw's graphics pipeline.
/// The GAL pipeline records these from `set_face_culling`/`set_front_face`/
/// `set_rasterizer_discard`/`set_depth_bias`; the render core feeds them to
/// `VkPipelineRasterizationStateCreateInfo`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RasterizerState {
    /// Which faces to cull (`NONE` disables culling).
    pub cull_mode: vk::CullModeFlags,
    /// The winding that defines a front face.
    pub front_face: vk::FrontFace,
    /// Discard all primitives before rasterization (no fragments produced).
    pub discard: bool,
    /// How polygons are rasterized (`FILL`/`LINE`/`POINT`). Non-`FILL` modes need
    /// the `fillModeNonSolid` device feature (the render core gates on it).
    pub polygon_mode: vk::PolygonMode,
    /// Rasterized line width. Values greater than 1 need the `wideLines` device
    /// feature (the render core gates on it).
    pub line_width: f32,
    /// Whether to use the `[-1, 1]` clip depth range (`set_depth_mode`). Needs
    /// `VK_EXT_depth_clip_control`; otherwise the native `[0, 1]` range is used.
    /// Defaults to `true` (`[-1, 1]`), matching the C# `PipelineState.Initialize`
    /// (`DepthMode = true`) -- the Switch/NVN OpenGL-style clip space.
    pub negative_one_to_one: bool,
    /// Whether to clamp fragment depth to the viewport range instead of clipping
    /// against the near/far planes (`depthClampEnable`).
    pub depth_clamp: bool,
    /// Depth bias (polygon offset), or `None` to disable it.
    pub depth_bias: Option<DepthBias>,
}

impl Default for RasterizerState {
    /// The render core's historical fixed state: no culling, counter-clockwise
    /// front faces, rasterization enabled, no depth bias.
    fn default() -> Self {
        Self {
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            discard: false,
            polygon_mode: vk::PolygonMode::FILL,
            line_width: 1.0,
            negative_one_to_one: true,
            depth_clamp: false,
            depth_bias: None,
        }
    }
}

/// Fixed-function blend state applied to a draw's single bound colour target.
/// The GAL pipeline records this from `set_blend_state` (mapping the GAL blend
/// factors/ops to Vulkan); the render core feeds it to the draw pipeline's
/// `VkPipelineColorBlendAttachmentState` and `blendConstants`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlendState {
    /// Whether blending is enabled (else the fragment colour is written as-is).
    pub enable: bool,
    /// Source/destination factors and operation for the colour channels.
    pub src_color: vk::BlendFactor,
    pub dst_color: vk::BlendFactor,
    pub color_op: vk::BlendOp,
    /// Source/destination factors and operation for the alpha channel.
    pub src_alpha: vk::BlendFactor,
    pub dst_alpha: vk::BlendFactor,
    pub alpha_op: vk::BlendOp,
    /// The constant colour used by the `CONSTANT_*` blend factors.
    pub constant: [f32; 4],
    /// Which colour channels the draw may write (`set_render_target_color_masks`).
    pub write_mask: vk::ColorComponentFlags,
    /// Whether a logic op replaces blending for this draw (`set_logic_op_state`).
    /// When enabled, blending is ignored for all attachments (Vulkan rule).
    #[cfg(test)]
    pub logic_op_enable: bool,
    /// The bitwise logic op applied between source and destination colour.
    #[cfg(test)]
    pub logic_op: vk::LogicOp,
}

impl Default for BlendState {
    /// The render core's historical fixed state: blending disabled (the source
    /// colour overwrites the target), with passthrough `src*1 + dst*0` factors and
    /// all colour channels writable, no logic op.
    fn default() -> Self {
        Self {
            enable: false,
            src_color: vk::BlendFactor::ONE,
            dst_color: vk::BlendFactor::ZERO,
            color_op: vk::BlendOp::ADD,
            src_alpha: vk::BlendFactor::ONE,
            dst_alpha: vk::BlendFactor::ZERO,
            alpha_op: vk::BlendOp::ADD,
            constant: [0.0; 4],
            write_mask: vk::ColorComponentFlags::RGBA,
            #[cfg(test)]
            logic_op_enable: false,
            #[cfg(test)]
            logic_op: vk::LogicOp::COPY,
        }
    }
}

/// Fixed-function depth/stencil-test state applied to an indexed draw's pipeline.
/// The GAL pipeline records this from `set_depth_test`/`set_stencil_test`; the
/// indexed render core attaches a transient depth+stencil buffer and feeds this to
/// `VkPipelineDepthStencilStateCreateInfo`. The per-face stencil op/compare masks
/// and reference are baked into the `vk::StencilOpState`s (the render core uses no
/// dynamic state).
#[derive(Clone, Copy, Debug)]
pub(crate) struct DepthStencilState {
    /// Whether the depth test runs (else fragments are not depth-tested).
    pub depth_test: bool,
    /// Whether passing fragments write their depth.
    pub depth_write: bool,
    /// The depth comparison function.
    pub depth_compare: vk::CompareOp,
    /// Whether the stencil test runs.
    pub stencil_test: bool,
    /// Front/back-face stencil ops, compare/write masks, and reference.
    pub stencil_front: vk::StencilOpState,
    pub stencil_back: vk::StencilOpState,
}

impl Default for DepthStencilState {
    /// The render core's historical fixed state: depth and stencil testing
    /// disabled (every fragment passes, no depth/stencil writes), matching a draw
    /// with no depth/stencil buffer.
    fn default() -> Self {
        Self {
            depth_test: false,
            depth_write: false,
            depth_compare: vk::CompareOp::ALWAYS,
            stencil_test: false,
            stencil_front: vk::StencilOpState::default(),
            stencil_back: vk::StencilOpState::default(),
        }
    }
}

/// A full-image color buffer<->image copy region.
fn region_full(width: u32, height: u32) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
}

/// Every shader stage that can access an image.
fn shader_stages() -> vk::PipelineStageFlags {
    vk::PipelineStageFlags::VERTEX_SHADER
        | vk::PipelineStageFlags::TESSELLATION_CONTROL_SHADER
        | vk::PipelineStageFlags::TESSELLATION_EVALUATION_SHADER
        | vk::PipelineStageFlags::GEOMETRY_SHADER
        | vk::PipelineStageFlags::FRAGMENT_SHADER
        | vk::PipelineStageFlags::COMPUTE_SHADER
}

/// Pipeline stages that can access an image of `aspect`: shaders, transfers, and
/// the attachment stages of that kind of image. Vertex fetch and indirect reads
/// are left out, so image barriers do not hold them up.
pub(crate) fn image_access_stages(aspect: vk::ImageAspectFlags) -> vk::PipelineStageFlags {
    let mut stages = shader_stages() | vk::PipelineStageFlags::TRANSFER;
    if aspect.contains(vk::ImageAspectFlags::COLOR) {
        stages |= vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
    }
    if aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        stages |= vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
    }
    stages
}

/// Record a pipeline barrier for `barrier`, with stages derived from its image
/// aspect and layouts (`TRANSFER_*` layouts are only accessed by transfers).
///
/// # Safety
///
/// `cmd` must be a command buffer in the recording state on `device`.
unsafe fn cmd_barrier(device: &Device, cmd: vk::CommandBuffer, barrier: &vk::ImageMemoryBarrier) {
    #[cfg(test)]
    note_barrier(barrier.old_layout, barrier.new_layout);
    let stages_for = |layout: vk::ImageLayout| match layout {
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL | vk::ImageLayout::TRANSFER_DST_OPTIMAL => {
            vk::PipelineStageFlags::TRANSFER
        }
        _ => image_access_stages(barrier.subresource_range.aspect_mask),
    };
    // SAFETY: per the function contract, `cmd` is recording.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            stages_for(barrier.old_layout),
            stages_for(barrier.new_layout),
            vk::DependencyFlags::empty(),
            &[],
            &[],
            std::slice::from_ref(barrier),
        );
    }
}

#[cfg(test)]
thread_local! {
    /// Number of barriers to `GENERAL` that image operations of this thread recorded.
    pub(crate) static BARRIERS_TO_GENERAL: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };

    /// Old and new layout of the barriers that image operations of this thread recorded
    /// since [`take_barrier_trace`]. Those of render passes and blits are not included.
    static BARRIER_TRACE: std::cell::RefCell<Vec<(vk::ImageLayout, vk::ImageLayout)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Take the contents of [`BARRIER_TRACE`].
#[cfg(test)]
pub(crate) fn take_barrier_trace() -> Vec<(vk::ImageLayout, vk::ImageLayout)> {
    BARRIER_TRACE.take()
}

/// Note a barrier in [`BARRIERS_TO_GENERAL`] and [`BARRIER_TRACE`].
#[cfg(test)]
pub(crate) fn note_barrier(old_layout: vk::ImageLayout, new_layout: vk::ImageLayout) {
    if new_layout == vk::ImageLayout::GENERAL {
        BARRIERS_TO_GENERAL.set(BARRIERS_TO_GENERAL.get() + 1);
    }
    BARRIER_TRACE.with_borrow_mut(|trace| trace.push((old_layout, new_layout)));
}

/// The range of the single subresource `(level, layer)`.
fn single_subresource(
    aspect: vk::ImageAspectFlags,
    level: u32,
    layer: u32,
) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .base_mip_level(level)
        .level_count(1)
        .base_array_layer(layer)
        .layer_count(1)
}

/// The stages and accesses that can use an image of `aspect` once it is in `layout`.
fn next_image_use(
    layout: vk::ImageLayout,
    aspect: vk::ImageAspectFlags,
) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    if layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
        (shader_stages(), vk::AccessFlags::SHADER_READ)
    } else {
        crate::texture::layout_stage_and_access(layout, aspect, false)
    }
}

/// The barrier that ends a transfer on `range` of `image`, and the stages that can use
/// the image next. It goes straight from `transfer_layout` to `final_layout`, since a
/// detour through `GENERAL` makes some GPUs decompress the image.
fn final_barrier(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    transfer_layout: vk::ImageLayout,
    final_layout: vk::ImageLayout,
) -> (vk::ImageMemoryBarrier<'static>, vk::PipelineStageFlags) {
    debug_assert_ne!(final_layout, vk::ImageLayout::UNDEFINED);
    #[cfg(test)]
    note_barrier(transfer_layout, final_layout);
    let (stages, dst_access) = next_image_use(final_layout, range.aspect_mask);
    let src_access = if transfer_layout == vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
        vk::AccessFlags::TRANSFER_READ
    } else {
        vk::AccessFlags::TRANSFER_WRITE
    };
    let barrier = vk::ImageMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .old_layout(transfer_layout)
        .new_layout(final_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range);
    (barrier, stages)
}

/// Record the [`final_barrier`]s of one transfer as a single pipeline barrier.
///
/// # Safety
///
/// `cmd` must be a command buffer in the recording state on `device`.
unsafe fn cmd_final_barriers<const N: usize>(
    device: &Device,
    cmd: vk::CommandBuffer,
    barriers: [(vk::ImageMemoryBarrier<'static>, vk::PipelineStageFlags); N],
) {
    let mut dst_stages = vk::PipelineStageFlags::empty();
    for (_, stages) in &barriers {
        dst_stages |= *stages;
    }
    // SAFETY: per the function contract, `cmd` is recording.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            dst_stages,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barriers.map(|(barrier, _)| barrier),
        );
    }
}

/// What [`VulkanDevice::alloc_upload_staging`] returns.
type UploadStaging = (
    vk::Buffer,
    u64,
    *mut u8,
    Option<(vk::Buffer, crate::memory::Allocation)>,
);

/// The commands of an upload to `range` of an image.
///
/// The image leaves its old layout right before the first copy, by when the staging memory
/// of that copy exists. An upload that runs out of memory thus leaves the image in the
/// layout that its [`ImageLayoutCell`] still has.
struct UploadTransition {
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    old_layout: vk::ImageLayout,
    final_layout: vk::ImageLayout,
    /// Whether the image was transitioned to `TRANSFER_DST_OPTIMAL`.
    begun: bool,
    /// Set if the upload executes ahead of the active command buffer.
    hoisted: Option<HoistedImageUpload>,
}

impl UploadTransition {
    /// Start an upload of `len` bytes of staging memory, including what aligning its parts
    /// takes. An open render pass ends, unless the upload can execute before it.
    fn start(
        device: &VulkanDevice,
        rec: &mut crate::cb_pool::CommandRecorder,
        image: &UploadImage,
        range: vk::ImageSubresourceRange,
        (old_layout, final_layout): (vk::ImageLayout, vk::ImageLayout),
        len: usize,
    ) -> Self {
        let aspect = range.aspect_mask;
        let hoisted = rec.try_hoist_image_upload(device, image, aspect, old_layout, len);
        if hoisted.is_none() {
            rec.end_render_pass_keep_mirrors(device, 7);
        }
        Self {
            image: image.image,
            range,
            old_layout,
            final_layout,
            begun: false,
            hoisted,
        }
    }

    /// The barrier that makes the image usable in `layout` after the last copy.
    fn leave_transfer(
        &self,
        layout: vk::ImageLayout,
    ) -> (vk::ImageMemoryBarrier<'static>, vk::PipelineStageFlags) {
        let transfer_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        final_barrier(self.image, self.range, transfer_layout, layout)
    }

    /// The transition to `TRANSFER_DST_OPTIMAL`, before the first copy only.
    fn enter_transfer(&mut self) -> Option<vk::ImageMemoryBarrier<'static>> {
        if std::mem::replace(&mut self.begun, true) {
            return None;
        }
        let src_access = self
            .hoisted
            .map_or(vk::AccessFlags::MEMORY_WRITE, |hoisted| hoisted.follows.1);
        Some(
            vk::ImageMemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(self.old_layout)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(self.image)
                .subresource_range(self.range),
        )
    }

    /// [`Self::enter_transfer`] in the prologue.
    fn enter_hoisted_transfer(
        &mut self,
        rec: &mut crate::cb_pool::CommandRecorder,
        hoisted: HoistedImageUpload,
    ) {
        if let Some(to_dst) = self.enter_transfer() {
            #[cfg(test)]
            note_barrier(to_dst.old_layout, to_dst.new_layout);
            let stages = (hoisted.follows.0, vk::PipelineStageFlags::TRANSFER);
            rec.push_hoisted_barrier(hoisted, &to_dst, stages);
        }
    }

    /// Copy `regions` of the image from the buffer `staging`, which has to stay alive until
    /// the current submission retires.
    fn copy(
        &mut self,
        device: &VulkanDevice,
        rec: &mut crate::cb_pool::CommandRecorder,
        staging: vk::Buffer,
        regions: &[vk::BufferImageCopy],
    ) -> Result<(), VulkanError> {
        if let Some(hoisted) = self.hoisted {
            self.enter_hoisted_transfer(rec, hoisted);
            rec.push_hoisted_copy(hoisted, staging, regions);
            return Ok(());
        }
        let (_, cmd) = rec.ensure_recording(device)?;
        // SAFETY: `cmd` is recording outside a render pass, since no render pass was begun
        // after `start`.
        unsafe {
            device.checkpoint(cmd, CheckpointKind::Copy, 0);
            if let Some(to_dst) = self.enter_transfer() {
                cmd_barrier(&device.device, cmd, &to_dst);
            }
            device.device.cmd_copy_buffer_to_image(
                cmd,
                staging,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                regions,
            );
        }
        Ok(())
    }

    /// Transition the image to its final layout, after the last copy.
    fn finish(
        mut self,
        device: &VulkanDevice,
        rec: &mut crate::cb_pool::CommandRecorder,
    ) -> Result<(), VulkanError> {
        if let Some(hoisted) = self.hoisted {
            self.enter_hoisted_transfer(rec, hoisted);
            let (to_final, dst_stages) = self.leave_transfer(self.final_layout);
            let stages = (vk::PipelineStageFlags::TRANSFER, dst_stages);
            rec.push_hoisted_barrier(hoisted, &to_final, stages);
            if self.final_layout != self.old_layout {
                rec.bump_layout_transition_gen();
            }
            return Ok(());
        }
        // The `defer_drop` of the last chunk may have submitted the command buffer.
        let (_, cmd) = rec.ensure_recording(device)?;
        // SAFETY: `cmd` is recording outside a render pass, since no render pass was begun
        // after `start`.
        unsafe {
            // Nothing was copied if all regions were empty.
            if let Some(to_dst) = self.enter_transfer() {
                cmd_barrier(&device.device, cmd, &to_dst);
            }
            let to_final = self.leave_transfer(self.final_layout);
            cmd_final_barriers(&device.device, cmd, [to_final]);
        }
        rec.note_command(device)
    }

    /// Return the image to its old layout, when the upload fails after its first copy.
    fn roll_back(&self, device: &VulkanDevice, rec: &mut crate::cb_pool::CommandRecorder) {
        if let Some(hoisted) = self.hoisted {
            rec.cancel_hoisted_upload(hoisted);
            return;
        }
        // Every layout can be treated as `UNDEFINED`, and nothing can be transitioned to it.
        if !self.begun || self.old_layout == vk::ImageLayout::UNDEFINED {
            return;
        }
        let Ok((_, cmd)) = rec.ensure_recording(device) else {
            return;
        };
        let to_old = self.leave_transfer(self.old_layout);
        // SAFETY: `cmd` is recording, and no render pass was begun since the first copy.
        unsafe { cmd_final_barriers(&device.device, cmd, [to_old]) };
    }
}

#[cfg(test)]
thread_local! {
    /// What the next present pass of this thread fails with.
    pub(crate) static PRESENT_FAILURE: std::cell::Cell<Option<vk::Result>> =
        const { std::cell::Cell::new(None) };
    /// What the next sparse image bind of this thread fails with.
    pub(crate) static SPARSE_BIND_FAILURE: std::cell::Cell<Option<vk::Result>> =
        const { std::cell::Cell::new(None) };
    /// Number of further staging allocations of chunked uploads of this thread that
    /// succeed, before one fails as if memory had run out.
    pub(crate) static UPLOAD_STAGING_BUDGET: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
}

/// Take one allocation from [`UPLOAD_STAGING_BUDGET`]. The one that fails resets it.
#[cfg(test)]
fn spend_upload_staging_budget() -> Result<(), VulkanError> {
    let budget = UPLOAD_STAGING_BUDGET.get();
    UPLOAD_STAGING_BUDGET.set(budget.and_then(|left| left.checked_sub(1)));
    if budget == Some(0) {
        return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY.into());
    }
    Ok(())
}

/// Decode a Vulkan device-name byte array into a `String`.
fn device_name(raw: &[c_char]) -> String {
    // SAFETY: Vulkan guarantees a NUL-terminated UTF-8 string in this array.
    let cstr = unsafe { CStr::from_ptr(raw.as_ptr()) };
    cstr.to_string_lossy().into_owned()
}

/// Copy `data` into a host-mapped allocation (a no-op if not mapped).
#[cfg(test)]
fn copy_into_mapped(alloc: &crate::memory::Allocation, data: &[u8]) {
    if let Some(ptr) = alloc.mapped_ptr() {
        // SAFETY: the allocation is host-mapped and sized for at least `data`.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.as_ptr().cast::<u8>(), data.len());
        }
    }
}

/// Whether `name` appears in an enumerated extension-properties list.
fn has_extension(list: &[vk::ExtensionProperties], name: &CStr) -> bool {
    list.iter()
        .any(|ext| ext.extension_name_as_c_str() == Ok(name))
}

#[cfg(test)]
mod tests {
    use super::VulkanDevice;

    #[test]
    fn low_vram_gpus_keep_few_prewarmed_pipelines() {
        use super::prewarm_live_caps;

        const MIB: u64 = 1024 * 1024;
        // Only discrete GPUs have memory types that are not in VRAM.
        const DISCRETE: u32 = 0b1;
        assert_eq!(prewarm_live_caps(4096 * MIB, DISCRETE), (512, 128));
        assert_eq!(prewarm_live_caps(4608 * MIB, DISCRETE), (512, 128));
        assert_eq!(prewarm_live_caps(4609 * MIB, DISCRETE), (512, 128));
        assert_eq!(prewarm_live_caps(6144 * MIB, DISCRETE), (512, 128));
        assert_eq!(prewarm_live_caps(6145 * MIB, DISCRETE), (2048, 1024));
        assert_eq!(prewarm_live_caps(2048 * MIB, 0), (2048, 1024), "unified");
        assert_eq!(prewarm_live_caps(0, DISCRETE), (2048, 1024), "unknown");
    }

    #[test]
    fn gpl_can_be_disabled_via_env() {
        use super::gpl_enabled_by_env;
        use std::ffi::OsStr;

        assert!(gpl_enabled_by_env(None));
        for (value, expected) in [
            ("1", true),
            ("true", true),
            ("TRUE", true),
            ("", true),
            ("maybe", true),
            ("0", false),
            ("false", false),
            ("FALSE", false),
            ("False", false),
        ] {
            assert_eq!(
                gpl_enabled_by_env(Some(OsStr::new(value))),
                expected,
                "{value}"
            );
        }
    }

    #[test]
    fn libraries_take_turns_on_nvidia_or_on_request() {
        use super::serializes_gpl;
        use std::ffi::OsStr;

        for (vendor_id, default) in [(0x10de, true), (0x1002, false), (0x8086, false)] {
            assert_eq!(serializes_gpl(vendor_id, None), default);
            for (value, expected) in [
                ("1", true),
                ("true", true),
                ("0", false),
                ("false", false),
                ("", default),
                ("maybe", default),
            ] {
                let requested = Some(OsStr::new(value));
                assert_eq!(serializes_gpl(vendor_id, requested), expected, "{value}");
            }
        }
    }

    #[test]
    fn intel_linux_disables_native_astc_by_default_with_env_override() {
        use super::allow_native_astc;
        use std::ffi::OsStr;

        const INTEL: u32 = 0x8086;
        assert_eq!(allow_native_astc(INTEL, None), !cfg!(target_os = "linux"));
        assert!(allow_native_astc(0x10de, None));
        assert!(allow_native_astc(0x1002, None));
        assert!(allow_native_astc(0x106b, None));

        let (one, zero) = (Some(OsStr::new("1")), Some(OsStr::new("0")));
        for vendor in [INTEL, 0x10de, 0x1002, 0x106b] {
            assert!(!allow_native_astc(vendor, one));
            assert!(allow_native_astc(vendor, zero));
        }
    }

    #[test]
    fn demote_is_off_by_default_only_for_the_slow_compiler() {
        use super::{demote_override, has_slow_compiler, uses_demote};
        use std::ffi::OsStr;

        const INTEL: u32 = 0x8086;
        assert_eq!(has_slow_compiler(INTEL), cfg!(target_os = "windows"));
        assert!(!has_slow_compiler(0x10de), "NVIDIA");
        assert!(!has_slow_compiler(0x1002), "AMD");

        let (one, zero) = (Some(OsStr::new("1")), Some(OsStr::new("0")));
        for (no_demote, force_demote, requested) in [
            (None, None, None),
            (zero, zero, None),
            (one, None, Some(false)),
            (None, one, Some(true)),
            (one, one, Some(false)),
        ] {
            assert_eq!(demote_override(no_demote, force_demote), requested);
        }

        for slow_compiler in [false, true] {
            assert_eq!(uses_demote(true, slow_compiler, None), !slow_compiler);
            assert!(!uses_demote(true, slow_compiler, Some(false)));
            assert!(uses_demote(true, slow_compiler, Some(true)));
            for requested in [None, Some(false), Some(true)] {
                assert!(!uses_demote(false, slow_compiler, requested), "unsupported");
            }
        }
    }

    #[test]
    fn gather_bias_precision_can_be_overridden() {
        use super::gather_bias_precision;

        assert_eq!(gather_bias_precision(None, 8), 8);
        assert_eq!(gather_bias_precision(Some("0"), 8), 0);
        assert_eq!(gather_bias_precision(Some("6"), 0), 6);
        for invalid in ["", "-1", "256", "x"] {
            assert_eq!(gather_bias_precision(Some(invalid), 8), 8, "{invalid}");
        }
    }

    #[test]
    fn slow_compilers_and_small_cpus_take_turns() {
        use super::background_compile_gate;

        let limits_storms = |threads, slow_compiler| {
            background_compile_gate(threads, slow_compiler).map(|gate| gate.limits_storms())
        };
        assert_eq!(limits_storms(6, false), Some(false));
        assert_eq!(limits_storms(7, false), None);
        assert_eq!(limits_storms(4, true), Some(true));
        assert_eq!(limits_storms(20, true), Some(true));
    }

    #[test]
    fn unified_memory_budget_ends_before_the_ram_runs_out() {
        use super::{UNIFIED_RAM_RESERVE_MIB, unified_memory_budget_mib};
        use crate::driver_cache::VramPressure;

        const HEAP_MIB: u64 = 14_848;
        let budget = |used_mib, available_mib: u64| {
            unified_memory_budget_mib(used_mib, HEAP_MIB, Some(available_mib * 1024))
        };
        assert_eq!(budget(1000, 20_000), HEAP_MIB, "plenty of RAM");
        assert_eq!(budget(2000, 9000), 2000 + 9000 - UNIFIED_RAM_RESERVE_MIB);
        assert_eq!(budget(2000, 6144), 2000 + 6144 - UNIFIED_RAM_RESERVE_MIB);
        assert_eq!(budget(2000, 3000), 2000 + 1500, "half of it");
        assert_eq!(budget(2000, 1024), 2000 + 512);
        assert_eq!(budget(2000, 600), 2000 + 88);
        assert_eq!(budget(2000, 512), 2000, "nothing to spare");
        assert_eq!(budget(0, 0), 1, "0 stands for unknown");
        assert_eq!(budget(HEAP_MIB + 1, 9000), HEAP_MIB, "over budget");
        assert_eq!(unified_memory_budget_mib(2000, HEAP_MIB, None), HEAP_MIB);
        assert_eq!(unified_memory_budget_mib(0, 0, Some(1 << 20)), 0);
        // 8 GiB of RAM: up to 1.5 GiB stay available.
        let small =
            |available_mib: u64| unified_memory_budget_mib(500, 4096, Some(available_mib * 1024));
        assert_eq!(small(3500), 500 + 3500 - 1536);
        assert_eq!(small(2536), 500 + 1268);
        assert_eq!(small(1536), 500 + 768);
        assert_eq!(small(500), 500);

        // Memory is tight before less than 512 MiB of RAM are left.
        let pressure = VramPressure::new();
        for (available_mib, is_tight) in [(8000, false), (896, false), (895, true), (400, true)] {
            pressure.report_usage(4000, budget(4000, available_mib), 0);
            let now = std::time::Instant::now();
            assert_eq!(pressure.is_tight(now), is_tight, "{available_mib} MiB");
        }
    }

    #[test]
    fn unified_memory_budget_does_not_collapse_when_a_game_starts() {
        use super::unified_memory_budget_mib;
        use crate::driver_cache::VramPressure;

        const USED_MIB: u64 = 51;
        let pressure = VramPressure::new();
        let is_tight = |available_mib: u64| {
            let budget_mib =
                unified_memory_budget_mib(USED_MIB, 16_000, Some(available_mib * 1024));
            pressure.report_usage(USED_MIB, budget_mib, 0);
            (budget_mib, pressure.is_tight(std::time::Instant::now()))
        };
        assert_eq!(is_tight(2800), (USED_MIB + 1400, false));
        assert_eq!(is_tight(1024), (USED_MIB + 512, false));
        // The host is about to run out of memory.
        for available_mib in [512, 511, 100, 0] {
            assert_eq!(is_tight(available_mib), (USED_MIB, true));
        }
    }

    #[test]
    fn low_vram_gpus_share_smaller_blocks() {
        use super::shared_block_sizes;

        const MIB: u64 = 1024 * 1024;
        assert_eq!(shared_block_sizes(4096 * MIB, 4096), (8 * MIB, 8 * MIB));
        assert_eq!(shared_block_sizes(4608 * MIB, 4096), (8 * MIB, 8 * MIB));
        assert_eq!(shared_block_sizes(4096 * MIB, 4095), (16 * MIB, 8 * MIB));
        assert_eq!(shared_block_sizes(4609 * MIB, 4096), (16 * MIB, 8 * MIB));
        assert_eq!(shared_block_sizes(6144 * MIB, 4096), (16 * MIB, 8 * MIB));
        assert_eq!(shared_block_sizes(6145 * MIB, 4096), (64 * MIB, 32 * MIB));
        assert_eq!(shared_block_sizes(0, 4096), (64 * MIB, 32 * MIB), "unknown");
    }

    #[test]
    fn sampled_textures_leave_the_last_vram_to_render_targets() {
        use super::{
            RT_RESERVE_MIB, RT_RESERVE_MIN_TEXTURE_BYTES, rt_reserve_applies,
            rt_reserve_applies_for_image,
        };

        const MIB: u64 = 1024 * 1024;
        assert_eq!(RT_RESERVE_MIB, 240);
        assert_eq!(RT_RESERVE_MIN_TEXTURE_BYTES, 2 * MIB);

        // `>= 2 MiB` sampled textures route once projected headroom dips below `RT_RESERVE_MIB`.
        assert!(!rt_reserve_applies(
            2 * MIB,
            3294 - RT_RESERVE_MIB - 2,
            3294
        ));
        assert!(rt_reserve_applies(2 * MIB, 3294 - RT_RESERVE_MIB - 1, 3294));

        // `< 2 MiB` textures stay in VRAM until budget is reached.
        assert!(!rt_reserve_applies(2 * MIB - 1, 3293, 3294));
        assert!(rt_reserve_applies(2 * MIB - 1, 3294, 3294));
        assert!(!rt_reserve_applies(1, 3293, 3294));
        assert!(rt_reserve_applies(1, 3294, 3294));
        assert!(rt_reserve_applies(1, 3645, 3294));
        assert!(!rt_reserve_applies(64 * MIB, 3645, 0), "unknown budget");

        // Sparse 4 MiB slabs stay in VRAM when headroom exceeds `RT_RESERVE_MIB + 4 MiB`
        // (e.g. `3,082 / 3,363 MiB` -> `281 MiB` free).
        assert!(!rt_reserve_applies(4 * MIB, 3082, 3363));

        // Non-`proactive_routable` images (3D, STORAGE, attachment-capable) stay in
        // VRAM across the RT reserve and only route once genuinely at/over budget.
        assert!(!rt_reserve_applies_for_image(64 * MIB, 3200, 3367, false));
        assert!(!rt_reserve_applies_for_image(2 * MIB, 3366, 3367, false));
        assert!(rt_reserve_applies_for_image(2 * MIB, 3367, 3367, false));
        assert!(!rt_reserve_applies_for_image(64 * MIB, 3367, 0, false));
        assert!(rt_reserve_applies_for_image(
            2 * MIB,
            3367 - RT_RESERVE_MIB - 1,
            3367,
            true
        ));
    }

    #[test]
    fn huge_sampled_prefers_system_memory_respects_size_and_budget_thresholds() {
        use super::{
            HUGE_SAMPLED_TEXTURE_BYTES, MEDIUM_SAMPLED_TEXTURE_BYTES, RT_RESERVE_MIB,
            huge_sampled_prefers_system_memory, is_very_low_vram_discrete_config,
            rt_reserve_applies,
        };

        const MIB: u64 = 1024 * 1024;
        assert_eq!(HUGE_SAMPLED_TEXTURE_BYTES, 64 * MIB);
        assert_eq!(MEDIUM_SAMPLED_TEXTURE_BYTES, 32 * MIB);

        // Unknown budget never routes.
        assert!(!huge_sampled_prefers_system_memory(170 * MIB, 3200, 0));
        assert!(!huge_sampled_prefers_system_memory(64 * MIB, 0, 0));
        assert!(!huge_sampled_prefers_system_memory(32 * MIB, 3200, 0));

        // (a) `>= 64 MiB` pure read-only sampled arrays route unconditionally
        // whenever a VRAM budget is known so early huge arrays never force
        // later 1440p/4K render targets to spill out of VRAM.
        assert!(huge_sampled_prefers_system_memory(64 * MIB, 0, 3367));
        assert!(huge_sampled_prefers_system_memory(64 * MIB, 777, 3367));
        assert!(huge_sampled_prefers_system_memory(64 * MIB, 778, 3367));
        assert!(huge_sampled_prefers_system_memory(81 * MIB, 706, 3367));
        assert!(huge_sampled_prefers_system_memory(81 * MIB, 761, 3367));
        assert!(huge_sampled_prefers_system_memory(96 * MIB, 0, 4000));
        assert!(huge_sampled_prefers_system_memory(170 * MIB, 0, 3367));
        assert!(huge_sampled_prefers_system_memory(170 * MIB, 755, 3367));

        // (b) `>= 32 MiB` and `< 64 MiB` stay in VRAM at/below 75% budget and
        // route above 75% budget (`budget = 4000` -> 3000; `budget = 3367` -> 2525).
        assert!(!huge_sampled_prefers_system_memory(32 * MIB, 2968, 4000));
        assert!(huge_sampled_prefers_system_memory(32 * MIB, 2969, 4000));
        assert!(!huge_sampled_prefers_system_memory(32 * MIB, 2493, 3367));
        assert!(huge_sampled_prefers_system_memory(32 * MIB, 2494, 3367));
        assert!(!huge_sampled_prefers_system_memory(
            64 * MIB - 1,
            2462,
            3367
        ));
        assert!(huge_sampled_prefers_system_memory(64 * MIB - 1, 2463, 3367));
        assert!(huge_sampled_prefers_system_memory(63 * MIB, 3200, 3367));

        // (c) `< 32 MiB` stays out of Tier A/A2 and remains in VRAM below RT reserve.
        assert!(!huge_sampled_prefers_system_memory(
            32 * MIB - 1,
            3200,
            3367
        ));
        assert!(!huge_sampled_prefers_system_memory(16 * MIB, 3200, 3367));
        assert!(!huge_sampled_prefers_system_memory(8 * MIB, 3200, 3367));
        assert!(!rt_reserve_applies(
            8 * MIB,
            3367 - RT_RESERVE_MIB - 8,
            3367
        ));
        assert!(rt_reserve_applies(8 * MIB, 3367 - RT_RESERVE_MIB - 7, 3367));

        // (d) Gate restricts proactive routing to `<= 4.5 GiB` discrete GPUs;
        // `> 4.5 GiB` GPUs and integrated APUs (`non_device_local_type_mask == 0`) are unaffected.
        assert!(is_very_low_vram_discrete_config(4096 * MIB, 0x2));
        assert!(!is_very_low_vram_discrete_config(6144 * MIB, 0x2));
        assert!(!is_very_low_vram_discrete_config(8192 * MIB, 0x2));
        assert!(!is_very_low_vram_discrete_config(4096 * MIB, 0));
    }

    #[test]
    fn rt_reserve_applies_projects_request_size_to_prevent_overshoot() {
        use super::{RT_RESERVE_MIB, rt_reserve_applies};

        const MIB: u64 = 1024 * 1024;
        assert_eq!(RT_RESERVE_MIB, 240);
        // A 170 MiB request at 3153/3367 MiB projects 3153 + 170 + 240 = 3563 > 3367.
        assert!(rt_reserve_applies(170 * MIB, 3153, 3367));
        assert!(rt_reserve_applies(170 * MIB, 2958, 3367));
        assert!(!rt_reserve_applies(170 * MIB, 2957, 3367));
        // 4 MiB sparse slab projects its 4 MiB impact on top of RT_RESERVE_MIB.
        assert!(rt_reserve_applies(4 * MIB, 3124, 3367));
        assert!(!rt_reserve_applies(4 * MIB, 3123, 3367));
        // Small textures (< 2 MiB) stay in VRAM until budget is reached.
        assert!(!rt_reserve_applies(2 * MIB - 1, 3366, 3367));
        assert!(rt_reserve_applies(2 * MIB - 1, 3367, 3367));
        assert!(!rt_reserve_applies(170 * MIB, 4000, 0));
    }

    #[test]
    fn sampled_vram_cap_applies_bounds_readonly_sampled_textures() {
        use super::{
            SAMPLED_VRAM_CAP_MIN_TEXTURE_BYTES, SAMPLED_VRAM_CAP_PCT, sampled_vram_cap_applies,
        };

        const KIB: u64 = 1024;
        const MIB: u64 = 1024 * KIB;
        assert_eq!(SAMPLED_VRAM_CAP_PCT, 35);
        assert_eq!(SAMPLED_VRAM_CAP_MIN_TEXTURE_BYTES, 128 * KIB);

        // Enforce the 35% cap (`1,172.15 MiB` on `3,349 MiB` / `1,180.2 MiB` on
        // `3,372 MiB`) proactively before render targets allocate.
        assert!(!sampled_vram_cap_applies(10 * MIB, 1162 * MIB, 3349, true));
        assert!(sampled_vram_cap_applies(10 * MIB, 1163 * MIB, 3349, true));
        assert!(sampled_vram_cap_applies(128 * KIB, 1173 * MIB, 3349, true));
        assert!(!sampled_vram_cap_applies(16 * MIB, 1164 * MIB, 3372, true));
        assert!(sampled_vram_cap_applies(16 * MIB, 1165 * MIB, 3372, true));
        assert!(sampled_vram_cap_applies(16 * MIB, 1506 * MIB, 3347, true));

        // Exclusions: tiny `< 128 KiB`, non-`proactive_routable`, and unknown budget.
        assert!(!sampled_vram_cap_applies(
            128 * KIB - 1,
            2000 * MIB,
            3349,
            true
        ));
        assert!(!sampled_vram_cap_applies(16 * MIB, 2000 * MIB, 3349, false));
        assert!(!sampled_vram_cap_applies(16 * MIB, 2000 * MIB, 0, true));
    }

    #[test]
    fn proactive_routing_excludes_3d_storage_and_attachment_images() {
        use super::{image_allocation_name, is_proactively_routable_sampled_image};
        use ash::vk::{ImageType, ImageUsageFlags};

        const MIB: u64 = 1024 * 1024;
        const D2: ImageType = ImageType::TYPE_2D;
        let sampled_only = ImageUsageFlags::SAMPLED
            | ImageUsageFlags::TRANSFER_SRC
            | ImageUsageFlags::TRANSFER_DST;
        let color = sampled_only | ImageUsageFlags::COLOR_ATTACHMENT;

        let cases = [
            // Compressed formats (no `COLOR_ATTACHMENT`) are always proactively routable.
            (sampled_only, D2, 1, 1, false, true),
            (sampled_only, ImageType::TYPE_1D, 1, 1, false, true),
            // 3D volumetric, `STORAGE`, and `DEPTH_STENCIL_ATTACHMENT` are always excluded.
            (sampled_only, ImageType::TYPE_3D, 8, 16, true, false),
            (
                sampled_only | ImageUsageFlags::STORAGE,
                D2,
                8,
                16,
                true,
                false,
            ),
            (
                sampled_only | ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                D2,
                8,
                16,
                true,
                false,
            ),
            // Single-mip `COLOR_ATTACHMENT` stays in VRAM, including 2D-array shadow/tile
            // atlases like `1024x1024x256x1 R8Unorm` even when `layers > 6` or hinted.
            (color, D2, 1, 1, false, false),
            (color, D2, 1, 1, true, false),
            (color, D2, 1, 7, false, false),
            (color, D2, 1, 256, false, false),
            (color, D2, 1, 256, true, false),
            // Multi-level render targets within RT bounds (`levels <= 3`, `layers <= 6`, not hinted).
            (color, D2, 3, 6, false, false),
            // Mipmapped `COLOR_ATTACHMENT` read-only sampled assets ARE proactively routable.
            (color, D2, 4, 1, false, true),
            (color, D2, 2, 7, false, true),
            (color, D2, 2, 1, true, true),
            (color, D2, 2, 256, true, true),
        ];

        for (usage, image_type, levels, layers, is_sampler_hint, expected) in cases {
            let routable = is_proactively_routable_sampled_image(
                usage,
                image_type,
                levels,
                layers,
                is_sampler_hint,
            );
            assert_eq!(
                routable, expected,
                "usage={usage:?} type={image_type:?} levels={levels} layers={layers} hint={is_sampler_hint}"
            );
            if image_allocation_name(usage, image_type, levels, layers, 8 * MIB, is_sampler_hint)
                == "texture_rt"
            {
                assert!(!routable, "texture_rt must never be proactively routable");
            }
        }
    }

    #[test]
    fn only_images_that_look_like_render_targets_get_their_priority() {
        use super::image_allocation_name;
        use ash::vk::{ImageType, ImageUsageFlags};

        const MIB: u64 = 1024 * 1024;
        const RT: &str = "texture_rt";
        const SAMPLED: &str = "texture";
        const D2: ImageType = ImageType::TYPE_2D;
        let color = ImageUsageFlags::SAMPLED | ImageUsageFlags::COLOR_ATTACHMENT;
        let depth = ImageUsageFlags::SAMPLED | ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;

        assert_eq!(image_allocation_name(color, D2, 1, 1, 8 * MIB, false), RT);
        assert_eq!(image_allocation_name(color, D2, 3, 6, 2 * MIB, false), RT);
        for (image_type, levels, layers, size, is_sampler_hint) in [
            (D2, 1, 1, 8 * MIB, true),
            (D2, 4, 1, 8 * MIB, false),
            (D2, 1, 7, 8 * MIB, false),
            (D2, 1, 1, 2 * MIB - 1, false),
            (ImageType::TYPE_3D, 1, 1, 8 * MIB, false),
        ] {
            let name =
                image_allocation_name(color, image_type, levels, layers, size, is_sampler_hint);
            assert_eq!(name, SAMPLED, "{levels} levels, {layers} layers, {size}");
        }
        let sampled = ImageUsageFlags::SAMPLED;
        assert_eq!(
            image_allocation_name(sampled, D2, 1, 1, 8 * MIB, false),
            SAMPLED
        );
        // Nothing but drawing makes use of a depth format.
        assert_eq!(image_allocation_name(depth, D2, 1, 1, 4096, false), RT);
        assert_eq!(image_allocation_name(depth, D2, 11, 8, MIB, true), RT);
    }

    #[test]
    fn full_vram_is_left_to_render_targets() {
        use ash::vk;

        let Ok(mut dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        // SAFETY: `physical_device` came from `instance`.
        let props = unsafe {
            dev.instance
                .get_physical_device_memory_properties(dev.physical_device)
        };
        let types = &props.memory_types[..props.memory_type_count as usize];
        if dev.non_device_local_type_mask == 0 {
            // No separate VRAM: what the CPU can access stands in for system memory.
            for (i, ty) in types.iter().enumerate() {
                if ty
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                {
                    dev.non_device_local_type_mask |= 1 << i;
                }
            }
        }
        let system_types = dev.non_device_local_type_mask;
        let vram_type = (0..props.memory_type_count).find(|i| system_types & (1 << i) == 0);
        let (Some(vram_type), true) = (vram_type, dev.max_memory_allocation_count >= 4096) else {
            eprintln!("skipping: all memory types are alike, or too few allocations");
            return;
        };
        let in_system_memory = |allocation: &crate::memory::Allocation| {
            types.iter().enumerate().any(|(i, ty)| {
                system_types & (1 << i) != 0 && ty.property_flags == allocation.memory_properties()
            })
        };
        let create = |dev: &VulkanDevice, size, is_sampler_hint| {
            dev.create_image_2d_with_hint(
                size,
                size,
                1,
                vk::ImageType::TYPE_2D,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                1,
                1,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageCreateFlags::empty(),
                &[],
                is_sampler_hint,
                false,
            )
            .expect("image")
        };
        // A block with room for more. Nothing is left to free after this, so the usage
        // reported here stays cached.
        let first = create(&dev, 64, true);
        dev.reclaim_vram_nonblocking();
        dev.primary_vram_bytes = 4096 * 1024 * 1024;
        let later = std::time::Instant::now() + std::time::Duration::from_secs(3600);
        *dev.vram_budget_cache.lock() = (later, 3294, 3294);
        let free = dev.vram_suballocator_free_bytes();
        assert!(free > 0);

        let small = create(&dev, 64, true);
        assert!(!in_system_memory(&small.1));
        assert_eq!(small.1.memory(), first.1.memory());
        assert!(dev.vram_suballocator_free_bytes() < free);
        assert_eq!(dev.vram_spill_bytes(), 0);

        let target = create(&dev, 2048, false);
        assert!(!in_system_memory(&target.1));
        assert_eq!(dev.vram_spill_bytes(), 0);

        // `target` (16 MiB) legitimately invalidates `vram_budget_cache` and
        // bumps `vram_alloc_bytes_unseen`; re-establish the synthetic budget.
        dev.vram_alloc_bytes_unseen
            .store(0, std::sync::atomic::Ordering::Relaxed);
        *dev.vram_budget_cache.lock() = (later, 3294, 3294);
        let sampled = create(&dev, 2048, true);
        // SAFETY: `sampled.0` was just created on `dev`.
        let reqs = unsafe { dev.device.get_image_memory_requirements(sampled.0) };
        // Not every driver allows such images in system memory.
        let spilled = reqs.memory_type_bits & system_types != 0;
        assert_eq!(in_system_memory(&sampled.1), spilled);
        assert_eq!(sampled.1.is_spilled(), spilled);
        let spilled_bytes = if spilled { sampled.1.size() } else { 0 };
        assert_eq!(dev.vram_spill_bytes(), spilled_bytes);

        // Slabs of sparse textures too, but only while there is no VRAM for them.
        let slabs_spilled = |used_mib| {
            dev.vram_alloc_bytes_unseen
                .store(0, std::sync::atomic::Ordering::Relaxed);
            *dev.vram_budget_cache.lock() = (later, used_mib, 3294);
            let count = || {
                dev.vram_spill_count
                    .load(std::sync::atomic::Ordering::Relaxed)
            };
            let before = count();
            let fallback = dev.find_non_device_local_memory_type(u32::MAX);
            assert!(fallback.is_some());
            let slab = dev
                .allocate_sparse_memory_resilient(4 * 1024 * 1024, vram_type, fallback)
                .expect("slab");
            let delta = count() - before;
            if delta == 0 {
                assert_eq!(dev.sparse_vram_bytes(), 4 * 1024 * 1024);
            } else {
                assert_eq!(dev.sparse_vram_bytes(), 0);
            }
            // SAFETY: nothing was bound to the slab.
            unsafe { dev.free_sparse_memory(slab) };
            assert_eq!(dev.sparse_vram_bytes(), 0);
            delta
        };
        assert_eq!(slabs_spilled(3294 - super::RT_RESERVE_MIB - 4), 0);
        assert_eq!(slabs_spilled(3294 - super::RT_RESERVE_MIB - 3), 1);
        for (image, allocation) in [first, small, target, sampled] {
            dev.destroy_image_alloc(image, allocation);
        }
        assert_eq!(dev.vram_spill_bytes(), 0);
    }

    #[test]
    fn unused_graphics_libraries_go_as_soon_as_vram_gets_tight() {
        use crate::graphics_prewarm::GraphicsGplJob;
        use crate::pipeline_cache::{NonUabDescriptorLimits, PipelineLayoutKey};
        use crate::shaders::TRIANGLE_VERT_SPV;
        use ash::vk;
        use ryujinx_graphics_gal::ShaderStage;
        use std::time::{Duration, Instant};

        let Ok(mut dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !dev.graphics_prewarm.is_enabled() || !dev.memory_budget_supported() {
            eprintln!("skipping: no prewarmed libraries, or free VRAM is unknown");
            return;
        }
        let pipeline_layout = dev
            .layout_cache()
            .get_or_create(
                dev.device(),
                PipelineLayoutKey { sets: vec![vec![]] },
                false,
                false,
                false,
                0,
                NonUabDescriptorLimits::CONSERVATIVE,
            )
            .expect("layout")
            .pipeline_layout;
        let vertex = TRIANGLE_VERT_SPV.iter().flat_map(|w| w.to_le_bytes());
        let spirv = crate::program::CompressedSpirv::from_stages(&[(
            ShaderStage::Vertex,
            vertex.collect(),
        )]);
        let prewarm = |dev: &VulkanDevice, program_id| {
            dev.graphics_prewarm.compile_now(&GraphicsGplJob {
                program_id,
                pipeline_layout,
                spirv: spirv.clone(),
                samples: vk::SampleCountFlags::TYPE_1,
                has_tcs_tes: false,
                has_fragment: false,
                negative_one_to_one: true,
            });
            dev.graphics_prewarm.has_live_handles()
        };
        // Programs of other tests have small ids.
        if !prewarm(&dev, u64::MAX) {
            eprintln!("skipping: VRAM is tight to begin with");
            return;
        }

        // A sampled texture takes their place before it goes to system memory.
        let image = |dev: &VulkanDevice| {
            dev.create_image_2d_with_hint(
                2048,
                2048,
                1,
                vk::ImageType::TYPE_2D,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                1,
                1,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageCreateFlags::empty(),
                &[],
                true,
                false,
            )
            .expect("image")
        };
        let (mask, vram_bytes) = (dev.non_device_local_type_mask, dev.primary_vram_bytes);
        dev.non_device_local_type_mask = u32::MAX;
        dev.primary_vram_bytes = 4096 * 1024 * 1024;
        let later = Instant::now() + Duration::from_secs(3600);
        dev.vram_alloc_bytes_unseen
            .store(0, std::sync::atomic::Ordering::Relaxed);
        // Leave headroom above `RT_RESERVE_MIB` for a 2048x2048 RGBA8 image plus
        // any driver tiling/CCS padding (e.g. Intel ANV).
        *dev.vram_budget_cache.lock() = (later, 3294 - super::RT_RESERVE_MIB - 64, 3294);
        let roomy = image(&dev);
        assert!(dev.graphics_prewarm.has_live_handles());
        dev.vram_alloc_bytes_unseen
            .store(0, std::sync::atomic::Ordering::Relaxed);
        *dev.vram_budget_cache.lock() = (later, 3294, 3294);
        let tight = image(&dev);
        assert!(!dev.graphics_prewarm.has_live_handles());
        dev.non_device_local_type_mask = mask;
        dev.primary_vram_bytes = vram_bytes;
        for (image, allocation) in [roomy, tight] {
            dev.destroy_image_alloc(image, allocation);
        }

        // `vram_usage_mib` only trims under genuine severe VRAM pressure (<128 MiB free),
        // keeping warm prewarmed pipelines resident otherwise until explicit OOM trim.
        if !prewarm(&dev, u64::MAX - 1) {
            eprintln!("skipping: VRAM got tight meanwhile");
            return;
        }
        dev.driver_cache.vram().report_exhausted(Instant::now());
        dev.vram_budget_cache.lock().2 = 0;
        let (used_mib, budget_mib) = dev.vram_usage_mib();
        if budget_mib == 0 || used_mib.saturating_add(128) < budget_mib {
            assert!(dev.graphics_prewarm.has_live_handles());
            dev.trim_prewarmed_pipelines();
        }
        assert!(!dev.graphics_prewarm.has_live_handles());
    }

    #[test]
    fn vram_usage_is_queried_more_often_when_vram_runs_low() {
        use super::vram_usage_refresh;

        assert_eq!(vram_usage_refresh(3000, 3500).as_millis(), 250);
        assert_eq!(vram_usage_refresh(3116, 3500).as_millis(), 250);
        assert_eq!(vram_usage_refresh(3117, 3500).as_millis(), 50);
        assert_eq!(vram_usage_refresh(3600, 3500).as_millis(), 50);
    }

    #[test]
    fn brings_up_a_vulkan_device() {
        match VulkanDevice::new() {
            Ok(ctx) => {
                eprintln!("Vulkan device: {}", ctx.device_name());
                assert!(!ctx.device_name().is_empty(), "device has a name");
            }
            Err(e) => {
                // No Vulkan loader/device in this environment (e.g. minimal CI):
                // skip rather than fail.
                eprintln!("skipping: Vulkan unavailable: {e}");
            }
        }
    }

    #[test]
    fn checkpoints_are_recorded_only_on_request() {
        let Ok(plain) = VulkanDevice::create(false, false) else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        assert!(plain.checkpoints().is_none());
        drop(plain);

        let ctx = VulkanDevice::create(false, true).expect("device with checkpoints");
        let Some(checkpoints) = ctx.checkpoints() else {
            eprintln!("skipping: VK_NV_device_diagnostic_checkpoints unsupported");
            return;
        };
        // They must not get in the way of the work they describe.
        for color in [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]] {
            let submission_id = ctx.recorder().current_submission_id();
            let mut recorded = 0;
            ctx.one_time_submit(|_| recorded = checkpoints.recorded())
                .expect("submit");
            assert!(
                recorded >= 2,
                "one for the submission, one for the commands"
            );
            assert!(ctx.recorder().current_submission_id() > submission_id);

            let pixels = ctx.clear_and_read_back(4, 4, color).expect("clear");
            assert_eq!(pixels.len(), 4 * 4 * 4);
            let red = if color[0] > 0.5 { 255 } else { 0 };
            assert_eq!(pixels[..4], [red, 255 - red, 0, 255]);
        }
        // An error other than a lost device is none of their business.
        ctx.note_device_lost(ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, "test");
    }

    #[test]
    fn waits_for_the_gpu_end_once_another_thread_sees_a_lost_device() {
        use ash::vk::Result as VkResult;
        let Ok(ctx) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        // The driver is asked again after a timeout.
        let mut calls = 0;
        let waited = ctx.wait_for_gpu("test", |_| {
            calls += 1;
            if calls < 3 {
                Err(VkResult::TIMEOUT)
            } else {
                Ok(())
            }
        });
        assert_eq!((waited, calls), (Ok(()), 3));
        // Other errors are passed on and do not count as a lost device.
        let oom = Err(VkResult::ERROR_OUT_OF_HOST_MEMORY);
        assert_eq!(ctx.wait_for_gpu("test", |_| oom), oom);
        assert!(!ctx.is_device_lost());

        let mut calls = 0;
        let waited = ctx.wait_for_gpu("test", |_| {
            calls += 1;
            ctx.note_device_lost(VkResult::ERROR_DEVICE_LOST, "another thread");
            Err(VkResult::TIMEOUT)
        });
        assert_eq!((waited, calls), (Err(VkResult::ERROR_DEVICE_LOST), 1));
    }

    #[test]
    fn a_lost_device_still_saves_its_pipelines() {
        let Ok(ctx) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let dir = std::env::temp_dir().join(format!("ryujinx_vk_lost_{}", std::process::id()));
        let path = dir.join("vulkan_pso.bin");
        ctx.set_pipeline_cache_path(path.clone());
        ctx.clear_and_read_back(4, 4, [1.0, 0.0, 0.0, 1.0])
            .expect("clear");
        ctx.record_pipeline_compiled();
        // A small helper pipeline, which does not belong to any program.
        ctx.draw_triangle_and_read_back(4, 4).expect("triangle");
        ctx.note_device_lost(ash::vk::Result::ERROR_DEVICE_LOST, "test");
        // Leaves the device alone, but not what was compiled.
        drop(ctx);
        assert!(path.with_extension("base.bin").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clears_an_offscreen_image_and_reads_it_back() {
        let Ok(ctx) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        // Clear a 4x4 image to opaque red and read the pixels back.
        let pixels = ctx
            .clear_and_read_back(4, 4, [1.0, 0.0, 0.0, 1.0])
            .expect("clear + readback");

        assert_eq!(pixels.len(), 4 * 4 * 4);
        // Every texel is opaque red (R8G8B8A8_UNORM).
        for texel in pixels.chunks_exact(4) {
            assert_eq!(texel, [255, 0, 0, 255], "cleared to red");
        }
    }

    #[test]
    fn texture_data_round_trips_through_the_gpu() {
        let Ok(ctx) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        // A distinct value per byte so any mis-copy is caught.
        let input: Vec<u8> = (0..(4 * 4 * 4u32))
            .map(|i| u8::try_from(i * 7 % 251).unwrap())
            .collect();
        let output = ctx.texture_round_trip(4, 4, &input).expect("round trip");

        assert_eq!(output, input, "texture upload/download is lossless");
    }

    #[test]
    fn draws_a_triangle_via_the_pipeline() {
        let Ok(ctx) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        // The full-viewport triangle (green) over a red clear -> every texel
        // ends up green, exercising shader modules + pipeline + draw.
        let pixels = ctx
            .draw_triangle_and_read_back(8, 8)
            .expect("triangle draw");

        assert_eq!(pixels.len(), 8 * 8 * 4);
        for texel in pixels.chunks_exact(4) {
            assert_eq!(texel, [0, 255, 0, 255], "triangle painted green");
        }
    }

    #[test]
    fn queries_device_capabilities() {
        use ryujinx_graphics_gal::TargetApi;
        let Ok(ctx) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let caps = ctx.query_capabilities();
        assert_eq!(caps.api, TargetApi::Vulkan);
        assert_ne!(caps.vendor_name, "");
        assert!(
            caps.maximum_textures_per_stage > 0,
            "device exposes texture slots"
        );
        assert!(caps.maximum_gpu_memory > 0, "device exposes local memory");
    }

    #[test]
    fn draws_to_an_existing_image_via_modules() {
        use crate::shaders::{TRIANGLE_FRAG_SPV, TRIANGLE_VERT_SPV};
        use ash::vk;

        let Ok(ctx) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        let vert = ctx.create_shader_module(TRIANGLE_VERT_SPV).expect("vert");
        let frag = ctx.create_shader_module(TRIANGLE_FRAG_SPV).expect("frag");
        let (image, alloc) = ctx
            .create_color_image(
                4,
                4,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .expect("image");

        ctx.draw_to_image(
            image,
            4,
            4,
            vert,
            frag,
            3,
            [0.0, 0.0, 0.0, 1.0],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            super::RasterizerState::default(),
            super::BlendState::default(),
            None,
            None,
            super::InputAssembly::default(),
            1,
            0,
        )
        .expect("draw");
        let (pixels, _) = ctx
            .download_pixels(image, vk::ImageLayout::GENERAL, 4, 4)
            .expect("download");

        for texel in pixels.chunks_exact(4) {
            assert_eq!(texel, [0, 255, 0, 255], "drawn green via modules");
        }

        ctx.destroy_image_alloc(image, alloc);
        ctx.destroy_shader_module(frag);
        ctx.destroy_shader_module(vert);
    }

    #[test]
    fn occlusion_query_counts_a_real_draw() {
        use crate::queries::{DrawQuery, VulkanQueryPool};
        use crate::shaders::{TRIANGLE_FRAG_SPV, TRIANGLE_VERT_SPV};
        use ash::vk;
        use std::sync::Arc;

        let Ok(ctx) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(ctx);

        let vert = device
            .create_shader_module(TRIANGLE_VERT_SPV)
            .expect("vert");
        let frag = device
            .create_shader_module(TRIANGLE_FRAG_SPV)
            .expect("frag");
        let (image, alloc) = device
            .create_color_image(
                4,
                4,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .expect("image");

        let pool = VulkanQueryPool::new(
            Arc::clone(&device),
            vk::QueryType::OCCLUSION,
            1,
            vk::QueryPipelineStatisticFlags::empty(),
        )
        .expect("occlusion pool");

        // Draw a full-viewport triangle with an occlusion query bracketing it.
        device
            .draw_to_image(
                image,
                4,
                4,
                vert,
                frag,
                3,
                [0.0, 0.0, 0.0, 1.0],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[DrawQuery {
                    pool: pool.handle(),
                    slot: 0,
                    precise: device.occlusion_query_precise_supported(),
                    indexed: false,
                }],
                super::RasterizerState::default(),
                super::BlendState::default(),
                None,
                None,
                super::InputAssembly::default(),
                1,
                0,
            )
            .expect("draw");

        // The triangle covers the 4x4 target, so some samples pass.
        assert!(
            pool.get_result(0).expect("read occlusion result") > 0,
            "an occlusion query around a covering draw counts passing samples",
        );

        device.destroy_image_alloc(image, alloc);
        device.destroy_shader_module(frag);
        device.destroy_shader_module(vert);
    }

    #[test]
    fn draws_an_indexed_quad_from_a_vertex_buffer() {
        use crate::shaders::{VERTEX_COLOR_FRAG_SPV, VERTEX_COLOR_VERT_SPV};
        use ash::vk;

        let Ok(ctx) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        let vert = ctx
            .create_shader_module(VERTEX_COLOR_VERT_SPV)
            .expect("vert");
        let frag = ctx
            .create_shader_module(VERTEX_COLOR_FRAG_SPV)
            .expect("frag");

        // A full-viewport quad, every vertex coloured blue, indexed as two
        // triangles. Position (loc 0, vec2) + colour (loc 1, vec3) interleaved.
        let verts: [[f32; 5]; 4] = [
            [-1.0, -1.0, 0.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 1.0],
            [-1.0, 1.0, 0.0, 0.0, 1.0],
        ];
        let mut vertex_data = Vec::new();
        for v in verts {
            for f in v {
                vertex_data.extend_from_slice(&f.to_le_bytes());
            }
        }
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let attributes = [
            (0, vk::Format::R32G32_SFLOAT, 0),
            (1, vk::Format::R32G32B32_SFLOAT, 8),
        ];

        let (image, alloc) = ctx
            .create_color_image(
                8,
                8,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .expect("image");

        // Clear to red; the quad must overwrite every texel with blue (proving
        // both the vertex positions and the per-vertex colour attribute flow
        // through real vertex/index buffers).
        ctx.draw_indexed_to_image(
            image,
            8,
            8,
            vert,
            frag,
            &vertex_data,
            20,
            &attributes,
            &index_bytes,
            vk::IndexType::UINT16,
            [1.0, 0.0, 0.0, 1.0],
            &[],
            super::RasterizerState::default(),
            super::BlendState::default(),
            super::DepthStencilState::default(),
            None,
            None,
            super::InputAssembly::default(),
            1,
            0,
        )
        .expect("indexed draw");

        let (pixels, _) = ctx
            .download_pixels(image, vk::ImageLayout::GENERAL, 8, 8)
            .expect("download");
        for texel in pixels.chunks_exact(4) {
            assert_eq!(texel, [0, 0, 255, 255], "indexed quad filled blue");
        }

        ctx.destroy_image_alloc(image, alloc);
        ctx.destroy_shader_module(frag);
        ctx.destroy_shader_module(vert);
    }

    #[test]
    fn dispatches_a_compute_shader_into_a_storage_buffer() {
        use crate::shaders::FILL_COMP_SPV;
        use ash::vk;

        let Ok(ctx) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        let comp = ctx
            .create_shader_module(FILL_COMP_SPV)
            .expect("compute module");
        let byte_len = 128 * 4;
        let (buffer, alloc) = ctx
            .create_host_buffer(
                byte_len,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                gpu_allocator::MemoryLocation::CpuToGpu,
            )
            .expect("storage buffer");

        // 64 threads/group * 2 groups = 128 invocations; values[i] = i * 2.
        ctx.dispatch_compute(comp, &[(0, buffer, byte_len as u64)], [2, 1, 1])
            .expect("dispatch compute");

        let ptr = alloc.mapped_ptr().expect("CpuToGpu mapped");
        // SAFETY: the dispatch completed (fenced + HOST barrier); the mapped
        // region covers 128 u32s.
        let values = unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u32>(), 128) };
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(
                v,
                u32::try_from(i).unwrap() * 2,
                "compute wrote values[i] = i * 2"
            );
        }

        ctx.destroy_buffer_alloc(buffer, alloc);
        ctx.destroy_shader_module(comp);
    }

    #[test]
    fn applies_fxaa_post_process() {
        let Ok(ctx) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        // A flat (edge-free) 8x8 image: FXAA must pass it through unchanged.
        let color = [0x40u8, 0x80, 0xC0, 0xFF];
        let input: Vec<u8> = color.iter().copied().cycle().take(8 * 8 * 4).collect();
        let out = ctx.fxaa(8, 8, &input).expect("fxaa pass");
        assert_eq!(out.len(), input.len());
        for texel in out.chunks_exact(4) {
            assert_eq!(texel, color, "FXAA passes a flat region through unchanged");
        }
    }

    #[test]
    fn depth_test_occludes_the_farther_triangle() {
        use crate::shaders::{DEPTH_COLOR_VERT_SPV, VERTEX_COLOR_FRAG_SPV};
        use ash::vk;

        let Ok(ctx) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        let vert = ctx
            .create_shader_module(DEPTH_COLOR_VERT_SPV)
            .expect("vert");
        let frag = ctx
            .create_shader_module(VERTEX_COLOR_FRAG_SPV)
            .expect("frag");

        // Two full-viewport triangles: a NEAR green one (z=0.25) drawn first, then
        // a FAR red one (z=0.75). With depth test LESS + write, the far red fails
        // (0.75 > 0.25) -> the result is all green. Without depth testing the red
        // (drawn last) would win, so all-green proves the depth test occluded it.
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
        let indices: [u16; 6] = [0, 1, 2, 3, 4, 5];
        let index_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let attributes = [
            (0, vk::Format::R32G32B32_SFLOAT, 0),
            (1, vk::Format::R32G32B32_SFLOAT, 12),
        ];

        let pixels = ctx
            .draw_indexed_depth_to_image(
                8,
                8,
                vert,
                frag,
                &vertex_data,
                24,
                &attributes,
                &index_bytes,
                vk::IndexType::UINT16,
                [0.0, 0.0, 0.0, 1.0],
            )
            .expect("depth draw");

        for texel in pixels.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "near green occludes far red via depth test"
            );
        }

        ctx.destroy_shader_module(frag);
        ctx.destroy_shader_module(vert);
    }

    #[test]
    fn pipeline_cache_persists_and_reloads_from_disk() {
        let Ok(dev1) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let dir =
            std::env::temp_dir().join(format!("ryujinx_vk_pso_cache_test_{}", std::process::id()));
        let path = dir.join("vulkan_pso.bin");
        let _ = std::fs::remove_dir_all(&dir);
        dev1.set_pipeline_cache_path(path.clone());
        dev1.draw_triangle_and_read_back(4, 4).expect("triangle");
        dev1.save_pipeline_cache();
        drop(dev1);

        let saved = path.with_extension("base.bin");
        let bytes = std::fs::read(&saved).expect("pipeline cache file written");
        assert!(
            !bytes.is_empty(),
            "driver returned non-empty pipeline cache"
        );

        // Reload into a fresh VulkanDevice and verify merge succeeds cleanly.
        let dev2 = VulkanDevice::new().expect("second device");
        dev2.set_pipeline_cache_path(path);
        drop(dev2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn subgroup_capabilities_and_compute_warp_size_control() {
        use super::select_compute_required_subgroup_size;
        use ash::vk;

        // Pure unit checks covering all non-32-lane GPUs across Windows & Linux
        // (e.g. Intel Xe SIMD8/SIMD16 on Mesa ANV and `igc64.dll`, AMD Wave64)
        // plus boundary cases for native 32-lane GPUs.
        for non_32 in [8u32, 16, 64] {
            assert_eq!(
                select_compute_required_subgroup_size(
                    true,
                    8,
                    64,
                    vk::ShaderStageFlags::COMPUTE,
                    32,
                    non_32,
                ),
                None,
                "non-32-lane default subgroup_size={non_32} must not pin 32"
            );
        }
        assert_eq!(
            select_compute_required_subgroup_size(
                true,
                8,
                32,
                vk::ShaderStageFlags::COMPUTE,
                32,
                32,
            ),
            Some(32)
        );
        assert_eq!(
            select_compute_required_subgroup_size(
                true,
                8,
                32,
                vk::ShaderStageFlags::COMPUTE,
                31,
                32,
            ),
            None
        );
        assert_eq!(
            select_compute_required_subgroup_size(
                true,
                8,
                16,
                vk::ShaderStageFlags::COMPUTE,
                64,
                32,
            ),
            None
        );
        assert_eq!(
            select_compute_required_subgroup_size(
                true,
                8,
                32,
                vk::ShaderStageFlags::FRAGMENT,
                64,
                32,
            ),
            None
        );
        assert_eq!(
            select_compute_required_subgroup_size(
                false,
                8,
                32,
                vk::ShaderStageFlags::COMPUTE,
                64,
                32,
            ),
            None
        );

        let Ok(dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let caps = dev.query_capabilities();
        assert!(
            caps.shader_subgroup_size >= 4
                && u32::try_from(caps.shader_subgroup_size).is_ok_and(u32::is_power_of_two),
            "shader_subgroup_size must be a valid power of two, got {}",
            caps.shader_subgroup_size
        );
        assert_eq!(
            caps.shader_subgroup_size,
            i32::try_from(dev.subgroup_size).unwrap_or(32),
            "reported shader_subgroup_size must stay accurate for graphics stages"
        );
        if let Some(req) = dev.compute_required_subgroup_size() {
            assert_eq!(
                req, 32,
                "compute required subgroup size must match Maxwell 32-lane warp"
            );
            assert_eq!(
                dev.subgroup_size, 32,
                "compute required subgroup size must only be pinned on native 32-lane GPUs"
            );
        }
    }

    #[test]
    fn upload_d24s8_1080p_and_follow_up_buffer_copy_succeeds() {
        use ash::vk;

        let Ok(dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        // Pre-allocate small image + host buffer so both the 1024x4096 D24S8 image
        // and its 20 MiB dedicated staging buffer land at NON-ZERO suballocator offsets.
        let (pad_img, pad_img_alloc) = dev
            .create_image_2d(
                64,
                64,
                1,
                vk::ImageType::TYPE_2D,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                1,
                1,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageCreateFlags::empty(),
            )
            .expect("pad img");
        let (pad_buf, pad_buf_alloc) = dev
            .create_host_buffer(
                65_536,
                vk::BufferUsageFlags::TRANSFER_SRC,
                gpu_allocator::MemoryLocation::CpuToGpu,
            )
            .expect("pad buf");
        for (w, h) in [(1920u32, 1080u32), (1024, 4096)] {
            eprintln!("testing D24_UNORM_S8_UINT upload {w}x{h}...");
            let (img, alloc) = dev
                .create_image_2d(
                    w,
                    h,
                    1,
                    vk::ImageType::TYPE_2D,
                    vk::Format::D24_UNORM_S8_UINT,
                    vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                    1,
                    1,
                    vk::SampleCountFlags::TYPE_1,
                    vk::ImageCreateFlags::empty(),
                )
                .expect("create d24s8 image");
            eprintln!(
                "  img alloc offset={} size={} props={:?}",
                alloc.offset(),
                alloc.size(),
                alloc.memory_properties()
            );
            let aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            dev.transition_image_to_general(img, vk::ImageLayout::UNDEFINED, aspect, 1, 1)
                .expect("transition");
            dev.flush_and_wait().expect("flush transition");
            let data = vec![0x55u8; (w as usize) * (h as usize) * 4];
            let layout = dev
                .upload_image_bytes(
                    img,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                    aspect,
                    ryujinx_graphics_gal::Format::D24UnormS8Uint,
                    vk::Format::D24_UNORM_S8_UINT,
                    w,
                    h,
                    1,
                    0,
                    0,
                    0,
                    &data,
                )
                .expect("upload d24s8");
            assert_eq!(layout, vk::ImageLayout::GENERAL);
            dev.flush_and_wait().expect("flush_and_wait d24s8");
            // Submit a follow-up buffer copy + flush_and_wait to catch deferred WDDM device loss!
            let (b1, a1) = dev
                .create_host_buffer(
                    65_536,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    gpu_allocator::MemoryLocation::CpuToGpu,
                )
                .expect("b1");
            let (b2, a2) = dev
                .create_host_buffer(
                    65_536,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    gpu_allocator::MemoryLocation::CpuToGpu,
                )
                .expect("b2");
            dev.record_batched(|cmd| {
                let region = vk::BufferCopy::default().size(65_536);
                unsafe { dev.device().cmd_copy_buffer(cmd, b1, b2, &[region]) };
            })
            .expect("follow-up copy record");
            dev.flush_and_wait()
                .expect("follow-up flush_and_wait AFTER d24s8");
            dev.destroy_buffer_alloc(b1, a1);
            dev.destroy_buffer_alloc(b2, a2);
            dev.destroy_image_alloc(img, alloc);
            eprintln!("PASSED D24_UNORM_S8_UINT {w}x{h} + follow-up submit!");
        }
        dev.destroy_buffer_alloc(pad_buf, pad_buf_alloc);
        dev.destroy_image_alloc(pad_img, pad_img_alloc);
    }

    #[test]
    fn foreground_pso_guard_tracks_active_compiles() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        assert!(!dev.is_foreground_pso_compiling());
        {
            let _fg = dev.begin_foreground_pso_compile();
            assert!(dev.is_foreground_pso_compiling());
            assert!(dev.foreground_compiles.is_active());
        }
        assert!(!dev.foreground_compiles.is_active());
        // Post-compile cooldown keeps `is_foreground_pso_compiling()` active briefly.
        assert!(dev.is_foreground_pso_compiling());
        dev.foreground_compiles
            .last_end_us
            .store(0, std::sync::atomic::Ordering::Release);
        assert!(!dev.is_foreground_pso_compiling());
    }

    #[test]
    fn small_resources_do_not_reserve_oversized_memory_blocks() {
        use ash::vk;

        let Ok(dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let report = || {
            let allocator = dev.allocator.as_ref().expect("allocator");
            allocator.lock().expect("lock").report()
        };
        let before = report();
        let (buffer, alloc) = dev
            .create_host_buffer(
                65_536,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                gpu_allocator::MemoryLocation::GpuOnly,
            )
            .expect("buffer");
        let after = report();
        assert_eq!(after.allocations.len(), before.allocations.len() + 1);
        // No block is larger than asked for, unlike the fixed 256 MiB ones of
        // `gpu_allocator` 0.27.
        let max_block = 64 * 1024 * 1024;
        assert!(
            after.reserved_bytes <= after.block_count as u64 * max_block,
            "{} bytes reserved in {} blocks",
            after.reserved_bytes,
            after.block_count,
        );
        dev.destroy_buffer_alloc(buffer, alloc);
        assert_eq!(report().allocated_bytes, before.allocated_bytes);
    }

    #[test]
    fn vram_spill_live_bytes_decrements_on_destroy_image_and_buffer_alloc() {
        use ash::vk;

        let Ok(dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        assert_eq!(dev.vram_spill_bytes(), 0);

        // Non-spilled allocations must not affect `vram_spill_bytes()`.
        let (normal_buf, normal_alloc) = dev
            .create_host_buffer(
                4096,
                vk::BufferUsageFlags::TRANSFER_SRC,
                dev.host_buffer_location(),
            )
            .expect("normal buffer");
        assert!(!normal_alloc.is_spilled());
        assert_eq!(dev.vram_spill_bytes(), 0);
        dev.destroy_buffer_alloc(normal_buf, normal_alloc);
        assert_eq!(dev.vram_spill_bytes(), 0);

        // Spilled buffer + spilled image allocations increment live spilled bytes
        // and subtract their exact sizes when destroyed.
        let (buf, mut buf_alloc) = dev
            .create_host_buffer(
                65_536,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                dev.host_buffer_location(),
            )
            .expect("spilled buffer");
        let buf_sz = buf_alloc.size();
        let (_, live_after_buf) = dev.record_spilled_allocation(&mut buf_alloc);
        assert!(buf_alloc.is_spilled());
        assert_eq!(live_after_buf, buf_sz);
        assert_eq!(dev.vram_spill_bytes(), buf_sz);

        let (img, mut img_alloc) = dev
            .create_image_2d(
                64,
                64,
                1,
                vk::ImageType::TYPE_2D,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                1,
                1,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageCreateFlags::empty(),
            )
            .expect("spilled image");
        let img_sz = img_alloc.size();
        let (_, live_after_img) = dev.record_spilled_allocation(&mut img_alloc);
        assert!(img_alloc.is_spilled());
        assert_eq!(live_after_img, buf_sz + img_sz);
        assert_eq!(dev.vram_spill_bytes(), buf_sz + img_sz);

        // Destroying the spilled image decrements by `img_sz` (leaving `buf_sz`).
        dev.destroy_image_alloc(img, img_alloc);
        assert_eq!(dev.vram_spill_bytes(), buf_sz);

        // Destroying the spilled buffer returns live spilled bytes to 0, while
        // cumulative `vram_spill_bytes` diagnostic counter remains `buf_sz + img_sz`.
        dev.destroy_buffer_alloc(buf, buf_alloc);
        assert_eq!(dev.vram_spill_bytes(), 0);
        assert_eq!(
            dev.vram_spill_bytes
                .load(std::sync::atomic::Ordering::Relaxed),
            buf_sz + img_sz
        );
    }

    #[test]
    fn upload_image_bytes_streams_large_color_in_4mib_strips() {
        use ash::vk;

        let Ok(dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        // 2048 x 1088 RGBA8 = 8,912,896 bytes (> 8 MiB threshold -> 3 strips).
        let (w, h) = (2048u32, 1088u32);
        let (img, alloc) = dev
            .create_image_2d(
                w,
                h,
                1,
                vk::ImageType::TYPE_2D,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
                1,
                1,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageCreateFlags::empty(),
            )
            .expect("create >8 MiB image");
        let row_bytes = (w as usize) * 4;
        let mut pixels = vec![0u8; row_bytes * (h as usize)];
        for y in 0..(h as usize) {
            let tag = u8::try_from(y & 0xFF).unwrap_or(0);
            let hi = u8::try_from((y >> 8) & 0xFF).unwrap_or(0);
            let row = &mut pixels[y * row_bytes..(y + 1) * row_bytes];
            row[0] = tag;
            row[1] = hi;
            row[2] = 0xA5;
            row[3] = 0xFF;
            let last = row_bytes - 4;
            row[last] = tag.wrapping_add(1);
            row[last + 1] = hi;
            row[last + 2] = 0x5A;
            row[last + 3] = 0xFF;
        }
        let layout = dev
            .upload_image_bytes(
                img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::ImageAspectFlags::COLOR,
                ryujinx_graphics_gal::Format::R8G8B8A8Unorm,
                vk::Format::R8G8B8A8_UNORM,
                w,
                h,
                1,
                0,
                0,
                0,
                &pixels,
            )
            .expect("upload >8 MiB image");
        assert_eq!(layout, vk::ImageLayout::GENERAL);
        let (readback, _) = dev
            .download_image_subresources(
                img,
                layout,
                layout,
                vk::ImageAspectFlags::COLOR,
                ryujinx_graphics_gal::Format::R8G8B8A8Unorm,
                vk::Format::R8G8B8A8_UNORM,
                w,
                h,
                1,
                0,
                1,
                0,
                1,
                0,
            )
            .expect("download >8 MiB image");
        assert_eq!(readback.len(), pixels.len());
        for y in [0usize, 1, 511, 512, 513, 1023, 1024, 1087] {
            let start = y * row_bytes;
            assert_eq!(
                &readback[start..start + 4],
                &pixels[start..start + 4],
                "row {y} start mismatch"
            );
            assert_eq!(
                &readback[start + row_bytes - 4..start + row_bytes],
                &pixels[start + row_bytes - 4..start + row_bytes],
                "row {y} end mismatch"
            );
        }
        dev.destroy_image_alloc(img, alloc);
    }

    /// Uploads `data` to a 2048x1088 image in the layout of the last argument.
    type LargeUpload = fn(
        &VulkanDevice,
        ash::vk::Image,
        &[u8],
        ash::vk::ImageLayout,
    ) -> Result<ash::vk::ImageLayout, super::VulkanError>;

    /// The upload functions that stage their data in chunks, and the number of chunks.
    const LARGE_UPLOADS: [(&str, LargeUpload, u32); 3] = {
        use ash::vk;
        const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
        const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
        const SAMPLED: vk::ImageLayout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        [
            (
                "strips",
                |dev, image, data, layout| {
                    let gal_format = ryujinx_graphics_gal::Format::R8G8B8A8Unorm;
                    dev.upload_image_bytes(
                        image, layout, SAMPLED, COLOR, gal_format, FORMAT, 2048, 1088, 1, 0, 0, 0,
                        data,
                    )
                },
                3,
            ),
            (
                "subresources",
                |dev, image, data, layout| {
                    let (top, rest) = data.split_at(2048 * 1024 * 4);
                    let slices = [(0, 0, 0, 2048, 1024, 1, top), (0, 0, 0, 2048, 64, 1, rest)];
                    dev.upload_image_subresources_batch(
                        image, layout, SAMPLED, COLOR, FORMAT, 0, 1, 0, 1, &slices,
                    )
                },
                2,
            ),
            (
                "regions",
                |dev, image, data, layout| {
                    let (top, rest) = data.split_at(2048 * 1024 * 4);
                    let regions = [
                        (0, 0, 0, 0, 0, 2048, 1024, top),
                        (0, 0, 0, 1024, 0, 2048, 64, rest),
                    ];
                    dev.upload_pixels_regions_batch(
                        image, layout, SAMPLED, COLOR, FORMAT, 1, 1, &regions,
                    )
                },
                2,
            ),
        ]
    };

    #[test]
    fn uploads_that_run_out_of_staging_memory_keep_the_old_layout() {
        use ash::vk;

        let Ok(dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let (undefined, general) = (vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        let (transfer, sampled) = (
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        let (image, alloc) = dev
            .create_image_2d(
                2048,
                1088,
                1,
                vk::ImageType::TYPE_2D,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                1,
                1,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageCreateFlags::empty(),
            )
            .expect("image");
        let data = vec![0x5a_u8; 2048 * 1088 * 4];

        for (name, upload, chunks) in LARGE_UPLOADS {
            for failing_chunk in 0..chunks {
                let fail = |old_layout| {
                    super::take_barrier_trace();
                    super::UPLOAD_STAGING_BUDGET.set(Some(failing_chunk));
                    upload(&dev, image, &data, old_layout).expect_err(name);
                    super::take_barrier_trace()
                };
                // Nothing can go back to `UNDEFINED`, and does not need to.
                let from_undefined = fail(undefined);
                let from_general = {
                    dev.transition_image_to_general(
                        image,
                        undefined,
                        vk::ImageAspectFlags::COLOR,
                        1,
                        1,
                    )
                    .expect("transition");
                    fail(general)
                };
                if failing_chunk == 0 {
                    assert_eq!(from_undefined, [], "{name}");
                    assert_eq!(from_general, [], "{name}");
                } else {
                    assert_eq!(from_undefined, [(undefined, transfer)], "{name}");
                    assert_eq!(
                        from_general,
                        [(general, transfer), (transfer, general)],
                        "{name} {failing_chunk}"
                    );
                }
            }
            // The same upload works once there is memory again.
            super::take_barrier_trace();
            let layout = upload(&dev, image, &data, general).expect(name);
            assert_eq!(layout, sampled, "{name}");
            assert_eq!(
                super::take_barrier_trace(),
                [(general, transfer), (transfer, sampled)],
                "{name}"
            );
        }
        dev.flush_and_wait().expect("drain");
        dev.destroy_image_alloc(image, alloc);
    }

    #[test]
    fn download_image_subresources_reuses_staging_and_preserves_target_layout() {
        use ash::vk;

        let Ok(dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let sampled = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let color = vk::ImageAspectFlags::COLOR;
        let gal_format = ryujinx_graphics_gal::Format::R8G8B8A8Unorm;
        let format = vk::Format::R8G8B8A8_UNORM;
        let create = |size: u32| {
            let (image, alloc) = dev
                .create_image_2d(
                    size,
                    size,
                    1,
                    vk::ImageType::TYPE_2D,
                    format,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    1,
                    1,
                    vk::SampleCountFlags::TYPE_1,
                    vk::ImageCreateFlags::empty(),
                )
                .expect("image");
            let pixels: Vec<u8> = (0..size * size)
                .flat_map(|i| (i ^ (size << 20)).to_le_bytes())
                .collect();
            let undefined = vk::ImageLayout::UNDEFINED;
            let layout = dev
                .upload_image_bytes(
                    image, undefined, sampled, color, gal_format, format, size, size, 1, 0, 0, 0,
                    &pixels,
                )
                .expect("upload");
            assert_eq!(layout, sampled);
            (image, alloc, pixels)
        };
        let download = |image: vk::Image, size: u32, final_layout: vk::ImageLayout| {
            dev.download_image_subresources(
                image,
                sampled,
                final_layout,
                color,
                gal_format,
                format,
                size,
                size,
                1,
                0,
                1,
                0,
                1,
                0,
            )
            .expect("download")
        };
        let staging = || {
            let staging = dev.image_readback_staging.lock();
            staging.as_ref().map(|&(buffer, _, _)| buffer)
        };

        // The larger download comes first, so its staging buffer fits the other one.
        let (large, large_alloc, large_pixels) = create(256);
        let (small, small_alloc, small_pixels) = create(16);
        assert_eq!(staging(), None);
        let before = super::BARRIERS_TO_GENERAL.get();
        assert_eq!(download(large, 256, sampled), (large_pixels, sampled));
        let first = staging();
        assert!(first.is_some());
        assert_eq!(
            download(small, 16, sampled),
            (small_pixels.clone(), sampled)
        );
        assert_eq!(staging(), first, "the staging buffer is reused");
        assert_eq!(super::BARRIERS_TO_GENERAL.get(), before);

        // Another layout than the previous one is possible, too.
        let general = vk::ImageLayout::GENERAL;
        assert_eq!(download(small, 16, general), (small_pixels, general));
        assert_eq!(super::BARRIERS_TO_GENERAL.get(), before + 1);

        // Very large staging buffers are not kept.
        let (huge, huge_alloc, huge_pixels) = create(1056);
        assert!(huge_pixels.len() > super::MAX_RETAINED_READBACK_BYTES);
        let (data, layout) = download(huge, 1056, sampled);
        assert!(data == huge_pixels);
        assert_eq!(layout, sampled);
        assert_eq!(staging(), None);

        dev.flush_and_wait().expect("idle");
        for (image, alloc) in [
            (large, large_alloc),
            (small, small_alloc),
            (huge, huge_alloc),
        ] {
            dev.destroy_image_alloc(image, alloc);
        }
    }

    #[test]
    fn transfer_queue_prefers_a_family_for_nothing_but_transfers() {
        use super::select_transfer_queue;
        use ash::vk::{QueueFamilyProperties, QueueFlags};

        let family = |queue_flags: QueueFlags, queue_count: u32| QueueFamilyProperties {
            queue_flags,
            queue_count,
            ..Default::default()
        };
        let all = QueueFlags::GRAPHICS | QueueFlags::COMPUTE | QueueFlags::TRANSFER;
        let compute = QueueFlags::COMPUTE | QueueFlags::TRANSFER;
        let transfer = QueueFlags::TRANSFER | QueueFlags::SPARSE_BINDING;
        let video = QueueFlags::TRANSFER | QueueFlags::VIDEO_DECODE_KHR;

        let families = [
            family(all, 16),
            family(compute, 8),
            family(video, 1),
            family(transfer, 2),
        ];
        assert_eq!(select_transfer_queue(&families, 0), Some((3, 0)));
        // Without one, a second graphics queue has to do.
        assert_eq!(select_transfer_queue(&families[..3], 0), Some((0, 1)));
        assert_eq!(select_transfer_queue(&[family(all, 1)], 0), None);
        assert_eq!(select_transfer_queue(&[], 0), None);
    }

    #[test]
    fn wait_idle_locks_the_recorder_before_the_transfer_queue() {
        let Ok(mut dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        // Only its lock matters here, so that any queue will do on GPUs without one.
        let stand_in = (
            dev.queue,
            dev.queue_family_index,
            parking_lot::Mutex::new(()),
        );
        dev.transfer_queue.get_or_insert(stand_in);
        let wait = || dev.wait_idle().expect("wait_idle");
        // Long enough for a thread to get as far as it can.
        let pause = || std::thread::sleep(std::time::Duration::from_millis(50));
        let (_, _, transfer_queue) = dev.transfer_queue.as_ref().expect("transfer queue");

        // Without the graphics queue, it does not hold up the transfer queue either.
        std::thread::scope(|scope| {
            let recorder = dev.recorder();
            let waiter = scope.spawn(wait);
            pause();
            assert!(!waiter.is_finished());
            assert!(!transfer_queue.is_locked());
            drop(recorder);
        });

        // Waiting for the transfer queue, it already keeps the graphics queue unused.
        std::thread::scope(|scope| {
            let guard = transfer_queue.lock();
            let waiter = scope.spawn(wait);
            pause();
            assert!(!waiter.is_finished());
            assert!(dev.recorder.try_lock().is_none());
            drop(guard);
        });
    }

    #[test]
    fn wait_idle_cannot_deadlock_with_other_queue_users() {
        use ash::vk;

        const LEN: usize = 64 * 1024;
        const ROUNDS: usize = 64;
        let Ok(dev) = VulkanDevice::new().map(std::sync::Arc::new) else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let new_buffer = || {
            dev.create_host_buffer(LEN, usage, gpu_allocator::MemoryLocation::GpuOnly)
                .expect("buffer")
        };
        let fill = |dev: &VulkanDevice, buffer, data| {
            dev.record_batched(|cmd| {
                // SAFETY: `cmd` is recording and `buffer` has `LEN` bytes.
                unsafe {
                    dev.device()
                        .cmd_fill_buffer(cmd, buffer, 0, LEN as u64, data);
                }
            })
            .expect("fill");
        };
        let (read, read_alloc) = new_buffer();
        let (written, written_alloc) = new_buffer();
        fill(&dev, read, 0x0101_0101);
        dev.flush_and_wait().expect("idle");

        // Not scoped, so that a deadlock fails the test instead of blocking it.
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let spawn = |work: Box<dyn Fn(&VulkanDevice) + Send>| {
            let dev = std::sync::Arc::clone(&dev);
            let done_tx = done_tx.clone();
            std::thread::spawn(move || {
                for _ in 0..ROUNDS {
                    work(&dev);
                }
                drop(dev);
                let _ = done_tx.send(());
            });
        };
        for _ in 0..2 {
            spawn(Box::new(|dev| dev.wait_idle().expect("wait_idle")));
        }
        spawn(Box::new(move |dev| {
            fill(dev, written, 7);
            dev.flush().expect("flush");
        }));
        spawn(Box::new(move |dev| {
            let bytes = dev.read_retired_buffer(read, 0, LEN).expect("read");
            assert!(bytes.len() == LEN && bytes.iter().all(|&byte| byte == 1));
        }));
        for _ in 0..4 {
            done_rx
                .recv_timeout(std::time::Duration::from_secs(60))
                .expect("a thread is stuck or failed");
        }
        dev.flush_and_wait().expect("idle");
        dev.destroy_buffer_alloc(read, read_alloc);
        dev.destroy_buffer_alloc(written, written_alloc);
    }

    #[test]
    fn read_retired_buffer_concurrent_transfer_queue_roundtrip() {
        use ash::vk;

        const LEN: usize = 128 * 1024;
        let Ok(dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if dev.timeline_sem == vk::Semaphore::null() {
            eprintln!("skipping: timeline semaphores unavailable");
            return;
        }
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let (vram, vram_alloc) = dev
            .create_host_buffer(LEN, usage, gpu_allocator::MemoryLocation::GpuOnly)
            .expect("device-local buffer");
        let (upload, upload_alloc) = dev
            .create_host_buffer(LEN, usage, gpu_allocator::MemoryLocation::CpuToGpu)
            .expect("upload buffer");
        let pattern: Vec<u8> = (0..LEN / 4)
            .flat_map(|i| {
                u32::try_from(i)
                    .unwrap()
                    .wrapping_mul(0x9E37_79B9)
                    .to_le_bytes()
            })
            .collect();
        super::copy_into_mapped(&upload_alloc, &pattern);
        dev.flush_allocation(&upload_alloc, 0, LEN as u64);
        let copy = |dst: vk::Buffer| {
            dev.record_batched(|cmd| {
                let region = vk::BufferCopy::default().size(LEN as u64);
                // SAFETY: `cmd` is recording and both buffers have `LEN` bytes.
                unsafe { dev.device().cmd_copy_buffer(cmd, upload, dst, &[region]) };
            })
            .expect("copy");
        };
        copy(vram);
        dev.flush_and_wait().expect("idle");

        let read = |offset: usize, len: usize| {
            dev.read_retired_buffer(vram, offset, len)
                .expect("read_retired_buffer")
        };
        assert!(read(0, LEN) == pattern);
        assert_eq!(read(0, 0), []);
        assert_eq!(read(4100, 1001), pattern[4100..5101]);

        if let Some((queue, family, _)) = &dev.transfer_queue {
            assert_ne!(*queue, dev.queue);
            assert_eq!(
                dev.shared_buffer_families(),
                (*family != dev.queue_family_index).then_some([dev.queue_family_index, *family])
            );
            // This would deadlock if the graphics queue had a part in it.
            let recorder = dev.recorder();
            assert!(read(0, LEN) == pattern);
            drop(recorder);
        }

        // Reads are independent of graphics submissions from other threads.
        let (other, other_alloc) = dev
            .create_host_buffer(LEN, usage, gpu_allocator::MemoryLocation::GpuOnly)
            .expect("other buffer");
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for i in 0..16 {
                    let offset = i * 1024;
                    assert!(read(offset, LEN - offset) == pattern[offset..]);
                }
            });
            for _ in 0..16 {
                copy(other);
                dev.recorder().flush(&dev).expect("flush");
            }
        });
        dev.flush_and_wait().expect("idle");
        for (buffer, alloc) in [
            (vram, vram_alloc),
            (upload, upload_alloc),
            (other, other_alloc),
        ] {
            dev.destroy_buffer_alloc(buffer, alloc);
        }
    }

    #[test]
    fn format_blend_support_and_wait_sync_timeline_fast_poll() {
        use ash::vk;

        let Ok(dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        assert!(dev.format_supports_color_blend(vk::Format::R8G8B8A8_UNORM));
        assert!(
            dev.format_supports_color_blend(vk::Format::R8G8B8A8_UNORM),
            "cached second lookup must agree"
        );
        assert!(
            !dev.format_supports_color_blend(vk::Format::R32_UINT),
            "integer format R32_UINT must not report COLOR_ATTACHMENT_BLEND"
        );
        assert!(!dev.format_supports_color_blend(vk::Format::UNDEFINED));

        assert!(dev.max_vertex_input_binding_stride() >= 2048);
        assert!(dev.max_tessellation_patch_size() >= 1);

        // Submit an empty batched sync and verify `wait_sync` fast-poll advances
        // `highest_retired_sync_fast()` once the GPU timeline counter reaches it.
        let (b1, a1) = dev
            .create_host_buffer(
                4096,
                vk::BufferUsageFlags::TRANSFER_SRC,
                dev.host_buffer_location(),
            )
            .expect("b1");
        let (b2, a2) = dev
            .create_host_buffer(
                4096,
                vk::BufferUsageFlags::TRANSFER_DST,
                dev.host_buffer_location(),
            )
            .expect("b2");
        dev.record_batched(|cmd| {
            let region = vk::BufferCopy::default().size(4096);
            // SAFETY: valid buffers covering 4096 bytes.
            unsafe { dev.device().cmd_copy_buffer(cmd, b1, b2, &[region]) };
        })
        .expect("record copy");
        {
            let mut rec = dev.recorder();
            rec.create_sync(&dev, 500, true);
        }
        // Wait via `wait_sync` and confirm timeline fast-poll retires sync 500 cleanly.
        dev.wait_sync(500);
        // Repeat wait_sync(500) to exercise the already-retired fast path.
        dev.wait_sync(500);
        assert_eq!(dev.waiting_sync_threads_fast(), 0, "nobody waits anymore");
        {
            // The current sync has to be available while someone is recording.
            let _rec = dev.recorder();
            if dev.timeline_semaphore() != vk::Semaphore::null() {
                assert_eq!(dev.current_sync_fast(), 500);
                assert_eq!(dev.current_sync_fast(), 500, "throttled");
            }
        }
        dev.flush_and_wait().expect("drain");
        dev.destroy_buffer_alloc(b1, a1);
        dev.destroy_buffer_alloc(b2, a2);
    }

    #[test]
    fn mirror_write_gen_starts_even_and_preserves_quiescent_parity() {
        use ryujinx_graphics_gal::BufferHandle;
        use std::sync::atomic::Ordering;

        let Ok(dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let g0 = dev.mirror_write_gen_fast();
        assert!(
            g0 >= 2 && (g0 & 1) == 0,
            "initial gen must be non-zero even"
        );

        let h1 = BufferHandle::from_raw(1);
        let h2 = BufferHandle::from_raw(2);
        let b1_before = dev.mirror_bucket_gen_fast(h1);
        let b2_before = dev.mirror_bucket_gen_fast(h2);

        // Simulate writer entry (ODD) and verify quiescent check sees odd parity.
        let mid = dev.mirror_write_gen_atomic.fetch_add(1, Ordering::AcqRel) + 1;
        assert_eq!(mid & 1, 1, "in-flight writer must observe odd parity");
        assert_eq!(dev.mirror_write_gen_fast() & 1, 1);
        let done = dev.mirror_write_gen_atomic.fetch_add(1, Ordering::AcqRel) + 1;
        assert_eq!(done & 1, 0, "completed writer must restore even parity");

        dev.bump_mirror_bucket_gen(h1);
        let g1 = dev.mirror_write_gen_fast();
        assert_eq!(g1, done + 2);
        assert_eq!(g1 & 1, 0);
        assert_eq!(dev.mirror_bucket_gen_fast(h1), b1_before + 1);
        assert_eq!(dev.mirror_bucket_gen_fast(h2), b2_before);
    }

    #[test]
    fn counter_ready_state_deduplicates_sub_claims_and_wakes_on_zero_sub_spans() {
        use std::sync::atomic::Ordering;

        let state = super::CounterReadyState::new();
        state.active_mask.store(1, Ordering::Release);

        // Nothing retired and no pending spans -> no claim.
        assert!(!state.is_ready_for_retired(0));
        assert!(!state.try_claim_for_retired(0));

        // Submission 5 retires: exactly one claim succeeds across a burst.
        assert!(state.is_ready_for_retired(5));
        assert!(state.try_claim_for_retired(5));
        for _ in 0..8 {
            assert!(!state.try_claim_for_retired(5));
        }

        // `gal-render` reclaims submission 5; still idle until submission 6 or a new span.
        state.last_reclaimed_sub.store(5, Ordering::Release);
        assert!(!state.is_ready_for_retired(5));
        assert!(!state.try_claim_for_retired(5));

        // A new `min_sub == 0` (pre-drained immediate) span arrives at already-retired sub 5:
        // `try_claim_for_retired(5)` MUST wake once even though `enqueued_update_sub == 5`!
        state.min_pending_sub.store(0, Ordering::Release);
        state.pending_span_gen.fetch_add(1, Ordering::Release);
        assert!(state.is_ready_for_retired(5));
        assert!(state.try_claim_for_retired(5));
        assert!(!state.try_claim_for_retired(5), "deduplicated burst");

        // Another `min_sub == 0` span arrives while `retired` is still 5: wakes once more.
        state.pending_span_gen.fetch_add(1, Ordering::Release);
        assert!(state.try_claim_for_retired(5));
        assert!(!state.try_claim_for_retired(5));

        // Immediate pre-resolved span (`immediate_resolve_seq`) also wakes once.
        state.min_pending_sub.store(u64::MAX, Ordering::Release);
        state.immediate_resolve_seq.fetch_add(1, Ordering::Release);
        assert!(state.is_ready_for_retired(5));
        assert!(state.try_claim_for_retired(5));
        assert!(!state.try_claim_for_retired(5));
    }

    #[test]
    fn buffer_view_cache_limits_are_vram_aware() {
        use super::{BufferViewCache, buffer_view_cache_limits};
        use ash::vk::{self, Handle as _};

        assert_eq!(buffer_view_cache_limits(true, true), (8_192, 2_048));
        assert_eq!(buffer_view_cache_limits(false, true), (16_384, 4_096));
        assert_eq!(buffer_view_cache_limits(false, false), (32_768, 16_384));

        let mut cache = BufferViewCache::default();
        let buf_a = vk::Buffer::from_raw(0x100);
        let buf_b = vk::Buffer::from_raw(0x200);
        let per_buf = cache.by_buffer.entry(buf_a.as_raw()).or_default();
        for i in 0..2_048u64 {
            per_buf.insert(
                (vk::Format::R32G32B32A32_SFLOAT, i * 16, 16),
                (vk::BufferView::from_raw(i + 1), 1),
            );
        }
        cache.total_views = 2_048;

        // Per-buffer very-low-VRAM cap reached for `buf_a`, still open for `buf_b` and >= 6 GiB.
        assert!(!cache.has_capacity_for(buf_a, true, true));
        assert!(cache.has_capacity_for(buf_b, true, true));
        assert!(cache.has_capacity_for(buf_a, false, true));
        assert!(cache.has_capacity_for(buf_a, false, false));

        // Global very-low-VRAM cap reached at 8,192, still open on >= 6 GiB GPUs.
        cache.total_views = 8_192;
        assert!(!cache.has_capacity_for(buf_b, true, true));
        assert!(cache.has_capacity_for(buf_b, false, true));
        assert!(cache.has_capacity_for(buf_b, false, false));

        // Global mid-VRAM (<= 6 GiB) cap reached at 16,384, still open on >= 8 GiB GPUs.
        cache.total_views = 16_384;
        assert!(!cache.has_capacity_for(buf_b, false, true));
        assert!(cache.has_capacity_for(buf_b, false, false));

        // Global high-VRAM (>= 8 GiB) cap reached at 32,768.
        cache.total_views = 32_768;
        assert!(!cache.has_capacity_for(buf_b, false, false));
    }

    #[test]
    fn buffer_view_cache_evicts_cold_views_when_full_and_preserves_hot_views() {
        use super::BufferViewCache;
        use ash::vk::{self, Handle as _};

        let mut cache = BufferViewCache::default();
        let buf = vk::Buffer::from_raw(0x100);
        let per_buf = cache.by_buffer.entry(buf.as_raw()).or_default();
        // Fill up to the very-low-VRAM per-buffer cap (2,048): 1,900 cold views
        // (last used on frame 1) + 148 hot views (last used on frame 10).
        for i in 0..2_048u64 {
            let last_frame = if i < 1_900 { 1 } else { 10 };
            per_buf.insert(
                (vk::Format::R32G32B32A32_SFLOAT, i * 16, 16),
                (vk::BufferView::from_raw(i + 1), last_frame),
            );
        }
        cache.total_views = 2_048;
        assert!(!cache.has_capacity_for(buf, true, true));

        // Touch & pin view #0 on frame 10, and pin cold view #1 (still frame 1)
        // to simulate a long-lived bound texel view whose `last_used` is old.
        let hot_key = (vk::Format::R32G32B32A32_SFLOAT, 0, 16);
        assert_eq!(
            cache.get_touch_pin(buf, hot_key, 10),
            Some(vk::BufferView::from_raw(1))
        );
        cache.pins.insert(2, 1);

        // On frame 12: unpinned views from frame 1 (`12 - 1 = 11 > 4`) are cold,
        // while frame 10 views (`12 - 10 = 2 <= 4`) and pinned view #1 MUST stay.
        let evicted = cache.evict_cold(buf, 12, true, true);
        assert_eq!(evicted.len(), 256, "bounded 1/8 batch evicted");
        assert_eq!(cache.total_views, 2_048 - 256);
        assert!(cache.has_capacity_for(buf, true, true));
        assert!(
            !evicted.contains(&vk::BufferView::from_raw(1)),
            "touched view must not be evicted"
        );
        assert!(
            !evicted.contains(&vk::BufferView::from_raw(2)),
            "pinned cold view must not be evicted while bound"
        );
        for i in 1_900..2_048u64 {
            assert!(
                !evicted.contains(&vk::BufferView::from_raw(i + 1)),
                "hot view {i} must not be evicted"
            );
        }
    }

    #[test]
    fn texel_buffer_format_support_cache_populates_and_matches_driver() {
        use super::TEXEL_FMT_CACHE_KNOWN;
        use ash::vk;
        use std::sync::atomic::Ordering;

        let Ok(dev) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        assert!(!dev.supports_uniform_texel_buffer_format(vk::Format::UNDEFINED));
        assert!(!dev.supports_any_texel_buffer_format(vk::Format::UNDEFINED));

        let core_fmt = vk::Format::R32G32B32A32_SFLOAT;
        let expected_utb = crate::format_table::buffer_vk_format_supports(
            &dev.instance,
            dev.physical_device,
            vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER,
            core_fmt,
        );
        let expected_any = expected_utb
            || crate::format_table::buffer_vk_format_supports(
                &dev.instance,
                dev.physical_device,
                vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER,
                core_fmt,
            );
        assert_eq!(
            dev.supports_uniform_texel_buffer_format(core_fmt),
            expected_utb
        );
        assert_eq!(dev.supports_any_texel_buffer_format(core_fmt), expected_any);
        let idx = usize::try_from(core_fmt.as_raw()).expect("core format raw >= 0");
        assert_ne!(
            dev.texel_buffer_format_support[idx].load(Ordering::Relaxed) & TEXEL_FMT_CACHE_KNOWN,
            0,
            "core format query must populate lock-free cache slot"
        );
        // Second query hits cache cleanly with identical results.
        assert_eq!(
            dev.supports_uniform_texel_buffer_format(core_fmt),
            expected_utb
        );
        assert_eq!(dev.supports_any_texel_buffer_format(core_fmt), expected_any);

        // Extended format (> 256) falls back cleanly to `format_table`.
        let ext_fmt = vk::Format::A4B4G4R4_UNORM_PACK16_EXT;
        let expected_ext = crate::format_table::buffer_vk_format_supports(
            &dev.instance,
            dev.physical_device,
            vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER,
            ext_fmt,
        );
        assert_eq!(
            dev.supports_uniform_texel_buffer_format(ext_fmt),
            expected_ext
        );
    }

    #[test]
    fn dedicated_rt_format_threshold_prevents_slab_pinning_on_large_gpus() {
        use super::{image_dedicated_threshold, is_dedicated_rt_format};
        use ash::vk;

        const MIB: u64 = 1024 * 1024;
        let color_att = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        let depth_att =
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        let sampled_only = vk::ImageUsageFlags::SAMPLED;

        // Attachment-capable depth and HDR float RT formats qualify.
        for (fmt, usage) in [
            (vk::Format::D32_SFLOAT, depth_att),
            (vk::Format::D16_UNORM, depth_att),
            (vk::Format::D32_SFLOAT_S8_UINT, depth_att),
            (vk::Format::R16G16B16A16_SFLOAT, color_att),
            (vk::Format::B10G11R11_UFLOAT_PACK32, color_att),
        ] {
            assert!(
                is_dedicated_rt_format(fmt, usage),
                "attachment-capable {fmt:?} must qualify for 8 MiB dedicated threshold"
            );
            assert!(
                !is_dedicated_rt_format(fmt, sampled_only),
                "non-attachment {fmt:?} must not qualify"
            );
        }
        // Standard LDR color and compressed formats keep the 32 MiB threshold.
        assert!(!is_dedicated_rt_format(
            vk::Format::R8G8B8A8_UNORM,
            color_att
        ));
        assert!(!is_dedicated_rt_format(
            vk::Format::BC7_UNORM_BLOCK,
            sampled_only
        ));

        // > 6 GiB GPU with `max_memory_allocation_count >= 4096`:
        // 8 MiB for attachment-capable depth/float RTs, 32 MiB otherwise.
        assert_eq!(image_dedicated_threshold(false, 4096, true), 8 * MIB);
        assert_eq!(image_dedicated_threshold(false, 4096, false), 32 * MIB);
        assert_eq!(image_dedicated_threshold(false, 2048, true), 32 * MIB);

        // <= 6 GiB GPU preserves 4 MiB (>= 4096) / 16 MiB (< 4096).
        assert_eq!(image_dedicated_threshold(true, 4096, true), 4 * MIB);
        assert_eq!(image_dedicated_threshold(true, 4096, false), 4 * MIB);
        assert_eq!(image_dedicated_threshold(true, 2048, true), 16 * MIB);
    }
}
