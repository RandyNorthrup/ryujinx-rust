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

use std::collections::HashSet;
use std::ffi::{CStr, c_char};
use std::sync::{Arc, Mutex};

use ash::vk::Handle as _;
use ash::{Device, Entry, Instance, vk};
use ryujinx_graphics_gal::{Capabilities, TargetApi};

use crate::compute_prewarm::ComputePrewarmer;
use crate::driver_cache::DriverPipelineCache;
use crate::memory::Allocator;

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
#[derive(Default)]
struct LiveDescriptorHandles {
    image_views: HashSet<u64>,
    buffer_views: HashSet<u64>,
    samplers: HashSet<u64>,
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
    memory_budget: bool,
    push_descriptor: bool,
    formats_4444: bool,
    vertex_attribute_divisor: bool,
    provoking_vertex: bool,
    line_rasterization: bool,
    conditional_rendering: bool,
    external_memory_host: bool,
}

/// Lowers the current worker thread's OS scheduling priority so background LTO
/// pipeline compilation never steals CPU time from `GPU.MainThread` or guest cores.
fn lower_current_thread_priority() {
    ryujinx_common::system_interop::lower_current_thread_priority();
}

/// Tracks foreground `gal-render` pipeline compilations so background compute
/// pre-warming yields CPU cores, driver locks, and driver compiler memory to them.
pub(crate) struct ForegroundCompiles {
    /// Number of compilations currently in flight.
    active: std::sync::atomic::AtomicUsize,
    /// Microseconds since `epoch` when the latest compilation finished (`0` if none
    /// yet).
    last_end_us: std::sync::atomic::AtomicU64,
    epoch: std::time::Instant,
}

impl Default for ForegroundCompiles {
    fn default() -> Self {
        Self {
            active: std::sync::atomic::AtomicUsize::new(0),
            last_end_us: std::sync::atomic::AtomicU64::new(0),
            epoch: std::time::Instant::now(),
        }
    }
}

impl ForegroundCompiles {
    /// Cooldown after a compilation, so multi-PSO burst frames finish before
    /// background pre-warm resumes.
    const COOLDOWN_US: u64 = 200_000;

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

    /// Whether a compilation is in flight or finished within the cooldown.
    pub(crate) fn is_busy(&self) -> bool {
        self.is_active()
            || (self.last_end_us.load(std::sync::atomic::Ordering::Acquire) != 0
                && self.idle_us() < Self::COOLDOWN_US)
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
        view != vk::ImageView::null() && self.guard.image_views.contains(&view.as_raw())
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
        if view != vk::BufferView::null() && self.guard.buffer_views.contains(&view.as_raw()) {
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

/// A live Vulkan context: instance, chosen device, queue, allocator, batched
/// command recorder, and pipeline/render-pass/layout caches.
///
/// Dropping it drains GPU work and tears down caches, resources, the allocator,
/// the device, and the instance in strict Vulkan dependency order.
#[allow(clippy::struct_excessive_bools)]
pub struct VulkanDevice {
    /// Batched command buffer pool, active render pass tracker, and sync manager.
    recorder: parking_lot::Mutex<crate::cb_pool::CommandRecorder>,
    /// Lock-free mirror of `CommandRecorder::current_submission_id` for zero-lock
    /// submission snapshots in draw/dispatch and buffer hazard fast paths.
    current_submission_atomic: std::sync::atomic::AtomicU64,
    /// Lock-free mirror of `CommandRecorder::retired_submission_id` for zero-lock
    /// buffer hazard fast-path checks in `BufferRegistry::set_data`.
    retired_submission_atomic: std::sync::atomic::AtomicU64,
    /// Lock-free mirror of `CommandRecorder::highest_retired_sync` for zero-lock
    /// `get_current_sync` and fast-path `wait_sync`.
    highest_retired_sync_atomic: std::sync::atomic::AtomicU64,
    /// Leaf read-mostly mirror of `CommandRecorder::syncs` (`guest_sync_id -> sub_id`)
    /// so `wait_sync` can resolve submitted syncs and wait directly on `timeline_sem`
    /// without ever acquiring `self.recorder`. Lock order: ALWAYS `recorder -> sync_sub_map`.
    sync_sub_map: parking_lot::RwLock<std::collections::HashMap<u64, u64>>,
    /// Monotonic base instant for throttling repeated non-blocking fence polls.
    epoch_instant: std::time::Instant,
    /// Microseconds since `epoch_instant` of the last non-blocking fence poll
    /// (`0` = never polled or reset by a new submission/retirement).
    last_nonblocking_reclaim_us: std::sync::atomic::AtomicU64,
    /// Highest submission id that executed a graphics draw or compute dispatch
    /// whose SPIR-V uses `PhysicalStorageBufferAddresses` (BDA), so
    /// `BufferRegistry::set_data` orders CPU updates to BDA-exposed buffers
    /// through GPU transfers instead of tearing live mapped memory.
    last_bda_submission_atomic: std::sync::atomic::AtomicU64,
    /// Monotonic epoch incremented each time `CommandRecorder::end_render_pass`
    /// flushes deferred mid-pass buffer mirror copies into canonical `VkBuffer`s.
    mirror_epoch_atomic: std::sync::atomic::AtomicU64,
    /// Lock-free flag indicating whether `CommandRecorder` currently holds
    /// queued mid-render-pass buffer mirror copies waiting to flush to canonical
    /// `VkBuffer`s (lets BDA draws skip closing open render passes when clean).
    has_deferred_mirrors: std::sync::atomic::AtomicBool,
    /// Lock-free flag indicating whether any queued mid-render-pass buffer
    /// mirror targets a `bda_exposed` buffer, so non-BDA UBO/VB mirrors never
    /// force BDA draws to shatter open render passes.
    has_bda_deferred_mirrors: std::sync::atomic::AtomicBool,
    /// Lock-free mirror of `CommandRecorder::strict_flush_pending`, letting draws
    /// check for a deferred strict sync without an extra recorder lock.
    strict_flush_pending: std::sync::atomic::AtomicBool,
    /// Monotonic generation bumped whenever a buffer mirror is drained or a
    /// buffer is deleted/cleared, allowing `VulkanPipeline::resolve_buffers_for_draw`
    /// to reuse resolved `(vk::Buffer, offset, len)` entries across draws in the same `sub_id`.
    buf_resolve_gen_atomic: std::sync::atomic::AtomicU64,
    /// Per-handle-bucket atomic mirror generation (`handle.0 & 63`) bumped when
    /// a mid-render-pass mirror is recorded on that buffer so mirroring UBO ring
    /// buffer A never evicts unrelated cached VBs/IB/UBOs in `ResolvedBindings`.
    mirror_bucket_gen: [std::sync::atomic::AtomicU64; 64],
    /// Global atomic counter bumped whenever any buffer records a mid-pass mirror,
    /// enabling O(1) unchanged-binding fast-skip in `resolve_buffers_for_draw`.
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
    /// Live `VkImageView`/`VkBufferView`/`VkSampler` registry (leaf lock).
    live_handles: parking_lot::Mutex<LiveDescriptorHandles>,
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
    /// Driver-level pipeline-state-object cache for foreground graphics pipelines
    /// (everything `lto_pipeline_cache` does not cover). Destroyed in `Drop`.
    pipeline_cache: vk::PipelineCache,
    /// Second `VkPipelineCache` for work that also happens off the render thread:
    /// compute pipelines, pre-rasterization libraries, and background library
    /// compiles. Each of those kinds always uses this cache, so whatever one thread
    /// compiled is found by all others.
    lto_pipeline_cache: vk::PipelineCache,
    /// Loads and saves both caches (`vulkan_pso.bin`).
    driver_cache: Arc<DriverPipelineCache>,
    /// Compiles compute pipelines ahead of their first dispatch.
    compute_prewarm: Arc<ComputePrewarmer>,
    /// Set once the session is over: rendering is skipped, resources are still freed.
    shutting_down: std::sync::atomic::AtomicBool,
    /// Compute pipeline a dispatch may be waiting for in `compute_prewarm`, so that
    /// [`Self::begin_shutdown`] can end the wait.
    claiming_compute: parking_lot::Mutex<Option<crate::pipeline_cache::ComputePipelineKey>>,
    /// Held while `driver_cache` is being saved; `true` once that has happened.
    cache_saved: Arc<parking_lot::Mutex<bool>>,
    /// Microseconds since `epoch_instant` of the last background save of
    /// `driver_cache` (`0` if none yet).
    last_cache_save_us: std::sync::atomic::AtomicU64,
    /// Logical device.
    device: Device,
    /// The graphics+compute queue.
    queue: vk::Queue,
    /// The queue family index `queue` was taken from.
    queue_family_index: u32,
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
    /// The `VK_EXT_extended_dynamic_state` command loader (dynamic cull/front/
    /// topology/depth/stencil), eliminating 5x-10x PSO permutations.
    extended_dynamic_state: Option<ash::ext::extended_dynamic_state::Device>,
    /// The `VK_EXT_extended_dynamic_state2` command loader (dynamic depth-bias
    /// enable and primitive-restart enable).
    extended_dynamic_state2: Option<ash::ext::extended_dynamic_state2::Device>,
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
    /// Cumulative bytes spilled into non-`DEVICE_LOCAL` system memory.
    vram_spill_bytes: std::sync::atomic::AtomicU64,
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
    min_texel_buffer_offset_alignment: u64,
    max_texel_buffer_elements: u32,
    max_storage_buffer_range: u64,
    max_memory_allocation_count: u32,
    max_vertex_attrib_divisor: u32,
    non_coherent_atom_size: u64,
    /// Global `UPDATE_AFTER_BIND` descriptor pool budget (`maxUpdateAfterBindDescriptorsInAllPools`).
    max_uab_descriptors_in_all_pools: u64,
    /// Hardware non-`UPDATE_AFTER_BIND` per-set/per-stage descriptor limits used
    /// to keep inline Set 0..3 layouts in standard persistent descriptor pools.
    non_uab_descriptor_limits: crate::pipeline_cache::NonUabDescriptorLimits,
    /// Native physical-device subgroup size (`VkPhysicalDeviceSubgroupProperties::subgroupSize`).
    subgroup_size: u32,
    /// Required subgroup size pinned on compute pipelines via `VK_EXT_subgroup_size_control`
    /// (`Some(32)` to match Maxwell's 32-lane warp on variable-width GPUs like Intel Gen12+).
    compute_required_subgroup_size: Option<u32>,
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
    /// Bytes of guest buffers currently placed in VRAM.
    vram_buffer_bytes: std::sync::atomic::AtomicU64,
    /// Part of `vram_buffer_bytes` that the cached driver usage in
    /// `vram_budget_cache` does not include yet.
    vram_buffer_bytes_unseen: std::sync::atomic::AtomicU64,
    /// Bumped by every draw or dispatch that may write through raw device
    /// addresses, which leaves no trace on the buffers it writes.
    bda_write_gen: std::sync::atomic::AtomicU64,
    /// Set once a sparse buffer exists, since two buffer handles can then name the
    /// same memory.
    has_sparse_buffers: std::sync::atomic::AtomicBool,
    /// Reusable objects for [`Self::read_retired_buffer`].
    buffer_readback: parking_lot::Mutex<Option<BufferReadback>>,
    /// Lock-free cached GAL [`Format`] -> host-supported `VERTEX_BUFFER` `VkFormat`
    /// mapping (`i32::MIN` = uncached).
    vertex_format_cache: Box<[std::sync::atomic::AtomicI32; 256]>,
    /// Monotonic generation bumped whenever an attachment `VkImageView` is
    /// unregistered or invalidated, allowing `VulkanPipeline` to skip per-draw
    /// `live_handles` / `rp_cache` lock acquisitions when render targets are unchanged.
    live_handles_gen: std::sync::atomic::AtomicU64,
    /// Monotonic generation bumped whenever cached graphics pipelines are evicted
    /// from `pso_cache`, allowing `VulkanPipeline` to reuse its last bound
    /// `VkPipeline` without re-hashing or locking `pso_cache` on consecutive draws.
    pso_evict_gen: std::sync::atomic::AtomicU64,
    /// Intersection of physical-device color, depth, and stencil sample counts.
    supported_sample_counts: vk::SampleCountFlags,
    /// Toggle for async/GPL fast-link pipeline compilation (configurable per game).
    async_pipeline_compile: std::sync::atomic::AtomicBool,
    /// Optional async skip-draw toggle: skip drawing for 1 frame
    /// while a brand-new GPL shader library compiles off the GPU thread.
    skip_draw_while_compiling: std::sync::atomic::AtomicBool,
    /// Number of background pipeline/LTO compile jobs currently running.
    compiling_pipelines: Arc<std::sync::atomic::AtomicU64>,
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

/// VRAM that guest buffers must leave free, so textures and render targets never
/// run out because of them.
const VRAM_BUFFER_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;

/// How long teardown waits for compute pipelines that are being compiled.
const COMPUTE_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// Largest staging buffer kept between [`VulkanDevice::read_retired_buffer`] calls.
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
        /// `VK_EXT_index_type_uint8` — 8-bit unsigned index buffers (`UINT8_KHR`).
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
        Self::create(false)
    }

    /// Bring up a Vulkan context, preferring a device whose graphics queue can
    /// present to a headless surface (so the swapchain present path is usable),
    /// falling back to the default selection otherwise.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn new_present_capable() -> Result<Self, VulkanError> {
        Self::create(true)
    }

    #[allow(clippy::too_many_lines)]
    fn create(prefer_present: bool) -> Result<Self, VulkanError> {
        // SAFETY: `Entry::load` dynamically loads the system Vulkan loader; it is
        // unsafe only because it runs the loader's initialization. We hold the
        // returned `Entry` for the whole context lifetime.
        let entry = unsafe { Entry::load() }.map_err(|e| VulkanError::Loader(e.to_string()))?;

        let app_info = vk::ApplicationInfo::default()
            .api_version(vk::API_VERSION_1_2)
            .application_name(c"ryujinx-rust")
            .engine_name(c"ryujinx-rust");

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
        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&instance_ext_ptrs);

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

        // Optional device extensions enabled when supported (gated so devices
        // lacking them still create): swapchain (present path), transform feedback,
        // depth-clip control (the `[-1, 1]` clip depth range for `set_depth_mode`),
        // uint8 index buffers (`VK_EXT_index_type_uint8`), and robustness2
        // (`VK_EXT_robustness2` for out-of-bounds buffer/image access safety).
        let exts = Self::select_device_extensions(&instance, physical_device, surface_supported);
        let swapchain_supported = exts.swapchain;
        let tf_supported = exts.transform_feedback;
        let depth_clip_supported = exts.depth_clip_control;
        let uint8_idx = exts.uint8_index;
        let robustness2_supported = exts.robustness2;
        let custom_border_ext = exts.custom_border_color;
        let list_restart_ext = exts.primitive_topology_list_restart;
        let subgroup_size_control_ext = exts.subgroup_size_control;
        let shader_stencil_export_ext = exts.shader_stencil_export;
        let viewport_array2_ext = exts.viewport_array2;
        let gpl_ext = exts.graphics_pipeline_library;
        let eds1_ext = exts.extended_dynamic_state;
        let eds2_ext = exts.extended_dynamic_state2;
        let memory_budget_ext = exts.memory_budget;
        let push_descriptor_ext = exts.push_descriptor;
        let formats_4444_ext = exts.formats_4444;
        let vtx_divisor_ext = exts.vertex_attribute_divisor;
        let provoking_vertex_ext = exts.provoking_vertex;
        let line_rast_ext = exts.line_rasterization;
        let cond_render_ext = exts.conditional_rendering;
        let external_memory_host_ext = exts.external_memory_host;

        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities);
        let queue_infos = [queue_info];
        let mut depth_clip_features =
            vk::PhysicalDeviceDepthClipControlFeaturesEXT::default().depth_clip_control(true);
        let mut uint8_idx_features =
            vk::PhysicalDeviceIndexTypeUint8FeaturesEXT::default().index_type_uint8(true);

        // Query Vulkan 1.1 & 1.2 core features (`shaderDrawParameters`,
        // `drawIndirectCount`, non-uniform descriptor indexing, output layer/viewport)
        // plus optional `VK_EXT_robustness2` & extended features.
        let mut vk11_supported = vk::PhysicalDeviceVulkan11Features::default();
        let mut vk12_supported = vk::PhysicalDeviceVulkan12Features::default();
        let mut tf_query = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default();
        let mut robustness2_query = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut custom_border_query = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        let mut list_restart_query =
            vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default();
        let mut subgroup_size_ctrl_query =
            vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default();
        let mut gpl_features_query =
            vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut eds1_query = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
        let mut eds2_query = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
        let mut formats_4444_query = vk::PhysicalDevice4444FormatsFeaturesEXT::default();
        let mut vtx_divisor_query = vk::PhysicalDeviceVertexAttributeDivisorFeaturesEXT::default();
        let mut provoking_vtx_query = vk::PhysicalDeviceProvokingVertexFeaturesEXT::default();
        let mut line_rast_query = vk::PhysicalDeviceLineRasterizationFeaturesEXT::default();
        let mut cond_render_query = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
        let mut feats2_query = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut vk11_supported)
            .push_next(&mut vk12_supported);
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
        if subgroup_size_control_ext {
            feats2_query = feats2_query.push_next(&mut subgroup_size_ctrl_query);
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
        // SAFETY: `physical_device` came from `instance`.
        unsafe { instance.get_physical_device_features2(physical_device, &mut feats2_query) };
        let mut tf_features = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default()
            .transform_feedback(tf_query.transform_feedback != 0)
            .geometry_streams(tf_query.geometry_streams != 0);
        // Query subgroup properties & optional subgroup-size-control properties
        // up front so we can pin compute shaders to 32-lane warps (Maxwell warp
        // width) on variable-SIMD GPUs (e.g. Intel Xe SIMD8/16/32) when legal.
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut subgroup_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT::default();
        let mut gpl_props = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut push_desc_props = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
        let mut ext_host_mem_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut vtx_divisor_props =
            vk::PhysicalDeviceVertexAttributeDivisorPropertiesEXT::default();
        let mut vk12_props = vk::PhysicalDeviceVulkan12Properties::default();
        let mut props2_pre = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut vk12_props)
            .push_next(&mut subgroup_props);
        if subgroup_size_control_ext {
            props2_pre = props2_pre.push_next(&mut subgroup_ctrl_props);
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
        // SAFETY: `physical_device` came from `instance`.
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2_pre) };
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
        let subgroup_size = subgroup_props.subgroup_size.max(1);
        // Only pin compute subgroup size to 32 when the device's own reported
        // `subgroup_size` is already 32 (so compute and graphics shaders share
        // the exact same `shader_subgroup_size` reported to the translator;
        // matches C# `VulkanRenderer.cs:818` and prevents Intel Xe SIMD8/16
        // graphics shaders from mis-compiling with 32-lane shuffle math).
        let compute_required_subgroup_size = (subgroup_size == 32
            && subgroup_size_control_ext
            && subgroup_size_ctrl_query.subgroup_size_control != 0
            && subgroup_ctrl_props.min_subgroup_size <= 32
            && subgroup_ctrl_props.max_subgroup_size >= 32
            && subgroup_ctrl_props
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
            && u64::from(subgroup_ctrl_props.max_compute_workgroup_subgroups) * 32 >= 1024)
            .then_some(32u32);
        let subgroup_size_ctrl_supported = compute_required_subgroup_size.is_some();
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
                .compute_full_subgroups(
                    subgroup_size_ctrl_supported
                        && subgroup_size_ctrl_query.compute_full_subgroups != 0,
                );
        let mut gpl_enabled = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
            .graphics_pipeline_library(gpl_supported);
        let mut eds1_enabled = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default()
            .extended_dynamic_state(eds1_supported);
        let mut eds2_enabled = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default()
            .extended_dynamic_state2(eds2_supported);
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

        // Counter-query + core graphics features gated on device support.
        // SAFETY: `physical_device` belongs to `instance`.
        let queue_can_sparse = unsafe {
            instance
                .get_physical_device_queue_family_properties(physical_device)
                .get(queue_family_index as usize)
                .is_some_and(|p| p.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING))
        };
        let (enabled_features, counter_caps) = Self::counter_query_features(
            &instance,
            physical_device,
            tf_supported,
            queue_can_sparse,
        );
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&exts.ptrs)
            .enabled_features(&enabled_features)
            .push_next(&mut vk11_enabled)
            .push_next(&mut vk12_enabled);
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
        if subgroup_size_ctrl_supported {
            device_info = device_info.push_next(&mut subgroup_size_ctrl_enabled);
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

        // The transform-feedback and extended dynamic state command loaders
        // (present iff each extension was enabled above).
        let transform_feedback =
            tf_supported.then(|| ash::ext::transform_feedback::Device::new(&instance, &device));
        let conditional_rendering = cond_render_supported
            .then(|| ash::ext::conditional_rendering::Device::new(&instance, &device));
        let extended_dynamic_state = eds1_supported
            .then(|| ash::ext::extended_dynamic_state::Device::new(&instance, &device));
        let extended_dynamic_state2 = eds2_supported
            .then(|| ash::ext::extended_dynamic_state2::Device::new(&instance, &device));
        let push_descriptor = (push_descriptor_ext && max_push_descriptors > 0)
            .then(|| ash::khr::push_descriptor::Device::new(&instance, &device));
        let external_memory_host = (external_memory_host_ext
            && min_imported_host_pointer_alignment > 0)
            .then(|| ash::ext::external_memory_host::Device::new(&instance, &device));

        // SAFETY: `queue_family_index` was validated by `select_device` and
        // requested above; index 0 always exists for a created queue.
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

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

        let mut allocator = Self::create_allocator(
            &instance,
            &device,
            physical_device,
            buffer_device_address_supported,
            primary_vram_bytes,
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

        // Driver pipeline-state-object caches: one for the render thread and one for
        // everything that is also compiled elsewhere (less driver mutex contention on
        // Intel/AMD).
        // SAFETY: valid create info; destroyed in `Drop` before the device.
        let pipeline_cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .unwrap_or(vk::PipelineCache::null());
        let lto_pipeline_cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .unwrap_or(vk::PipelineCache::null());
        let driver_cache = Arc::new(DriverPipelineCache::new(
            device.clone(),
            pipeline_cache,
            lto_pipeline_cache,
        ));
        let foreground_compiles = Arc::new(ForegroundCompiles::default());
        let compute_prewarm = Arc::new(ComputePrewarmer::new(
            device.clone(),
            lto_pipeline_cache,
            Arc::clone(&driver_cache),
            Arc::clone(&foreground_compiles),
        ));

        let mut initial_live = LiveDescriptorHandles::default();
        initial_live.image_views.insert(dummy.image_view.as_raw());
        initial_live
            .image_views
            .insert(dummy.image_view_2d_array.as_raw());
        initial_live
            .image_views
            .insert(dummy.image_view_cube.as_raw());
        if let Some(ca) = dummy.image_view_cube_array {
            initial_live.image_views.insert(ca.as_raw());
        }
        initial_live
            .image_views
            .insert(dummy.image_view_1d.as_raw());
        initial_live
            .image_views
            .insert(dummy.image_view_1d_array.as_raw());
        initial_live
            .image_views
            .insert(dummy.image_view_3d.as_raw());
        initial_live.buffer_views.insert(dummy.buffer_view.as_raw());
        initial_live.samplers.insert(dummy.sampler.as_raw());

        // SAFETY: `physical_device` came from `instance`.
        let phys_props = unsafe { instance.get_physical_device_properties(physical_device) };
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
        let max_memory_allocation_count = phys_props.limits.max_memory_allocation_count;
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

        let result = Self {
            recorder: parking_lot::Mutex::new(recorder),
            current_submission_atomic: std::sync::atomic::AtomicU64::new(1),
            retired_submission_atomic: std::sync::atomic::AtomicU64::new(0),
            highest_retired_sync_atomic: std::sync::atomic::AtomicU64::new(0),
            sync_sub_map: parking_lot::RwLock::new(std::collections::HashMap::new()),
            epoch_instant: std::time::Instant::now(),
            last_nonblocking_reclaim_us: std::sync::atomic::AtomicU64::new(0),
            last_bda_submission_atomic: std::sync::atomic::AtomicU64::new(0),
            mirror_epoch_atomic: std::sync::atomic::AtomicU64::new(1),
            has_deferred_mirrors: std::sync::atomic::AtomicBool::new(false),
            has_bda_deferred_mirrors: std::sync::atomic::AtomicBool::new(false),
            strict_flush_pending: std::sync::atomic::AtomicBool::new(false),
            buf_resolve_gen_atomic: std::sync::atomic::AtomicU64::new(1),
            mirror_bucket_gen: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(1)),
            mirror_write_gen_atomic: std::sync::atomic::AtomicU64::new(1),
            buf_delete_gen_atomic: std::sync::atomic::AtomicU64::new(1),
            timeline_sem,
            sparse_timeline_sem,
            sparse_timeline_val: std::sync::atomic::AtomicU64::new(0),
            pending_sparse_wait_val: std::sync::atomic::AtomicU64::new(0),
            live_handles: parking_lot::Mutex::new(initial_live),
            sampler_cache: parking_lot::Mutex::new(std::collections::HashMap::new()),
            rp_cache: parking_lot::Mutex::new(crate::render_pass::RenderPassCache::default()),
            layout_cache: parking_lot::Mutex::new(
                crate::pipeline_cache::PipelineLayoutCache::default(),
            ),
            pso_cache: parking_lot::Mutex::new(crate::pipeline_cache::PipelineCacheStore::default()),
            msaa_copy: parking_lot::Mutex::new(None),
            dummy,
            allocator: Some(Mutex::new(allocator)),
            pipeline_cache,
            lto_pipeline_cache,
            driver_cache,
            compute_prewarm,
            shutting_down: std::sync::atomic::AtomicBool::new(false),
            claiming_compute: parking_lot::Mutex::new(None),
            cache_saved: Arc::new(parking_lot::Mutex::new(false)),
            last_cache_save_us: std::sync::atomic::AtomicU64::new(0),
            device,
            queue,
            queue_family_index,
            physical_device,
            device_name,
            swapchain_supported,
            headless_surface_supported,
            transform_feedback,
            conditional_rendering,
            extended_dynamic_state,
            extended_dynamic_state2,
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
            primary_vram_heap_index,
            primary_vram_bytes,
            non_device_local_type_mask,
            last_oom_reclaim_us: std::sync::atomic::AtomicU64::new(0),
            vram_spill_count: std::sync::atomic::AtomicU64::new(0),
            vram_spill_bytes: std::sync::atomic::AtomicU64::new(0),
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
            ),
            max_sampler_anisotropy,
            max_sampler_lod_bias,
            timestamp_period_ns,
            min_texel_buffer_offset_alignment,
            max_texel_buffer_elements,
            max_storage_buffer_range,
            max_memory_allocation_count,
            max_vertex_attrib_divisor,
            non_coherent_atom_size,
            max_uab_descriptors_in_all_pools,
            non_uab_descriptor_limits,
            subgroup_size,
            compute_required_subgroup_size,
            prefer_cached_host_buffers,
            guest_buffers_in_vram,
            vram_buffer_bytes: std::sync::atomic::AtomicU64::new(0),
            vram_buffer_bytes_unseen: std::sync::atomic::AtomicU64::new(0),
            bda_write_gen: std::sync::atomic::AtomicU64::new(0),
            has_sparse_buffers: std::sync::atomic::AtomicBool::new(false),
            buffer_readback: parking_lot::Mutex::new(None),
            vertex_format_cache: Box::new(std::array::from_fn(|_| {
                std::sync::atomic::AtomicI32::new(i32::MIN)
            })),
            live_handles_gen: std::sync::atomic::AtomicU64::new(1),
            pso_evict_gen: std::sync::atomic::AtomicU64::new(1),
            supported_sample_counts,
            async_pipeline_compile: std::sync::atomic::AtomicBool::new(true),
            skip_draw_while_compiling: std::sync::atomic::AtomicBool::new(false),
            compiling_pipelines: Arc::new(std::sync::atomic::AtomicU64::new(0)),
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
    fn select_device_extensions(
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
        headless_supported: bool,
    ) -> OptionalDeviceExtensions {
        // SAFETY: `physical_device` came from `instance`.
        let device_exts =
            unsafe { instance.enumerate_device_extension_properties(physical_device) }
                .unwrap_or_default();
        let swapchain =
            headless_supported && has_extension(&device_exts, ash::khr::swapchain::NAME);
        let transform_feedback = has_extension(&device_exts, ash::ext::transform_feedback::NAME);
        let depth_clip_control = has_extension(&device_exts, ash::ext::depth_clip_control::NAME);
        let uint8_index = has_extension(&device_exts, ash::ext::index_type_uint8::NAME);
        let robustness2 = has_extension(&device_exts, ash::ext::robustness2::NAME);
        let custom_border_color = has_extension(&device_exts, ash::ext::custom_border_color::NAME);
        let primitive_topology_list_restart = has_extension(
            &device_exts,
            ash::ext::primitive_topology_list_restart::NAME,
        );
        let subgroup_size_control =
            has_extension(&device_exts, ash::ext::subgroup_size_control::NAME);
        let shader_stencil_export =
            has_extension(&device_exts, ash::ext::shader_stencil_export::NAME);
        let viewport_array2 = has_extension(&device_exts, ash::nv::viewport_array2::NAME);
        let graphics_pipeline_library =
            has_extension(&device_exts, ash::khr::pipeline_library::NAME)
                && has_extension(&device_exts, ash::ext::graphics_pipeline_library::NAME);
        let extended_dynamic_state =
            has_extension(&device_exts, ash::ext::extended_dynamic_state::NAME);
        let extended_dynamic_state2 =
            has_extension(&device_exts, ash::ext::extended_dynamic_state2::NAME);
        let memory_budget = has_extension(&device_exts, ash::ext::memory_budget::NAME);
        let push_descriptor = has_extension(&device_exts, ash::khr::push_descriptor::NAME);
        let formats_4444 = has_extension(&device_exts, c"VK_EXT_4444_formats");
        let vertex_attribute_divisor =
            has_extension(&device_exts, c"VK_EXT_vertex_attribute_divisor");
        let provoking_vertex = has_extension(&device_exts, c"VK_EXT_provoking_vertex");
        let line_rasterization = has_extension(&device_exts, c"VK_EXT_line_rasterization");
        let conditional_rendering =
            has_extension(&device_exts, ash::ext::conditional_rendering::NAME);
        let external_memory_host =
            has_extension(&device_exts, ash::ext::external_memory_host::NAME);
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
        if uint8_index {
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
        if conditional_rendering {
            ptrs.push(ash::ext::conditional_rendering::NAME.as_ptr());
        }
        if external_memory_host {
            ptrs.push(ash::ext::external_memory_host::NAME.as_ptr());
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
            memory_budget,
            push_descriptor,
            formats_4444,
            vertex_attribute_divisor,
            provoking_vertex,
            line_rasterization,
            conditional_rendering,
            external_memory_host,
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

    /// Create the device-memory allocator backing texture/buffer allocations.
    /// Uses tighter 16 MiB device / 8 MiB host slabs on `<= 6 GiB` discrete
    /// GPUs to slash suballocator slab fragmentation slack on 4 GiB cards at 4K.
    fn create_allocator(
        instance: &Instance,
        device: &Device,
        physical_device: vk::PhysicalDevice,
        buffer_device_address: bool,
        primary_vram_bytes: u64,
    ) -> Allocator {
        let (device_slab, host_slab) =
            if primary_vram_bytes > 0 && primary_vram_bytes <= 6 * 1024 * 1024 * 1024 {
                (16 * 1024 * 1024, 8 * 1024 * 1024)
            } else {
                (64 * 1024 * 1024, 32 * 1024 * 1024)
            };
        Allocator::new(
            instance,
            device,
            physical_device,
            buffer_device_address,
            device_slab,
            host_slab,
        )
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

    /// Whether `VK_EXT_index_type_uint8` is enabled.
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

    /// Returns `true` when the primary `DEVICE_LOCAL` VRAM heap is `<= 6 GiB`
    /// (e.g., 4 GiB GTX 1650 / RX 6400 / entry laptop GPUs).
    #[inline]
    #[must_use]
    pub(crate) const fn is_low_vram_device(&self) -> bool {
        self.primary_vram_bytes > 0 && self.primary_vram_bytes <= 6 * 1024 * 1024 * 1024
    }

    /// Returns `true` when the primary discrete `DEVICE_LOCAL` VRAM heap is
    /// `<= 4.5 GiB` (e.g. 4 GiB GTX 1650 / RX 6400) with a separate system-RAM
    /// overflow heap.
    #[inline]
    #[must_use]
    const fn is_very_low_vram_discrete(&self) -> bool {
        self.non_device_local_type_mask != 0
            && self.primary_vram_bytes > 0
            && self.primary_vram_bytes <= 4608 * 1024 * 1024
    }

    /// Returns live `(used_vram_mib, budget_vram_mib)` for the primary
    /// device-local VRAM heap (queried via `VK_EXT_memory_budget` at up to
    /// 4 Hz, falling back to heap size when the extension is unavailable).
    #[must_use]
    pub fn vram_usage_mib(&self) -> (u64, u64) {
        const REFRESH: std::time::Duration = std::time::Duration::from_millis(250);
        {
            let cache = self.vram_budget_cache.lock();
            if cache.0.elapsed() < REFRESH && cache.2 > 0 {
                return (cache.1, cache.2);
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
            let budget_mib = budget_bytes / (1024 * 1024);
            self.vram_buffer_bytes_unseen
                .store(0, std::sync::atomic::Ordering::Relaxed);
            *self.vram_budget_cache.lock() = (std::time::Instant::now(), used_mib, budget_mib);
            (used_mib, budget_mib)
        } else {
            let total_bytes = if self.primary_vram_bytes > 0 {
                self.primary_vram_bytes
            } else {
                // SAFETY: `physical_device` came from `instance`.
                let props = unsafe {
                    self.instance
                        .get_physical_device_memory_properties(self.physical_device)
                };
                let count = (props.memory_heap_count as usize).min(props.memory_heaps.len());
                props.memory_heaps[..count]
                    .iter()
                    .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                    .map(|h| h.size)
                    .max()
                    .unwrap_or(0)
            };
            let total_mib = total_bytes / (1024 * 1024);
            *self.vram_budget_cache.lock() = (std::time::Instant::now(), 0, total_mib);
            (0, total_mib)
        }
    }

    /// Reserve VRAM for a guest buffer, or return `false` when it has to stay in
    /// host memory: on unified memory, when free VRAM cannot be measured, or when
    /// it would cut into the headroom or share kept for textures and render targets.
    fn reserve_vram_buffer(&self, bytes: u64) -> bool {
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
        let projected = used
            .saturating_add(self.vram_buffer_bytes_unseen.load(Relaxed))
            .saturating_add(bytes)
            .saturating_add(VRAM_BUFFER_HEADROOM_BYTES);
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

    /// Whether two buffer handles may name the same memory.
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

    /// Returns `(compiled_pipelines, compiling_pipelines, gpl_fast_links)`.
    #[must_use]
    pub fn pipeline_stats(&self) -> (u64, u64, u64) {
        (
            self.driver_cache.compiled(),
            self.compiling_pipelines
                .load(std::sync::atomic::Ordering::Relaxed),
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

    /// The transform-feedback extension command loader, if supported.
    #[must_use]
    pub(crate) const fn transform_feedback_loader(
        &self,
    ) -> Option<&ash::ext::transform_feedback::Device> {
        self.transform_feedback.as_ref()
    }

    /// Cumulative bytes spilled from `DEVICE_LOCAL` VRAM into system memory.
    #[must_use]
    pub(crate) fn vram_spill_bytes(&self) -> u64 {
        self.vram_spill_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The driver-level foreground `VkPipelineCache` handle.
    #[must_use]
    pub(crate) const fn pipeline_cache_handle(&self) -> vk::PipelineCache {
        self.pipeline_cache
    }

    /// The `VkPipelineCache` for compute pipelines, pre-rasterization libraries, and
    /// background library compiles, on every thread that compiles them.
    #[must_use]
    pub(crate) const fn lto_pipeline_cache_handle(&self) -> vk::PipelineCache {
        self.lto_pipeline_cache
    }

    /// Compiles compute pipelines ahead of their first dispatch.
    #[must_use]
    pub(crate) const fn compute_prewarm(&self) -> &Arc<ComputePrewarmer> {
        &self.compute_prewarm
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
        // Drop queued compute jobs immediately; running ones drain in `Drop`.
        let _ = self.compute_prewarm.stop(std::time::Duration::ZERO);
        let claiming = self.claiming_compute.lock();
        if let Some(key) = *claiming {
            self.compute_prewarm.release(key);
        }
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
        let cached = self.pso_cache().get_compute(key);
        if let Some(pipeline) = cached {
            return Ok(Some(pipeline));
        }
        let _fg_pso = self.begin_foreground_pso_compile();
        let claim_t0 =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        let claimed = self.claim_compute(key);
        if let Some(pipeline) = claimed {
            // Waiting for a worker stalls rendering just like compiling here does.
            if let Some(waited) = claim_t0
                .map(|t0| t0.elapsed())
                .filter(|waited| waited.as_millis() > 0)
            {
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
        let _in_use = self.driver_cache.try_begin_lto_compile();
        let result = self
            .pso_cache()
            .get_or_create_compute(self, key, module, uses_subgroups)
            .map(Some);
        self.compute_prewarm.release(key);
        result
    }

    /// Configures an on-disk persistence file for the driver's pipeline caches.
    ///
    /// If `path` already exists, its contents are loaded into the caches (drivers
    /// safely ignore stale or mismatched data). Compiled pipelines are written back
    /// to `path` after bursts of compiles and on [`Drop`]. Call this at session
    /// init, before pipelines are compiled concurrently.
    pub fn set_pipeline_cache_path(&self, path: std::path::PathBuf) {
        self.driver_cache.open(path);
    }

    /// Marks the start of a foreground `gal-render` PSO compilation.
    pub(crate) fn begin_foreground_pso_compile(&self) -> ForegroundPsoGuard<'_> {
        self.foreground_compiles.begin();
        ForegroundPsoGuard {
            compiles: &self.foreground_compiles,
        }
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
    /// compile pipelines: `lto_pipeline_cache` is left for the next save if a compute
    /// pipeline is being compiled against it, instead of waiting for the driver.
    pub fn save_pipeline_cache(&self) {
        Self::save_driver_cache(&self.driver_cache, &self.cache_saved, false);
    }

    /// Start [`Self::save_pipeline_cache`] on a worker thread. The save is dropped if
    /// [`Self::begin_shutdown`] gets there first; [`Self::finish_pipeline_cache`] makes
    /// up for that.
    pub(crate) fn save_pipeline_cache_in_background(&self) {
        let driver_cache = Arc::clone(&self.driver_cache);
        let cache_saved = Arc::clone(&self.cache_saved);
        self.spawn_background(Box::new(move || {
            Self::save_driver_cache(&driver_cache, &cache_saved, false);
        }));
    }

    /// The last save of a session: waits for one that is running, and only writes the
    /// file again (over 100 MiB for some games) if it is out of date.
    pub(crate) fn finish_pipeline_cache(&self) {
        Self::save_driver_cache(&self.driver_cache, &self.cache_saved, true);
    }

    fn save_driver_cache(
        driver_cache: &DriverPipelineCache,
        cache_saved: &parking_lot::Mutex<bool>,
        only_if_outdated: bool,
    ) {
        let mut saved = cache_saved.lock();
        if only_if_outdated && *saved && !driver_cache.has_unsaved() {
            return;
        }
        driver_cache.save();
        *saved = true;
    }

    /// Save the pipeline caches on a worker thread once a burst of compiles is over,
    /// so that a crash or a killed process does not throw its pipelines away.
    ///
    /// Background compiles count as part of the burst: some drivers keep the cache
    /// locked meanwhile. The compute workers save their own progress.
    fn save_pipeline_cache_when_settled(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        const SETTLE_US: u64 = 5_000_000;
        const INTERVAL_US: u64 = 60_000_000;
        if !self.driver_cache.has_unsaved() || self.foreground_compiles.is_active() {
            return;
        }
        let now_us = u64::try_from(self.epoch_instant.elapsed().as_micros()).unwrap_or(u64::MAX);
        let last_save_us = self.last_cache_save_us.load(Relaxed);
        if self.foreground_compiles.idle_us() < SETTLE_US
            || now_us.saturating_sub(last_save_us) < INTERVAL_US
            || self.compiling_pipelines.load(Relaxed) > 0
            || self.compute_prewarm.has_active_workers()
        {
            return;
        }
        self.last_cache_save_us.store(now_us, Relaxed);
        self.save_pipeline_cache_in_background();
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

    /// Current generation of graphics PSO evictions.
    #[must_use]
    pub(crate) fn pso_evict_gen(&self) -> u64 {
        self.pso_evict_gen
            .load(std::sync::atomic::Ordering::Acquire)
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

    /// Publish `(sync_id -> sub_id)` into the lock-free `wait_sync` lookup map.
    #[inline]
    pub(crate) fn record_sync_sub(&self, sync_id: u64, sub_id: u64) {
        self.sync_sub_map.write().insert(sync_id, sub_id);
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

    /// Lock-free current mid-render-pass buffer mirror epoch.
    #[inline]
    #[must_use]
    pub(crate) fn mirror_epoch_fast(&self) -> u64 {
        self.mirror_epoch_atomic
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Lock-free query of whether any mid-render-pass mirror copies are queued
    /// and awaiting flush back into canonical `VkBuffer`s.
    #[cfg(test)]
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
        self.has_bda_deferred_mirrors
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Update the lock-free BDA deferred-mirror presence flag.
    #[inline]
    pub(crate) fn set_has_bda_deferred_mirrors(&self, has: bool) {
        self.has_bda_deferred_mirrors
            .store(has, std::sync::atomic::Ordering::Release);
    }

    /// Lock-free query of whether a strict guest sync is waiting for the open
    /// render pass to end before its command buffer is submitted.
    #[inline]
    #[must_use]
    pub(crate) fn strict_flush_pending_fast(&self) -> bool {
        self.strict_flush_pending
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Update the lock-free deferred strict-sync flag (called by `CommandRecorder`).
    #[inline]
    pub(crate) fn set_strict_flush_pending(&self, pending: bool) {
        self.strict_flush_pending
            .store(pending, std::sync::atomic::Ordering::Release);
    }

    /// Increment the mid-render-pass buffer mirror epoch after flushing all
    /// deferred mirror copies into canonical `VkBuffer`s.
    #[inline]
    pub(crate) fn bump_mirror_epoch(&self) -> u64 {
        self.buf_resolve_gen_atomic
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.mirror_epoch_atomic
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            + 1
    }

    /// Lock-free generation of buffer resolution validity (bumped on mirror
    /// creation, mirror flush, or buffer deletion).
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

    /// Lock-free wait until the GPU timeline semaphore reaches `target_sub`.
    /// Caller must guarantee `target_sub` has already been submitted to `self.queue`.
    fn wait_timeline_value(&self, target_sub: u64, reason: u8) -> Result<(), VulkanError> {
        if target_sub == 0 || self.retired_submission_id_fast() >= target_sub {
            return Ok(());
        }
        // Fast non-blocking poll of the GPU timeline counter before blocking.
        // SAFETY: `timeline_sem` is a valid Vulkan 1.2 timeline semaphore;
        // `get_semaphore_counter_value` is thread-safe without holding `recorder`.
        let cur = unsafe { self.device.get_semaphore_counter_value(self.timeline_sem) }?;
        if cur >= target_sub {
            self.set_retired_submission_id_fast(cur);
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
        unsafe { self.device.wait_semaphores(&info, u64::MAX) }?;
        if let Some(t0) = wait_t0 {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            ryujinx_common::performance_counter::perf_prof::record_vk_wait_fence(ns);
            ryujinx_common::performance_counter::perf_prof::record_vk_wait_reason(reason, ns);
        }
        self.set_retired_submission_id_fast(target_sub);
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

    /// Lock the application-level graphics and compute pipeline cache.
    pub(crate) fn pso_cache(
        &self,
    ) -> parking_lot::MutexGuard<'_, crate::pipeline_cache::PipelineCacheStore> {
        self.pso_cache.lock()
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
        self.recorder.lock().flush(self)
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
    /// Uses the Vulkan 1.2 timeline semaphore and leaf `sync_sub_map` outside
    /// the `recorder` lock so guest CPU threads and `GPU.MainThread` never
    /// contend on `self.recorder` during buffer/query readbacks unless the
    /// target submission is still actively recording and needs a flush.
    pub(crate) fn wait_sync(&self, id: u64) {
        if id == 0 || id <= self.highest_retired_sync_fast() {
            return;
        }
        if self.timeline_sem != vk::Semaphore::null() {
            let maybe_sub = self.sync_sub_map.read().get(&id).copied();
            match maybe_sub {
                None => return,
                Some(sub_id) => {
                    if sub_id == 0 || sub_id <= self.retired_submission_id_fast() {
                        return;
                    }
                    if sub_id < self.current_submission_id_fast() {
                        let _ = self.wait_timeline_value(sub_id, 4);
                        return;
                    }
                }
            }
            let target_sub = self.recorder.lock().prepare_wait_sync(self, id);
            if let Some(sub_id) = target_sub {
                let _ = self.wait_timeline_value(sub_id, 4);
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
                let mut rec = self.recorder.lock();
                if rec.retired_submission_id() >= sub_id {
                    return Ok(());
                }
                if rec.has_active_slot() && sub_id >= rec.current_submission_id() {
                    let _ = rec.flush(self)?;
                }
                sub_id < rec.current_submission_id()
            };
            if submitted {
                return self.wait_timeline_value(sub_id, reason);
            }
            return Ok(());
        }
        self.recorder.lock().wait_or_flush_submission(self, sub_id)
    }

    /// Non-blockingly poll signaled in-flight fences and return the updated
    /// retired submission ID.
    #[must_use]
    pub(crate) fn reclaim_nonblocking(&self) -> u64 {
        self.recorder.lock().reclaim_nonblocking(self)
    }

    /// Throttled variant of [`Self::reclaim_nonblocking`] for hot buffer upload
    /// loops (`BufferRegistry::set_data`): skips locking `recorder` and issuing
    /// WDDM `vkGetFenceStatus` calls when an earlier non-blocking poll already
    /// ran within the last 200 µs without a new submission or retirement.
    #[inline]
    #[must_use]
    pub(crate) fn reclaim_nonblocking_throttled(&self) -> u64 {
        const POLL_INTERVAL_US: u64 = 200;
        let now_us = u64::try_from(self.epoch_instant.elapsed().as_micros())
            .unwrap_or(u64::MAX)
            .max(1);
        let last_us = self
            .last_nonblocking_reclaim_us
            .load(std::sync::atomic::Ordering::Relaxed);
        if last_us != 0 && now_us.saturating_sub(last_us) < POLL_INTERVAL_US {
            return self.retired_submission_id_fast();
        }
        self.last_nonblocking_reclaim_us
            .store(now_us, std::sync::atomic::Ordering::Relaxed);
        self.recorder.lock().reclaim_nonblocking(self)
    }

    /// Flush all pending GPU work, wait for retirement of all deferred resources,
    /// and release idle cached staging chunks to recover memory under OOM pressure.
    pub(crate) fn reclaim_memory_under_pressure(&self) {
        let now_us = u64::try_from(self.epoch_instant.elapsed().as_micros())
            .unwrap_or(u64::MAX)
            .max(1);
        self.last_oom_reclaim_us
            .store(now_us, std::sync::atomic::Ordering::Relaxed);
        {
            let mut rec = self.recorder.lock();
            let _ = rec.flush_and_wait(self);
            rec.release_free_staging(self);
        }
        if let Some(allocator) = self.allocator.as_ref() {
            let _ = allocator
                .lock()
                .expect("allocator lock")
                .reclaim_empty_blocks();
        }
    }

    /// Runs [`Self::reclaim_memory_under_pressure`] at most once per
    /// `cooldown_us` microseconds so burst overflow spilling into system RAM on
    /// 4 GiB GPUs does not stall the entire GPU pipeline on every allocation.
    /// Returns `true` if reclamation ran.
    fn reclaim_memory_under_pressure_with_cooldown(&self, cooldown_us: u64) -> bool {
        let now_us = u64::try_from(self.epoch_instant.elapsed().as_micros())
            .unwrap_or(u64::MAX)
            .max(1);
        let last_us = self
            .last_oom_reclaim_us
            .load(std::sync::atomic::Ordering::Relaxed);
        if last_us != 0 && now_us.saturating_sub(last_us) < cooldown_us {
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
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn allocate_resilient(
        &self,
        name: &'static str,
        requirements: vk::MemoryRequirements,
        location: gpu_allocator::MemoryLocation,
        linear: bool,
        dedicated: gpu_allocator::vulkan::AllocationScheme,
        fallback_location: Option<gpu_allocator::MemoryLocation>,
    ) -> Result<crate::memory::Allocation, VulkanError> {
        use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};

        let try_alloc =
            |reqs: vk::MemoryRequirements,
             loc: gpu_allocator::MemoryLocation,
             scheme: AllocationScheme|
             -> Result<crate::memory::Allocation, gpu_allocator::AllocationError> {
                self.allocator
                    .as_ref()
                    .expect("allocator")
                    .lock()
                    .expect("lock")
                    .allocate(&AllocationCreateDesc {
                        name,
                        requirements: reqs,
                        location: loc,
                        linear,
                        allocation_scheme: scheme,
                    })
            };

        // Allocate large resources directly so they do not fragment or pin
        // oversized suballocator slabs when freed (4 MiB on <= 6 GiB GPUs with
        // ample allocation limits so 4K/2K textures and RTs return 100% of
        // their VRAM immediately on eviction; 16 MiB on low-limit <= 6 GiB
        // GPUs; 32 MiB on > 6 GiB GPUs).
        let dedicated_threshold = if self.is_low_vram_device() {
            if self.max_memory_allocation_count >= 4096 {
                4 * 1024 * 1024
            } else {
                16 * 1024 * 1024
            }
        } else {
            32 * 1024 * 1024
        };
        let is_high_prio_rt = name == "texture_rt";
        let initial_scheme =
            if requirements.size >= dedicated_threshold || name == "texture_ded" || is_high_prio_rt
            {
                dedicated
            } else {
                AllocationScheme::GpuAllocatorManaged
            };

        // On 4 GiB discrete GPUs, reserve the last 96 MiB of fast GDDR5 for
        // high-priority 4K Render Targets / Depth Buffers (`texture_rt`) and
        // small hot textures by routing large (`>= 8 MiB`) read-only non-RT
        // sampled textures (e.g. BC7/ASTC terrain/skybox arrays) to L2-cached
        // system RAM once headroom dips below 96 MiB, preventing hard VRAM
        // exhaustion (`ERROR_DEVICE_LOST`) and PCIe spilling of active 4K RTs.
        let spill_bits = if location == gpu_allocator::MemoryLocation::GpuOnly {
            requirements.memory_type_bits & self.non_device_local_type_mask
        } else {
            0
        };
        if !is_high_prio_rt
            && name == "texture"
            && spill_bits != 0
            && requirements.size >= 8 * 1024 * 1024
            && self.is_very_low_vram_discrete()
        {
            let (used_mib, budget_mib) = self.vram_usage_mib();
            if budget_mib > 0 && budget_mib.saturating_sub(used_mib) < 96 {
                let mut spill_reqs = requirements;
                spill_reqs.memory_type_bits = spill_bits;
                if let Ok(alloc) = try_alloc(
                    spill_reqs,
                    gpu_allocator::MemoryLocation::Unknown,
                    dedicated,
                ) {
                    let cnt = self
                        .vram_spill_count
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                        + 1;
                    let total_bytes = self
                        .vram_spill_bytes
                        .fetch_add(alloc.size(), std::sync::atomic::Ordering::Relaxed)
                        + alloc.size();
                    if cnt == 1 {
                        tracing::info!(
                            name,
                            req_bytes = requirements.size,
                            used_mib,
                            budget_mib,
                            total_spill_mib = total_bytes / (1024 * 1024),
                            "VRAM RT reserve active; routing overflow sampled texture to system memory"
                        );
                    }
                    return Ok(alloc);
                }
            }
        }

        if let Ok(alloc) = try_alloc(requirements, location, initial_scheme) {
            return Ok(alloc);
        }

        let _ = self.reclaim_nonblocking();
        if let Ok(alloc) = try_alloc(requirements, location, initial_scheme) {
            return Ok(alloc);
        }

        // High-priority 4K render targets/depth buffers use a shorter 50 ms
        // reclaim cooldown (vs 250 ms for sampled textures) so active ROP
        // writes stay in fast GDDR5 without stalling back-to-back during bursts.
        let reclaimed_full = if is_high_prio_rt {
            self.reclaim_memory_under_pressure_with_cooldown(50_000)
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
            if let Ok(alloc) = try_alloc(requirements, alt, dedicated) {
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
            if let Ok(alloc) = spill_alloc {
                let cnt = self
                    .vram_spill_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    + 1;
                let total_bytes = self
                    .vram_spill_bytes
                    .fetch_add(alloc.size(), std::sync::atomic::Ordering::Relaxed)
                    + alloc.size();
                if cnt == 1 {
                    let (used_mib, budget_mib) = self.vram_usage_mib();
                    tracing::info!(
                        name,
                        req_bytes = requirements.size,
                        used_mib,
                        budget_mib,
                        total_spill_mib = total_bytes / (1024 * 1024),
                        "VRAM full; spilling overflow GPU resource to system memory"
                    );
                }
                return Ok(alloc);
            }
        }

        // If full blocking reclamation was skipped by the 250 ms throttle and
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
                if let Ok(alloc) = try_alloc(requirements, alt, dedicated) {
                    return Ok(alloc);
                }
            }
            if spill_bits != 0 {
                let mut spill_reqs = requirements;
                spill_reqs.memory_type_bits = spill_bits;
                if let Ok(alloc) = try_alloc(
                    spill_reqs,
                    gpu_allocator::MemoryLocation::Unknown,
                    dedicated,
                ) {
                    self.vram_spill_count
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.vram_spill_bytes
                        .fetch_add(alloc.size(), std::sync::atomic::Ordering::Relaxed);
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
                let spill_mib = self
                    .vram_spill_bytes
                    .load(std::sync::atomic::Ordering::Relaxed)
                    / (1024 * 1024);
                eprintln!(
                    "[diag-vk] vram={used_mib}/{budget_mib}MiB spill={spill_cnt}({spill_mib}MiB) | alloc={}MiB reserved={}MiB blocks={} allocs={} | by_name=[{}] | top=[{}]",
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
        self.save_pipeline_cache_when_settled();
        let mut rec = self.recorder.lock();
        // Keep any open frame draws and the present pass in a single command
        // buffer submission (1 WDDM `vkQueueSubmit` per frame instead of 2).
        rec.end_render_pass_reason(self, 9);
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

    /// Whether `view` is non-null and still a live (not retired) `VkImageView`.
    #[must_use]
    pub(crate) fn is_image_view_live(&self, view: vk::ImageView) -> bool {
        view != vk::ImageView::null()
            && self
                .live_handles
                .lock()
                .image_views
                .contains(&view.as_raw())
    }

    /// Unregister any descriptor/attachment handle carried by `resource` so no
    /// subsequent draw binds a retired or destroyed Vulkan handle.
    pub(crate) fn unregister_deferred_handle(&self, resource: &crate::cb_pool::DeferredResource) {
        use crate::cb_pool::DeferredResource;
        let removed = match resource {
            DeferredResource::ImageView(v) => {
                self.live_handles.lock().image_views.remove(&v.as_raw())
            }
            DeferredResource::BufferView(v) => {
                self.live_handles.lock().buffer_views.remove(&v.as_raw())
            }
            DeferredResource::Sampler(s) => self.live_handles.lock().samplers.remove(&s.as_raw()),
            _ => false,
        };
        if removed {
            self.live_handles_gen
                .fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// Defer destruction of `resource` until the current command buffer finishes.
    pub(crate) fn defer_drop(&self, resource: crate::cb_pool::DeferredResource, byte_weight: u64) {
        self.recorder.lock().defer_drop(self, resource, byte_weight);
    }

    /// Invalidate cached framebuffers referencing `view` and defer their cleanup.
    pub(crate) fn invalidate_view_framebuffers(&self, view: vk::ImageView) {
        let retired = self.rp_cache.lock().invalidate_view(view);
        if !retired.is_empty() {
            self.live_handles_gen
                .fetch_add(1, std::sync::atomic::Ordering::Release);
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
        let mut retired = self.pso_cache.lock().evict_program(program_id);
        retired.extend(
            self.compute_prewarm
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
        // SAFETY: as above.
        let mem = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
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
        caps.supports_astc_compression =
            features.texture_compression_astc_ldr == vk::TRUE && supports_astc_formats;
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
        caps.supports_separate_sampler = true;
        caps.supports_mismatching_view_format = true;
        caps.supports_geometry_shader = features.geometry_shader == vk::TRUE;
        caps.supports_transform_feedback = self.transform_feedback.is_some();
        caps.supports_image_load_formatted =
            features.shader_storage_image_read_without_format == vk::TRUE;
        caps.supports_layer_vertex_tessellation =
            self.features.contains(DeviceFeatures::SHADER_OUTPUT_LAYER);
        caps.supports_viewport_index_vertex_tessellation = self
            .features
            .contains(DeviceFeatures::SHADER_OUTPUT_VIEWPORT_INDEX);
        caps.supports_viewport_mask = self.features.contains(DeviceFeatures::VIEWPORT_ARRAY2);
        caps.supports_cubemap_view = features.image_cube_array == vk::TRUE;
        caps.supports_shader_barrier_divergence = !is_intel;
        caps.supports_shader_float16 = self.features.contains(DeviceFeatures::SHADER_FLOAT16);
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
        caps.gather_bias_precision = if cfg!(target_os = "windows") && (is_intel || is_amd) {
            i32::try_from(limits.sub_texel_precision_bits).unwrap_or(0)
        } else {
            0
        };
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
        rec.end_render_pass_reason(self, 9);
        let (_, cmd) = rec.ensure_recording(self)?;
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
        let info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(format)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: d,
            })
            .mip_levels(levels.clamp(1, max_mips))
            .array_layers(layers.max(1))
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create info; ownership transferred to caller.
        let image = unsafe { self.device.create_image(&info, None) }?;
        // SAFETY: image created above on this device.
        let reqs = unsafe { self.device.get_image_memory_requirements(image) };
        let is_rt = usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        );
        let alloc_name = if is_rt && reqs.size >= 4 * 1024 * 1024 {
            "texture_rt"
        } else {
            "texture"
        };
        let allocation = match self.allocate_resilient(
            alloc_name,
            reqs,
            MemoryLocation::GpuOnly,
            false,
            AllocationScheme::DedicatedImage(image),
            Some(MemoryLocation::CpuToGpu),
        ) {
            Ok(alloc) => alloc,
            Err(e) => {
                // SAFETY: image is not bound or referenced anywhere.
                unsafe { self.device.destroy_image(image, None) };
                return Err(e);
            }
        };
        // SAFETY: allocation satisfies image memory requirements.
        unsafe {
            self.device
                .bind_image_memory(image, allocation.memory(), allocation.offset())
        }?;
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
        self.live_handles.lock().image_views.insert(view.as_raw());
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

    /// Copy the full `width`x`height` colour image `src` (currently `src_layout`)
    /// into `dst` (currently `dst_layout`), leaving both in `GENERAL`. Used by
    /// `VulkanTexture::copy_to`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if command submission fails.
    /// Build a subresource-scoped `VkImageMemoryBarrier` targeting `(aspect, level, layer)`.
    fn subresource_barrier(
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        level: u32,
        layer: u32,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
    ) -> vk::ImageMemoryBarrier<'static> {
        vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(level)
                    .level_count(1)
                    .base_array_layer(layer)
                    .layer_count(1),
            )
    }

    /// Copy `width`x`height` texels from `src` `(src_level, src_layer)` to `dst`
    /// `(dst_level, dst_layer)` with matching `aspect`, leaving both in `GENERAL`.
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
        src_aspect: vk::ImageAspectFlags,
        src_level: u32,
        src_layer: u32,
        src_z: i32,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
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
            width,
            height,
            depth,
        )
    }

    /// Copy a sub-rectangle `(src_x, src_y, src_z)` -> `(dst_x, dst_y, dst_z)`
    /// of extent `(width, height, depth)` between two images using
    /// `vkCmdCopyImage`, leaving both in `GENERAL`. Safe when `src == dst`.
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
                let after = Self::subresource_barrier(
                    src,
                    src_aspect,
                    src_level,
                    src_layer,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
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
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        stages,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[after],
                    );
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
                let src_general = Self::subresource_barrier(
                    src,
                    src_aspect,
                    src_level,
                    src_layer,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                );
                let dst_general = Self::subresource_barrier(
                    dst,
                    dst_aspect,
                    dst_level,
                    dst_layer,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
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
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        stages,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[src_general, dst_general],
                    );
                }
            }
        })?;
        Ok(())
    }

    /// Copy a single-aspect image slice between mismatched aspects (e.g.
    /// `D32_SFLOAT <-> R32_SFLOAT` or `D16_UNORM <-> R16_UNORM`) via a
    /// transient device-local staging buffer on the GPU (`vkCmdCopyImageToBuffer`
    /// -> buffer barrier -> `vkCmdCopyBufferToImage`), leaving both images in
    /// `GENERAL` layout with zero CPU stall.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if buffer allocation or command recording fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_image_via_buffer(
        &self,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        src_aspect: vk::ImageAspectFlags,
        src_level: u32,
        src_layer: u32,
        src_z: i32,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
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
        let src_general = Self::subresource_barrier(
            src,
            src_aspect,
            src_level,
            src_layer,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::GENERAL,
        );
        let dst_general = Self::subresource_barrier(
            dst,
            dst_aspect,
            dst_level,
            dst_layer,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
        );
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
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    stages,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[src_general, dst_general],
                );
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
    /// Vulkan format via `vkCmdResolveImage`, leaving both in `GENERAL`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if command submission fails.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn resolve_image(
        &self,
        src: (vk::Image, vk::ImageLayout, u32, u32, i32, i32, i32),
        dst: (vk::Image, vk::ImageLayout, u32, u32, i32, i32, i32),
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
            let src_general = Self::subresource_barrier(
                src,
                vk::ImageAspectFlags::COLOR,
                src_level,
                src_layer,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::GENERAL,
            );
            let dst_general = Self::subresource_barrier(
                dst,
                vk::ImageAspectFlags::COLOR,
                dst_level,
                dst_layer,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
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
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    stages,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[src_general, dst_general],
                );
            }
        })?;
        Ok(())
    }

    /// Blit `src_region` of `src` (currently `src_layout`) into `dst_region` of
    /// `dst` (currently `dst_layout`) with optional `linear` filtering (scaling),
    /// leaving both in `GENERAL`. Each region is `[x0, y0, x1, y1]`. Used by
    /// `VulkanTexture::copy_to_region` and `VulkanPipeline::draw_texture`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if command submission fails.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
                let after = Self::subresource_barrier(
                    src,
                    src_aspect,
                    src_level,
                    src_layer,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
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
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        stages,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[after],
                    );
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
                let src_general = Self::subresource_barrier(
                    src,
                    src_aspect,
                    src_level,
                    src_layer,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                );
                let dst_general = Self::subresource_barrier(
                    dst,
                    dst_aspect,
                    dst_level,
                    dst_layer,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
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
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        stages,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[src_general, dst_general],
                    );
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
        image: vk::Image,
        old_layout: vk::ImageLayout,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<vk::ImageLayout, VulkanError> {
        self.upload_image_bytes(
            image,
            old_layout,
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

    /// Format-agnostic batched upload of `data` into `(level, layer)` of `image`,
    /// leaving it in `GENERAL`. Safe for arbitrary color/compressed/depth formats
    /// (zero-pads staging buffer if `data` is shorter than the Vulkan-required
    /// subresource byte size so `vkCmdCopyBufferToImage` never reads OOB).
    ///
    /// Honors `HOST_STRIDE_ALIGNMENT = 4` when `data` uses host-aligned row
    /// strides (as produced by `ryujinx-graphics-texture`), while remaining
    /// compatible with tightly packed callers when `data.len() < aligned_bytes`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn upload_image_bytes(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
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
        let device = &self.device;
        let to_dst = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(level)
                    .level_count(1)
                    .base_array_layer(layer)
                    .layer_count(1),
            );
        let to_general = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(level)
                    .level_count(1)
                    .base_array_layer(layer)
                    .layer_count(1),
            );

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
            let mut rec = self.recorder.lock();
            rec.end_render_pass_keep_mirrors(self, 7);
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
                let (_, cmd) = rec.ensure_recording(self)?;
                if y0 == 0 {
                    // SAFETY: `cmd` is recording outside a render pass.
                    unsafe { cmd_barrier(device, cmd, &to_dst) };
                }
                let mut dedicated_staging: Option<(vk::Buffer, crate::memory::Allocation)> = None;
                let (staging, staging_offset, dst_ptr) =
                    if let Some((buf, off, ptr)) = rec.alloc_staging(self, chunk_bytes, 256)? {
                        (buf, off, ptr)
                    } else {
                        let (buf, alloc) = self.create_host_buffer(
                            chunk_bytes,
                            vk::BufferUsageFlags::TRANSFER_SRC,
                            gpu_allocator::MemoryLocation::CpuToGpu,
                        )?;
                        let ptr = alloc
                            .mapped_ptr()
                            .expect("CpuToGpu mapped")
                            .as_ptr()
                            .cast::<u8>();
                        dedicated_staging = Some((buf, alloc));
                        (buf, 0u64, ptr)
                    };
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
                let depth_region = [vk::BufferImageCopy::default()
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
                    })];
                let stencil_region = [vk::BufferImageCopy::default()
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
                    })];
                // SAFETY: `cmd` is recording outside a render pass.
                unsafe {
                    device.cmd_copy_buffer_to_image(
                        cmd,
                        staging,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &depth_region,
                    );
                    device.cmd_copy_buffer_to_image(
                        cmd,
                        staging,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &stencil_region,
                    );
                }
                if let Some((buf, alloc)) = dedicated_staging {
                    rec.defer_drop(
                        self,
                        crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                        chunk_bytes as u64,
                    );
                }
                y0 += rows;
            }
            let (_, cmd) = rec.ensure_recording(self)?;
            // SAFETY: `cmd` is recording outside a render pass.
            unsafe { cmd_barrier(device, cmd, &to_general) };
            rec.note_command(self)?;
            drop(rec);
            return Ok(vk::ImageLayout::GENERAL);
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
        rec.end_render_pass_keep_mirrors(self, 7);
        let (_, cmd) = rec.ensure_recording(self)?;

        // Fast path: sub-allocate from the persistently-mapped staging ring
        // (zero `vkCreateBuffer` / allocator / `vkDestroyBuffer` churn).
        let mut dedicated_staging: Option<(vk::Buffer, crate::memory::Allocation)> = None;
        let (staging, staging_offset, dst_ptr) =
            if let Some((buf, off, ptr)) = rec.alloc_staging(self, byte_len, 256)? {
                (buf, off, ptr)
            } else {
                let (buf, alloc) = self.create_host_buffer(
                    byte_len,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    gpu_allocator::MemoryLocation::CpuToGpu,
                )?;
                let ptr = alloc
                    .mapped_ptr()
                    .expect("CpuToGpu mapped")
                    .as_ptr()
                    .cast::<u8>();
                dedicated_staging = Some((buf, alloc));
                (buf, 0u64, ptr)
            };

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
        // SAFETY: `cmd` is recording outside a render pass; `staging` stays
        // alive until this submission retires (either ring-managed or deferred).
        unsafe {
            cmd_barrier(device, cmd, &to_dst);
            device.cmd_copy_buffer_to_image(
                cmd,
                staging,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            );
            cmd_barrier(device, cmd, &to_general);
        }
        if let Some((buf, alloc)) = dedicated_staging {
            rec.defer_drop(
                self,
                crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                byte_len as u64,
            );
        }
        rec.note_command(self)?;
        drop(rec);
        Ok(vk::ImageLayout::GENERAL)
    }

    /// Upload multiple `(level, layer, z_offset, width, height, depth, data)`
    /// subresources into `image` with ONE leading `old_layout -> TRANSFER_DST_OPTIMAL`
    /// barrier, chunked staging copies (honoring 4-byte `HOST_STRIDE_ALIGNMENT`),
    /// and ONE trailing `TRANSFER_DST_OPTIMAL -> GENERAL` barrier.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::type_complexity
    )]
    pub(crate) fn upload_image_subresources_batch(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        vk_format: vk::Format,
        base_level: u32,
        level_count: u32,
        base_layer: u32,
        layer_count: u32,
        slices: &[(u32, u32, i32, u32, u32, u32, &[u8])],
    ) -> Result<vk::ImageLayout, VulkanError> {
        const MAX_CHUNK_BYTES: usize = 16 * 1024 * 1024;
        if slices.is_empty() {
            return Ok(old_layout);
        }
        let device = &self.device;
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
        let to_dst = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);
        let to_general = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);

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

        let mut rec = self.recorder.lock();
        rec.end_render_pass_keep_mirrors(self, 7);
        let (_, cmd) = rec.ensure_recording(self)?;
        // SAFETY: `cmd` is recording outside a render pass.
        unsafe { cmd_barrier(device, cmd, &to_dst) };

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

            let mut dedicated_staging: Option<(vk::Buffer, crate::memory::Allocation)> = None;
            let (staging, staging_offset, dst_ptr) =
                if let Some((buf, off, ptr)) = rec.alloc_staging(self, chunk_bytes, 256)? {
                    (buf, off, ptr)
                } else {
                    let (buf, alloc) = self.create_host_buffer(
                        chunk_bytes,
                        vk::BufferUsageFlags::TRANSFER_SRC,
                        gpu_allocator::MemoryLocation::CpuToGpu,
                    )?;
                    let ptr = alloc
                        .mapped_ptr()
                        .expect("CpuToGpu mapped")
                        .as_ptr()
                        .cast::<u8>();
                    dedicated_staging = Some((buf, alloc));
                    (buf, 0u64, ptr)
                };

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
                // SAFETY: `cmd` is recording outside a render pass; `staging` stays
                // alive until this submission retires.
                unsafe {
                    device.cmd_copy_buffer_to_image(
                        cmd,
                        staging,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &copies,
                    );
                }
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

        // SAFETY: `cmd` is recording outside a render pass.
        unsafe { cmd_barrier(device, cmd, &to_general) };
        rec.note_command(self)?;
        drop(rec);
        Ok(vk::ImageLayout::GENERAL)
    }

    /// Upload `pixels` into the `width`x`height` sub-region at `(x, y)` of
    /// `(level, layer)` of `image` (currently `old_layout`), leaving it in
    /// `GENERAL`. Uses `vk_format` to size and zero-pad the staging buffer.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if the upload fails.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn upload_pixels_region(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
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
        let device = &self.device;
        let to_dst = Self::subresource_barrier(
            image,
            aspect,
            level,
            layer,
            old_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let to_general = Self::subresource_barrier(
            image,
            aspect,
            level,
            layer,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
        );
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
            rec.end_render_pass_keep_mirrors(self, 7);
            let (_, cmd) = rec.ensure_recording(self)?;
            let mut dedicated_staging: Option<(vk::Buffer, crate::memory::Allocation)> = None;
            let (staging, staging_offset, dst_ptr) =
                if let Some((buf, off, ptr)) = rec.alloc_staging(self, byte_len, 256)? {
                    (buf, off, ptr)
                } else {
                    let (buf, alloc) = self.create_host_buffer(
                        byte_len,
                        vk::BufferUsageFlags::TRANSFER_SRC,
                        gpu_allocator::MemoryLocation::CpuToGpu,
                    )?;
                    let ptr = alloc
                        .mapped_ptr()
                        .expect("CpuToGpu mapped")
                        .as_ptr()
                        .cast::<u8>();
                    dedicated_staging = Some((buf, alloc));
                    (buf, 0u64, ptr)
                };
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
            // SAFETY: `cmd` is recording outside a render pass.
            unsafe {
                cmd_barrier(device, cmd, &to_dst);
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions,
                );
                cmd_barrier(device, cmd, &to_general);
            }
            if let Some((buf, alloc)) = dedicated_staging {
                rec.defer_drop(
                    self,
                    crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                    byte_len as u64,
                );
            }
            rec.note_command(self)?;
            drop(rec);
            return Ok(vk::ImageLayout::GENERAL);
        }
        let byte_len = pixels.len().max(min_bytes);
        let copy_aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspect
        };
        let mut rec = self.recorder.lock();
        rec.end_render_pass_keep_mirrors(self, 7);
        let (_, cmd) = rec.ensure_recording(self)?;

        let mut dedicated_staging: Option<(vk::Buffer, crate::memory::Allocation)> = None;
        let (staging, staging_offset, dst_ptr) =
            if let Some((buf, off, ptr)) = rec.alloc_staging(self, byte_len, 256)? {
                (buf, off, ptr)
            } else {
                let (buf, alloc) = self.create_host_buffer(
                    byte_len,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    gpu_allocator::MemoryLocation::CpuToGpu,
                )?;
                let ptr = alloc
                    .mapped_ptr()
                    .expect("CpuToGpu mapped")
                    .as_ptr()
                    .cast::<u8>();
                dedicated_staging = Some((buf, alloc));
                (buf, 0u64, ptr)
            };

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
        // SAFETY: `cmd` is recording outside a render pass; `staging` stays
        // alive until this submission retires.
        unsafe {
            cmd_barrier(device, cmd, &to_dst);
            device.cmd_copy_buffer_to_image(
                cmd,
                staging,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            );
            cmd_barrier(device, cmd, &to_general);
        }
        if let Some((buf, alloc)) = dedicated_staging {
            rec.defer_drop(
                self,
                crate::cb_pool::DeferredResource::Buffer(buf, Some(alloc)),
                byte_len as u64,
            );
        }
        rec.note_command(self)?;
        drop(rec);
        Ok(vk::ImageLayout::GENERAL)
    }

    /// Upload a batch of `(level, layer, x, y, z, width, height, pixels)` regions
    /// into `image` with a single leading `old_layout -> TRANSFER_DST_OPTIMAL`
    /// barrier and a single trailing `TRANSFER_DST_OPTIMAL -> GENERAL` barrier,
    /// packing up to 16 MiB of tile data per staging buffer & `vkCmdCopyBufferToImage`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn upload_pixels_regions_batch(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        vk_format: vk::Format,
        levels: u32,
        layers: u32,
        regions: &[(u32, u32, i32, i32, i32, u32, u32, &[u8])],
    ) -> Result<vk::ImageLayout, VulkanError> {
        const MAX_CHUNK_BYTES: usize = 16 * 1024 * 1024;
        if regions.is_empty() {
            return Ok(old_layout);
        }
        let device = &self.device;
        let copy_aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspect
        };
        let to_dst = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(0)
                    .level_count(levels.max(1))
                    .base_array_layer(0)
                    .layer_count(layers.max(1)),
            );
        let to_general = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(0)
                    .level_count(levels.max(1))
                    .base_array_layer(0)
                    .layer_count(layers.max(1)),
            );

        let mut rec = self.recorder.lock();
        rec.end_render_pass_keep_mirrors(self, 7);
        let (_, cmd) = rec.ensure_recording(self)?;
        // SAFETY: `cmd` is recording outside a render pass.
        unsafe { cmd_barrier(device, cmd, &to_dst) };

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

            let mut dedicated_staging: Option<(vk::Buffer, crate::memory::Allocation)> = None;
            let (staging, staging_offset, dst_ptr) =
                if let Some((buf, off, ptr)) = rec.alloc_staging(self, chunk_bytes, 256)? {
                    (buf, off, ptr)
                } else {
                    let (buf, alloc) = self.create_host_buffer(
                        chunk_bytes,
                        vk::BufferUsageFlags::TRANSFER_SRC,
                        gpu_allocator::MemoryLocation::CpuToGpu,
                    )?;
                    let ptr = alloc
                        .mapped_ptr()
                        .expect("CpuToGpu mapped")
                        .as_ptr()
                        .cast::<u8>();
                    dedicated_staging = Some((buf, alloc));
                    (buf, 0u64, ptr)
                };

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
                // SAFETY: `cmd` is recording outside a render pass; `staging` lives
                // until this submission retires.
                unsafe {
                    device.cmd_copy_buffer_to_image(
                        cmd,
                        staging,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &copies,
                    );
                }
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

        // SAFETY: `cmd` is recording outside a render pass.
        unsafe { cmd_barrier(device, cmd, &to_general) };
        rec.note_command(self)?;
        drop(rec);
        Ok(vk::ImageLayout::GENERAL)
    }

    /// Copy `(level, layer)` (`width`x`height`) of `image` (currently `src_layout`)
    /// into `buffer` at `buffer_offset`, leaving the image in `GENERAL`. Batched
    /// on the active command buffer (no CPU stall).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if command recording fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_image_to_buffer(
        &self,
        image: vk::Image,
        src_layout: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
        level: u32,
        layer: u32,
        z_offset: i32,
        buffer: vk::Buffer,
        buffer_offset: u64,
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
            let to_general = Self::subresource_barrier(
                image,
                aspect,
                level,
                layer,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::GENERAL,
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
                .size(vk::WHOLE_SIZE);
            // SAFETY: `cmd` is recording outside a render pass.
            unsafe {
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
                    vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[buf_barrier],
                    &[to_general],
                );
            }
        })?;
        Ok(vk::ImageLayout::GENERAL)
    }

    /// Download raw host-aligned bytes (`HOST_STRIDE_ALIGNMENT = 4`) of a
    /// `(base_level..base_level+levels)` x `(base_layer..base_layer+layers)`
    /// range of `image` back to host memory in a single submission (flushes
    /// active batched commands first), leaving the subresources in `GENERAL`.
    ///
    /// Matches `ryujinx-graphics-texture`'s linear layout: mip levels outer
    /// (`0..levels`), array layers inner (`0..layers`), depth slices inner,
    /// with each row padded to `HOST_STRIDE_ALIGNMENT` (4 bytes).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn download_image_subresources(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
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
            let (readback, readback_alloc) = self.create_host_buffer(
                total_bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
                gpu_allocator::MemoryLocation::GpuToCpu,
            )?;
            let device = &self.device;
            let to_src = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .old_layout(old_layout)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(aspect)
                        .base_mip_level(base_level)
                        .level_count(levels)
                        .base_array_layer(base_layer)
                        .layer_count(layers),
                );
            let to_general = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(aspect)
                        .base_mip_level(base_level)
                        .level_count(levels)
                        .base_array_layer(base_layer)
                        .layer_count(layers),
                );
            let result = self.one_time_submit(|cmd| {
                // SAFETY: `cmd` is recording outside a render pass.
                unsafe {
                    cmd_barrier(device, cmd, &to_src);
                    device.cmd_copy_image_to_buffer(
                        cmd,
                        image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        readback,
                        &regions,
                    );
                    cmd_barrier(device, cmd, &to_general);
                }
            });
            let data = result.map(|()| {
                self.invalidate_allocation(&readback_alloc, 0, total_bytes as u64);
                let ptr = readback_alloc.mapped_ptr().expect("GpuToCpu mapped");
                // SAFETY: fence waited; mapped region covers `total_bytes`.
                let raw =
                    unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), total_bytes) };
                crate::format_table::pack_depth_stencil_planes(
                    gal_format,
                    vk_format,
                    &raw[..depth_total_bytes],
                    &raw[stencil_base_off..stencil_base_off + total_texels],
                    total_texels,
                )
            });
            self.destroy_buffer_alloc(readback, readback_alloc);
            return data.map(|d| (d, vk::ImageLayout::GENERAL));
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

        let (readback, readback_alloc) = self.create_host_buffer(
            total_bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuToCpu,
        )?;
        let device = &self.device;
        let to_src = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .old_layout(old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(base_level)
                    .level_count(levels)
                    .base_array_layer(base_layer)
                    .layer_count(layers),
            );
        let to_general = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(base_level)
                    .level_count(levels)
                    .base_array_layer(base_layer)
                    .layer_count(layers),
            );
        let result = self.one_time_submit(|cmd| {
            // SAFETY: `cmd` is recording outside a render pass; `one_time_submit`
            // waits for completion before `readback` is mapped and read.
            unsafe {
                cmd_barrier(device, cmd, &to_src);
                device.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback,
                    &regions,
                );
                cmd_barrier(device, cmd, &to_general);
            }
        });
        let data = result.map(|()| {
            self.invalidate_allocation(&readback_alloc, 0, total_bytes as u64);
            let ptr = readback_alloc.mapped_ptr().expect("GpuToCpu mapped");
            // SAFETY: fence waited; mapped region covers `total_bytes`.
            let raw = unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), total_bytes) };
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
        });
        self.destroy_buffer_alloc(readback, readback_alloc);
        data.map(|d| (d, vk::ImageLayout::GENERAL))
    }

    /// Download raw host-aligned bytes of `(level, layer)` of `image` of `vk_format`
    /// back to host memory (flushes active batched commands first), leaving it in
    /// `GENERAL`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn download_image_bytes(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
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
            image, old_layout, aspect, gal_format, vk_format, width, height, depth, level, 1,
            layer, 1, z_offset,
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
        if !crate::format_table::buffer_vk_format_supports(
            &self.instance,
            self.physical_device,
            vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER,
            format,
        ) && !crate::format_table::buffer_vk_format_supports(
            &self.instance,
            self.physical_device,
            vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER,
            format,
        ) {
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
        let view = unsafe { self.device.create_buffer_view(&info, None) }?;
        self.live_handles.lock().buffer_views.insert(view.as_raw());
        Ok(view)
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
        let (buffer, reqs) = self.create_unbound_buffer(byte_len, usage, align)?;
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
        ) {
            Ok(alloc) => alloc,
            Err(e) => {
                // SAFETY: buffer is not bound or referenced anywhere.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        // SAFETY: the allocation satisfies the buffer's requirements.
        unsafe {
            self.device
                .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())
        }?;
        Ok((buffer, allocation))
    }

    /// Create a buffer without memory, returning it with its requirements widened
    /// to `align`.
    fn create_unbound_buffer(
        &self,
        byte_len: usize,
        usage: vk::BufferUsageFlags,
        align: u64,
    ) -> Result<(vk::Buffer, vk::MemoryRequirements), VulkanError> {
        let len = byte_len.max(1) as u64;
        let info = vk::BufferCreateInfo::default()
            .size(if align > 1 {
                len.div_ceil(align).saturating_mul(align)
            } else {
                len
            })
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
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
    ) -> Option<(vk::Buffer, crate::memory::Allocation)> {
        if !self.reserve_vram_buffer(byte_len as u64) {
            return None;
        }
        let created = self.create_vram_buffer(byte_len, usage, min_alignment.max(1));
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
    ) -> Option<(vk::Buffer, crate::memory::Allocation)> {
        use gpu_allocator::vulkan::{AllocationCreateDesc, AllocationScheme};
        const DEDICATED_BYTES: u64 = 4 * 1024 * 1024;

        let (buffer, reqs) = self.create_unbound_buffer(byte_len, usage, align).ok()?;
        // Memory backing sparse buffers must not be a dedicated allocation
        // (VUID-VkSparseMemoryBind-memory-01098).
        let dedicated =
            align == 1 && reqs.size >= DEDICATED_BYTES && self.max_memory_allocation_count >= 4096;
        let allocation = self
            .allocator
            .as_ref()
            .expect("allocator")
            .lock()
            .expect("lock")
            .allocate(&AllocationCreateDesc {
                name: "guest_buffer",
                requirements: reqs,
                location: gpu_allocator::MemoryLocation::GpuOnly,
                linear: true,
                allocation_scheme: if dedicated {
                    AllocationScheme::DedicatedBuffer(buffer)
                } else {
                    AllocationScheme::GpuAllocatorManaged
                },
            });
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
    /// batched command recorder, so other threads can keep recording.
    ///
    /// Only sees writes of submissions that have already retired. The caller keeps
    /// `src` alive during the call.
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
            *guard = Some(BufferReadback::new(&self.device, self.queue_family_index)?);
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
        {
            let _rec = self.recorder.lock();
            // SAFETY: queue access is synchronized through `self.recorder`; `cmd` is
            // executable and the fence unsignaled.
            unsafe { dev.queue_submit(self.queue, &submit, ctx.fence) }?;
        }
        // SAFETY: the fence was submitted above.
        unsafe {
            dev.wait_for_fences(&[ctx.fence], true, u64::MAX)?;
            dev.reset_fences(&[ctx.fence])?;
        }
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
            let bind_info = [vk::BindSparseInfo::default().buffer_binds(&buf_bind)];
            // `vkQueueBindSparse` is NOT implicitly ordered against `vkQueueSubmit`
            // even on the same queue (WDDM paging engine runs asynchronously). Wait
            // on a fence so page-table updates are 100% resident before any draw or
            // compute dispatch references `buffer`.
            // SAFETY: valid default fence create info; destroyed immediately below.
            let fence = unsafe {
                self.device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            };
            let fence = match fence {
                Ok(f) => f,
                Err(err) => {
                    // SAFETY: buffer was not exposed externally.
                    unsafe { self.device.destroy_buffer(buffer, None) };
                    return Err(err.into());
                }
            };
            let res = {
                let _rec = self.recorder.lock();
                // SAFETY: queue access externally synchronized via `self.recorder`;
                // every bound memory range is 64 KiB-aligned and live.
                unsafe { self.device.queue_bind_sparse(self.queue, &bind_info, fence) }
            };
            let wait_res = if res.is_ok() {
                // SAFETY: `fence` was submitted to `queue_bind_sparse` above.
                unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) }
            } else {
                Ok(())
            };
            // SAFETY: fence wait completed (or submit failed); safe to destroy.
            unsafe { self.device.destroy_fence(fence, None) };
            if let Err(err) = res.and(wait_res) {
                // SAFETY: buffer was not exposed externally.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(err.into());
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
    /// optional fallback to a non-`DEVICE_LOCAL` system-RAM memory type.
    pub(crate) fn allocate_sparse_memory_resilient(
        &self,
        size: u64,
        primary_type: u32,
        fallback_type: Option<u32>,
    ) -> Result<vk::DeviceMemory, VulkanError> {
        if let Ok(mem) = self.allocate_raw_memory(size, primary_type) {
            return Ok(mem);
        }
        let _ = self.reclaim_nonblocking();
        if let Ok(mem) = self.allocate_raw_memory(size, primary_type) {
            return Ok(mem);
        }
        let reclaimed_full = self.reclaim_memory_under_pressure_throttled();
        if reclaimed_full {
            if let Ok(mem) = self.allocate_raw_memory(size, primary_type) {
                return Ok(mem);
            }
        }
        if let Some(fb) = fallback_type {
            if let Ok(mem) = self.allocate_raw_memory(size, fb) {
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
                return Ok(mem);
            }
        }
        if !reclaimed_full {
            self.reclaim_memory_under_pressure();
            if let Ok(mem) = self.allocate_raw_memory(size, primary_type) {
                return Ok(mem);
            }
            if let Some(fb) = fallback_type {
                if let Ok(mem) = self.allocate_raw_memory(size, fb) {
                    self.vram_spill_count
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.vram_spill_bytes
                        .fetch_add(size, std::sync::atomic::Ordering::Relaxed);
                    return Ok(mem);
                }
            }
        }
        self.allocate_raw_memory(size, primary_type)
    }

    /// Binds one or more sparse image blocks and/or opaque mip-tail ranges via
    /// `vkQueueBindSparse`. When Vulkan 1.2 timeline semaphores are available,
    /// signals `sparse_timeline_sem` asynchronously and attaches a GPU-side wait
    /// to the next `vkQueueSubmit` (zero CPU fence stall!). Falls back to a
    /// fence wait only when timeline semaphores are unavailable.
    pub(crate) fn bind_sparse_image_memory(
        &self,
        image: vk::Image,
        image_binds: &[vk::SparseImageMemoryBind],
        opaque_binds: &[vk::SparseMemoryBind],
    ) -> Result<(), VulkanError> {
        if image_binds.is_empty() && opaque_binds.is_empty() {
            return Ok(());
        }
        let img_bind_info = [vk::SparseImageMemoryBindInfo::default()
            .image(image)
            .binds(image_binds)];
        let opaque_bind_info = [vk::SparseImageOpaqueMemoryBindInfo::default()
            .image(image)
            .binds(opaque_binds)];

        if self.sparse_timeline_sem != vk::Semaphore::null() {
            let sig_sems = [self.sparse_timeline_sem];
            let res = {
                let _rec = self.recorder.lock();
                // Allocate strictly monotonic signal value while holding `recorder`
                // so queue submission order matches timeline value order.
                let sig_val = self
                    .sparse_timeline_val
                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
                    + 1;
                let sig_vals = [sig_val];
                let mut timeline_info =
                    vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&sig_vals);
                let mut bind = vk::BindSparseInfo::default()
                    .signal_semaphores(&sig_sems)
                    .push_next(&mut timeline_info);
                if !image_binds.is_empty() {
                    bind = bind.image_binds(&img_bind_info);
                }
                if !opaque_binds.is_empty() {
                    bind = bind.image_opaque_binds(&opaque_bind_info);
                }
                let bind_infos = [bind];
                // SAFETY: queue access externally synchronized via `self.recorder`;
                // every bound slab range is alignment-aligned and live; timeline
                // signal values are strictly monotonic.
                let r = unsafe {
                    self.device
                        .queue_bind_sparse(self.queue, &bind_infos, vk::Fence::null())
                };
                if r.is_ok() {
                    self.pending_sparse_wait_val
                        .fetch_max(sig_val, std::sync::atomic::Ordering::Release);
                }
                r
            };
            res?;
            return Ok(());
        }

        let mut bind = vk::BindSparseInfo::default();
        if !image_binds.is_empty() {
            bind = bind.image_binds(&img_bind_info);
        }
        if !opaque_binds.is_empty() {
            bind = bind.image_opaque_binds(&opaque_bind_info);
        }
        let bind_infos = [bind];

        // SAFETY: valid fence create info; destroyed immediately below.
        let fence = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }?;
        let res = {
            let _rec = self.recorder.lock();
            // SAFETY: queue access externally synchronized via `self.recorder`;
            // every bound slab range is alignment-aligned and live.
            unsafe {
                self.device
                    .queue_bind_sparse(self.queue, &bind_infos, fence)
            }
        };
        let wait_res = if res.is_ok() {
            // SAFETY: `fence` was submitted to `queue_bind_sparse` above.
            unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) }
        } else {
            Ok(())
        };
        // SAFETY: fence wait completed (or submit failed); safe to destroy.
        unsafe { self.device.destroy_fence(fence, None) };
        res.and(wait_res)?;
        Ok(())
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

        // SAFETY: `physical_device` came from `instance`.
        let mem_props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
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
        Ok(unsafe { self.device.create_shader_module(&info, None) }?)
    }

    /// Destroy a shader module.
    pub(crate) fn destroy_shader_module(&self, module: vk::ShaderModule) {
        // SAFETY: `module` was created by this device and is destroyed once.
        unsafe { self.device.destroy_shader_module(module, None) };
    }

    /// Destroy a buffer and free its allocation.
    pub(crate) fn destroy_buffer_alloc(
        &self,
        buffer: vk::Buffer,
        allocation: crate::memory::Allocation,
    ) {
        // SAFETY: `buffer` created by this device, destroyed once.
        unsafe { self.device.destroy_buffer(buffer, None) };
        if let Some(allocator) = self.allocator.as_ref() {
            let _ = allocator.lock().expect("lock").free(allocation);
        }
    }

    /// Record a render pass that clears `image`, copy it into `buffer`, submit,
    /// and wait for completion. Helper for [`clear_and_read_back`].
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

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        // 0. Join background worker threads before destroying any Vulkan handles.
        //    Queued compiles are dropped; ones already running are kept, so that
        //    their result still makes it into `vulkan_pso.bin`.
        let compute_idle = self.compute_prewarm.stop(COMPUTE_DRAIN_TIMEOUT);
        self.pso_cache.lock().cancel_queued_compiles();
        if let Some(mut pool) = self.sync_gpl_worker.take() {
            pool.shutdown();
        }
        if let Some(mut pool) = self.worker_pool.take() {
            pool.shutdown();
        }
        // 1. Drain all in-flight command buffers and reclaim deferred drops.
        self.recorder.lock().destroy(self);
        if self.timeline_sem != vk::Semaphore::null() {
            // SAFETY: all GPU work completed in `recorder.destroy`.
            unsafe { self.device.destroy_semaphore(self.timeline_sem, None) };
        }
        if self.sparse_timeline_sem != vk::Semaphore::null() {
            // SAFETY: all GPU work completed in `recorder.destroy`.
            let _ = unsafe { self.device.device_wait_idle() };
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
        // 2. Destroy cached pipelines, layouts, framebuffers, render passes, and samplers.
        let msaa_copy = self.msaa_copy.lock().take();
        if let Some(mut msaa_copy) = msaa_copy {
            msaa_copy.destroy(self);
        }
        self.pso_cache.lock().destroy(self);
        if compute_idle {
            self.layout_cache.lock().destroy(self);
        }
        self.rp_cache.lock().destroy(self);
        for (_, (sampler, _)) in self.sampler_cache.lock().drain() {
            self.destroy_sampler(sampler);
        }
        // 3. Destroy fallback dummy resources while the allocator is still live.
        if let Some(allocator) = self.allocator.as_ref() {
            self.dummy.destroy(&self.device, allocator);
        }
        // 4. Persist `vulkan_pso.bin` before teardown. Merging a cache that is still
        //    being compiled against would block until the driver is done.
        if compute_idle {
            self.save_pipeline_cache();
        } else {
            self.driver_cache.save_without_lto();
        }
        // 5. The allocator must be dropped before the device it allocated from.
        self.allocator = None;
        if !compute_idle {
            // The driver is stuck in a very long compile. Leave it the device, the
            // caches, the layouts, and the loaded driver library instead of delaying
            // exit any further.
            tracing::warn!("compute pipeline still compiling at shutdown; leaking the device");
            std::mem::forget(self.entry.clone());
            return;
        }
        // SAFETY: GPU is completely idle and all child objects are destroyed.
        unsafe {
            self.device
                .destroy_pipeline_cache(self.lto_pipeline_cache, None);
            self.device
                .destroy_pipeline_cache(self.pipeline_cache, None);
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

/// Pipeline stages that can access an image of `aspect`: shaders, transfers, and
/// the attachment stages of that kind of image. Vertex fetch and indirect reads
/// are left out, so image barriers do not hold them up.
pub(crate) fn image_access_stages(aspect: vk::ImageAspectFlags) -> vk::PipelineStageFlags {
    let mut stages = vk::PipelineStageFlags::VERTEX_SHADER
        | vk::PipelineStageFlags::TESSELLATION_CONTROL_SHADER
        | vk::PipelineStageFlags::TESSELLATION_EVALUATION_SHADER
        | vk::PipelineStageFlags::GEOMETRY_SHADER
        | vk::PipelineStageFlags::FRAGMENT_SHADER
        | vk::PipelineStageFlags::COMPUTE_SHADER
        | vk::PipelineStageFlags::TRANSFER;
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
        let _ = std::fs::remove_file(&path);
        dev1.set_pipeline_cache_path(path.clone());
        dev1.save_pipeline_cache();
        drop(dev1);

        let bytes = std::fs::read(&path).expect("pipeline cache file written");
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
        if let Some(req) = dev.compute_required_subgroup_size() {
            assert_eq!(
                req, 32,
                "compute required subgroup size must match Maxwell 32-lane warp"
            );
            assert_eq!(
                caps.shader_subgroup_size, 32,
                "reported shader_subgroup_size must match required compute warp size"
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
}
