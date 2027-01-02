// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The Vulkan GAL `Renderer`: the backend entry point that creates resources
//! (textures, samplers, programs) on the device and owns the command pipeline.
//!
//! The resource-creation, buffer, pipeline, presentation, and counter paths are
//! functional (so the engine can create real resources, render through the
//! pipeline, present frames, and read back all three GPU counters --
//! `SamplesPassed`, `PrimitivesGenerated`, and `TransformFeedbackPrimitivesWritten`).
//! Sync points are layered on with their subsystem; genuinely unwired entry
//! points `unimplemented!` loudly rather than silently succeeding.

#![allow(clippy::wildcard_imports)] // The GAL Renderer trait references many types.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::JoinHandle;

use ash::vk;
use ryujinx_graphics_gal::*;

use crate::buffer::BufferRegistry;
use crate::cb_pool::ReadbackWatchSignal;
use crate::device::VulkanDevice;
use crate::pipeline::VulkanPipeline;
use crate::resources::{VulkanCounterEvent, VulkanImageArray, VulkanTextureArray, VulkanWindow};
use crate::{VulkanProgram, VulkanSampler, VulkanTexture};

/// The Vulkan backend.
pub struct VulkanRenderer {
    device: Arc<VulkanDevice>,
    pipeline: VulkanPipeline,
    window: Arc<VulkanWindow>,
    buffers: Arc<BufferRegistry>,
    readback_watch: Arc<ReadbackWatchSignal>,
    readback_watcher_started: AtomicBool,
    readback_watcher: parking_lot::Mutex<Option<JoinHandle<()>>>,
    pre_frame_count: AtomicU64,
}

/// Create a program, and compile it right away if the game needs it for the first time
/// rather than while its shader cache is loaded. Programs that use `HMMA` are left out:
/// they take some drivers 20 s each, and most of them are replaced and never run.
fn create_program(
    device: &Arc<VulkanDevice>,
    shaders: &[ShaderSource],
    info: &ShaderInfo,
) -> VulkanProgram {
    let program = VulkanProgram::new_with_info(Arc::clone(device), shaders, Some(info))
        .expect("create program");
    if !info.from_cache && !info.uses_hmma {
        program.compile_for_first_dispatch();
    }
    program
}

impl VulkanRenderer {
    /// Create a Vulkan backend over a freshly brought-up device.
    ///
    /// # Errors
    ///
    /// Returns [`crate::VulkanError`] if the device cannot be created.
    pub fn new() -> Result<Self, crate::VulkanError> {
        Ok(Self::from_device(VulkanDevice::new()?))
    }

    /// Create a Vulkan backend preferring a device that can present to a headless
    /// surface (so the swapchain present path is exercised).
    ///
    /// # Errors
    ///
    /// Returns [`crate::VulkanError`] if the device cannot be created.
    pub fn new_present_capable() -> Result<Self, crate::VulkanError> {
        Ok(Self::from_device(VulkanDevice::new_present_capable()?))
    }

    fn from_device(device: VulkanDevice) -> Self {
        let caps = device.dynamic_state_caps();
        tracing::info!(
            device = device.device_name(),
            dynamic_rendering = device.dynamic_rendering_supported(),
            dr_unused_attachments = device.dynamic_rendering_unused_attachments_supported(),
            gpl = device.graphics_pipeline_library_supported(),
            vids = caps.vids,
            eds1 = caps.eds1,
            eds2 = caps.eds2,
            eds2_logic_op = caps.eds2_logic_op,
            eds2_patch_cp = caps.eds2_patch_control_points,
            eds3_bits = format_args!("{:#05x}", caps.eds3.bits()),
            dyn_topo_unrestricted = caps.dynamic_topology_unrestricted,
            persistent_optimal_layouts = crate::texture::PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE,
            "Vulkan backend initialized"
        );
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());
        buffers.attach_device(&device);
        let readback_watch = device.recorder().readback_watch_signal();
        Self {
            pipeline: VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers)),
            window: Arc::new(VulkanWindow::with_buffers(
                Arc::clone(&device),
                Arc::clone(&buffers),
            )),
            buffers,
            readback_watch,
            readback_watcher_started: AtomicBool::new(false),
            readback_watcher: parking_lot::Mutex::new(None),
            pre_frame_count: AtomicU64::new(0),
            device,
        }
    }

    /// Start the thread that retires readback snapshots as soon as the GPU is done
    /// with them, unless it is already running. Without a timeline semaphore to
    /// wait on, the command recorder polls for them instead.
    fn ensure_readback_watcher(&self) {
        if self.device.timeline_semaphore() == vk::Semaphore::null()
            || self.readback_watcher_started.swap(true, Ordering::AcqRel)
        {
            return;
        }
        let device = Arc::downgrade(&self.device);
        let signal = Arc::clone(&self.readback_watch);
        match std::thread::Builder::new()
            .name("vk-readback-watch".to_owned())
            .spawn(move || crate::cb_pool::watch_retired_readbacks(&device, &signal))
        {
            Ok(watcher) => *self.readback_watcher.lock() = Some(watcher),
            // Snapshots still retire at the next frame or guest sync wait.
            Err(err) => tracing::warn!(?err, "failed to start the readback watcher"),
        }
    }

    /// Stop the readback watcher and wait for it to exit. Its waits on the GPU
    /// time out after 50 ms, so this returns promptly even if the GPU hangs.
    fn join_readback_watcher(&self) {
        self.readback_watch.stop();
        let watcher = self.readback_watcher.lock().take();
        if let Some(watcher) = watcher {
            let _ = watcher.join();
        }
    }

    /// The underlying device (for resource creation in tests/integration).
    #[must_use]
    pub const fn device(&self) -> &Arc<VulkanDevice> {
        &self.device
    }

    #[cfg(test)]
    pub(crate) fn buffers(&self) -> &BufferRegistry {
        &self.buffers
    }

    /// Shared handle to the presentation window (used by the windowing host to
    /// attach a native `VkSurfaceKHR`, resize, toggle effects, and capture screenshots).
    #[must_use]
    pub fn window_arc(&self) -> Arc<VulkanWindow> {
        Arc::clone(&self.window)
    }

    /// Configures an on-disk persistence file (`vulkan_pso.bin`) for the
    /// driver's `VkPipelineCache`, loading any existing cache immediately and
    /// saving updated PSO binaries on shutdown.
    pub fn set_pipeline_cache_path(&self, path: std::path::PathBuf) {
        self.device.set_pipeline_cache_path(path);
    }

    /// Returns the physical GPU and Vulkan driver fingerprint for stale-cache detection.
    #[must_use]
    pub fn driver_fingerprint(&self) -> crate::device::VulkanDriverFingerprint {
        self.device.driver_fingerprint()
    }

    /// Returns a live snapshot of compute and graphics pipeline pre-warm progress.
    #[must_use]
    pub fn prewarm_progress(&self) -> crate::device::PrewarmProgress {
        self.device.prewarm_progress()
    }

    /// Blocks until all queued compute and graphics pre-warm jobs complete or `cancel`
    /// is triggered, invoking `on_progress` periodically.
    pub fn drain_prewarm(
        &self,
        cancel: &AtomicBool,
        on_progress: impl FnMut(crate::device::PrewarmProgress),
    ) -> crate::device::PrewarmDrainOutcome {
        self.device.drain_prewarm(cancel, on_progress)
    }

    /// Synchronously persists all pipeline cache shards to disk.
    pub fn save_pipeline_cache_all(&self) {
        self.device.save_pipeline_cache_all();
    }

    /// Saves all idle shards immediately and waits at most `timeout` for busy shards.
    pub fn save_pipeline_cache_bounded(&self, timeout: std::time::Duration) {
        self.device.save_pipeline_cache_bounded(timeout);
    }

    /// Stops background prewarmers and, if all workers exited cleanly, resets per-title
    /// driver pipeline cache shards for the next title in an offline batch.
    ///
    /// Returns `false` if a worker remained stuck past the stop timeout.
    #[must_use]
    pub fn reset_for_next_title(&self) -> bool {
        self.device.reset_for_next_title()
    }

    /// Enables or disables async/GPL fast-link pipeline compilation.
    pub fn set_async_pipeline_compile(&self, enabled: bool) {
        self.device.set_async_pipeline_compile(enabled);
    }

    /// Enables or disables optional async skip-draw while new GPL
    /// shader libraries compile off the GPU thread.
    pub fn set_skip_draw_while_compiling(&self, enabled: bool) {
        self.device.set_skip_draw_while_compiling(enabled);
    }

    /// Returns whether `VK_EXT_graphics_pipeline_library` is active on this device.
    #[must_use]
    pub fn graphics_pipeline_library_supported(&self) -> bool {
        self.device.graphics_pipeline_library_supported()
    }

    /// Returns whether `VK_EXT_extended_dynamic_state` (EDS1) is active.
    #[must_use]
    pub fn extended_dynamic_state_supported(&self) -> bool {
        self.device.extended_dynamic_state_supported()
    }

    /// Returns whether `VK_EXT_extended_dynamic_state2` (EDS2) is active.
    #[must_use]
    pub fn extended_dynamic_state2_supported(&self) -> bool {
        self.device.extended_dynamic_state2_supported()
    }

    /// Returns whether Vulkan 1.3 / `VK_KHR_dynamic_rendering` is active.
    #[must_use]
    pub fn dynamic_rendering_supported(&self) -> bool {
        self.device.dynamic_rendering_supported()
    }

    /// Returns whether `VK_EXT_vertex_input_dynamic_state` (VIDS) is active.
    #[must_use]
    pub fn vertex_input_dynamic_state_supported(&self) -> bool {
        self.device.vertex_input_dynamic_state_supported()
    }

    /// Returns the enabled `VK_EXT_extended_dynamic_state3` feature bitmask.
    #[must_use]
    pub fn eds3_features_bits(&self) -> u32 {
        self.device.eds3_features().bits()
    }

    /// Returns whether `VK_EXT_memory_budget` live VRAM telemetry is active.
    #[must_use]
    pub fn memory_budget_supported(&self) -> bool {
        self.device.memory_budget_supported()
    }

    /// Direct thread-safe backend hooks for
    /// [`ryujinx_graphics_gal::multithreading::ThreadedRenderer`] so timeline
    /// semaphore `wait_sync`, `get_current_sync`, and background pipeline
    /// compilation execute off the render thread without blocking recording.
    #[must_use]
    pub fn direct_threading_hooks(
        &self,
    ) -> ryujinx_graphics_gal::multithreading::DirectBackendHooks {
        let dev_wait = Arc::clone(&self.device);
        let dev_waiter = Arc::clone(&self.device);
        let dev_cur = Arc::clone(&self.device);
        let dev_bg = Arc::clone(&self.device);
        let dev_vram = Arc::clone(&self.device);
        let dev_spill = Arc::clone(&self.device);
        let dev_free = Arc::clone(&self.device);
        let dev_fg_pso = Arc::clone(&self.device);
        let dev_counters = Arc::clone(&self.device);
        let dev_claim = Arc::clone(&self.device);
        let dev_gen = Arc::clone(&self.device);
        let dev_flush = Arc::clone(&self.device);
        let dev_shutdown = Arc::clone(&self.device);
        let dev_finish = Arc::clone(&self.device);
        let dev_cleanup = Arc::clone(&self.device);
        let dev_retired = Arc::clone(&self.device);
        let readback_watch = Arc::clone(&self.readback_watch);
        let readback_poll = Arc::clone(&self.readback_watch);
        let bufs_read = Arc::clone(&self.buffers);
        let bufs_retired = Arc::clone(&self.buffers);
        let bufs_bda = Arc::clone(&self.buffers);
        let bufs_stream = Arc::clone(&self.buffers);
        ryujinx_graphics_gal::multithreading::DirectBackendHooks {
            wait_sync: Arc::new(move |id| {
                dev_wait.wait_sync(id);
                let _ = crate::cb_pool::poll_retired_readbacks(&dev_wait, &readback_poll);
            }),
            note_guest_sync_waiter: Arc::new(move |delta| {
                dev_waiter.note_guest_sync_waiter(delta);
            }),
            get_current_sync: Arc::new(move || dev_cur.current_sync_fast()),
            get_cleanup_sync: Arc::new(move || dev_cleanup.cleanup_sync_fast()),
            background_action: Arc::new(move |action, always_bg| {
                if always_bg || dev_bg.async_pipeline_compile() {
                    dev_bg.spawn_background(action);
                } else {
                    action();
                }
            }),
            get_buffer_data_synced: Arc::new(move |handle, offset, size| {
                let offset = usize::try_from(offset).unwrap_or(0);
                let size = usize::try_from(size).unwrap_or(0);
                bufs_read.get_data_synced(handle, offset, size)
            }),
            try_get_retired_buffer_data: Arc::new(move |handle, offset, size| {
                let (Ok(offset), Ok(size)) = (usize::try_from(offset), usize::try_from(size))
                else {
                    return None;
                };
                if size == 0 {
                    return None;
                }
                bufs_retired.read_retired_snapshot(&dev_retired, handle, offset, size)
            }),
            get_buffer_device_address: Arc::new(move |handle| {
                bufs_bda.try_get_device_address(handle)
            }),
            get_stream_buffer_mapped_ptr: Arc::new(move |handle| {
                bufs_stream.get_stream_mapped_ptr(handle)
            }),
            vram_usage_mib: Arc::new(move || dev_vram.vram_usage_mib()),
            vram_spill_bytes: Arc::new(move || dev_spill.vram_spill_bytes()),
            vram_suballocator_free_bytes: Arc::new(move || dev_free.vram_suballocator_free_bytes()),
            is_foreground_pso_compiling: Arc::new(move || dev_fg_pso.is_foreground_pso_compiling()),
            has_ready_counters: Arc::new(move || dev_counters.has_ready_counters()),
            try_claim_counter_update: Arc::new(move || dev_claim.try_claim_counter_update()),
            resolved_counter_generation: Arc::new(move || dev_gen.resolved_counter_generation()),
            flush_caches: Arc::new(move || dev_flush.save_pipeline_cache_in_background()),
            begin_shutdown: Arc::new(move || {
                dev_shutdown.begin_shutdown();
                readback_watch.stop();
            }),
            finish_caches: Arc::new(move || dev_finish.finish_pipeline_cache()),
        }
    }

    /// Direct thread-safe resource-creation hooks for
    /// [`ryujinx_graphics_gal::multithreading::ThreadedRenderer`] so creating
    /// Vulkan samplers, textures, views, buffers, programs, and descriptor
    /// arrays executes on the calling thread with zero render-thread queue
    /// drains.
    ///
    /// # Panics
    ///
    /// Invoked hooks panic if underlying Vulkan resource creation fails.
    #[must_use]
    pub fn direct_resource_hooks(
        &self,
    ) -> ryujinx_graphics_gal::multithreading::DirectResourceHooks<Self> {
        let tex_device = Arc::clone(&self.device);
        let tex_registry = Arc::clone(&self.buffers);
        let hinted_device = Arc::clone(&self.device);
        let hinted_registry = Arc::clone(&self.buffers);
        let caps_device = Arc::clone(&self.device);
        let caps_registry = Arc::clone(&self.buffers);
        let sparse_device = Arc::clone(&self.device);
        let sparse_registry = Arc::clone(&self.buffers);
        let sampler_device = Arc::clone(&self.device);
        let shader_device = Arc::clone(&self.device);
        let binary_device = Arc::clone(&self.device);
        let alloc_device = Arc::clone(&self.device);
        let alloc_registry = Arc::clone(&self.buffers);
        let host_device = Arc::clone(&self.device);
        let host_registry = Arc::clone(&self.buffers);
        ryujinx_graphics_gal::multithreading::DirectResourceHooks {
            create_texture: Arc::new(move |info| {
                let texture = VulkanTexture::from_create_info(Arc::clone(&tex_device), &info)
                    .expect("create texture");
                texture.with_buffer_registry(Arc::clone(&tex_registry))
            }),
            create_sampled_texture: Arc::new(move |info| {
                let device = Arc::clone(&hinted_device);
                let texture = VulkanTexture::from_create_info_with_hint(device, &info, true)
                    .expect("create sampled texture");
                texture.with_buffer_registry(Arc::clone(&hinted_registry))
            }),
            create_texture_with_caps: Arc::new(move |info, is_sampled, caps| {
                let device = Arc::clone(&caps_device);
                let texture =
                    VulkanTexture::from_create_info_with_caps(device, &info, is_sampled, caps)
                        .expect("create texture with caps");
                texture.with_buffer_registry(Arc::clone(&caps_registry))
            }),
            create_texture_sparse: Arc::new(move |info| {
                let texture =
                    VulkanTexture::from_create_info_sparse(Arc::clone(&sparse_device), &info)
                        .expect("create sparse texture");
                texture.with_buffer_registry(Arc::clone(&sparse_registry))
            }),
            create_sampler: Arc::new(move |info| {
                VulkanSampler::new(Arc::clone(&sampler_device), &info).expect("create sampler")
            }),
            create_program: Arc::new(move |shaders, info| {
                create_program(&shader_device, shaders, &info)
            }),
            load_program_binary: Arc::new(move |program_binary, _has_frag, info| {
                let sources = crate::program::deserialize_program_binary(program_binary);
                VulkanProgram::new_with_info(Arc::clone(&binary_device), &sources, Some(&info))
                    .expect("load_program_binary: module creation from cached SPIR-V")
            }),
            create_image_array: Arc::new(VulkanImageArray::new),
            create_texture_array: Arc::new(VulkanTextureArray::new),
            create_buffer: Arc::new(move |size, access| {
                let size = usize::try_from(size).unwrap_or(0);
                alloc_registry
                    .create_with_access(&alloc_device, size, access)
                    .expect("create buffer")
            }),
            create_buffer_from_host_memory: Arc::new(move |host_ptr, size| {
                let len = usize::try_from(size).unwrap_or(0);
                if len == 0 || host_ptr == 0 {
                    return BufferHandle::NULL;
                }
                host_registry.create_from_host_memory(&host_device, host_ptr, len)
            }),
        }
    }
}

impl BackendRenderer for VulkanRenderer {
    type Pipeline = VulkanPipeline;
    type Window = VulkanWindow;
    type Texture = VulkanTexture;
    type Program = VulkanProgram;
    type Sampler = VulkanSampler;
    type CounterEvent = VulkanCounterEvent;
    type ImageArray = VulkanImageArray;
    type TextureArray = VulkanTextureArray;
    type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

    fn prefer_threading(&self) -> bool {
        false
    }

    fn pipeline(&self) -> &Self::Pipeline {
        &self.pipeline
    }

    fn pipeline_mut(&mut self) -> Option<&mut Self::Pipeline> {
        Some(&mut self.pipeline)
    }

    fn window(&self) -> &Self::Window {
        &self.window
    }

    fn program_count(&self) -> u32 {
        0
    }

    fn initialize(&mut self, _log_level: GraphicsDebugLevel) {}

    fn background_context_action(&self, action: Box<dyn FnOnce() + Send>, always_background: bool) {
        if always_background || self.device.async_pipeline_compile() {
            self.device.spawn_background(action);
        } else {
            action();
        }
    }

    // -- Resource creation (functional) --

    fn create_program(&self, shaders: &[ShaderSource], info: ShaderInfo) -> Self::Program {
        create_program(&self.device, shaders, &info)
    }

    fn create_sampler(&self, info: SamplerCreateInfo) -> Self::Sampler {
        VulkanSampler::new(Arc::clone(&self.device), &info).expect("create sampler")
    }

    fn create_texture(&self, info: TextureCreateInfo) -> Self::Texture {
        let texture = VulkanTexture::from_create_info(Arc::clone(&self.device), &info)
            .expect("create texture");
        texture.with_buffer_registry(Arc::clone(&self.buffers))
    }

    fn create_sampled_texture(&self, info: TextureCreateInfo) -> Self::Texture {
        let device = Arc::clone(&self.device);
        let texture = VulkanTexture::from_create_info_with_hint(device, &info, true)
            .expect("create sampled texture");
        texture.with_buffer_registry(Arc::clone(&self.buffers))
    }

    fn create_texture_with_caps(
        &self,
        info: TextureCreateInfo,
        is_sampled: bool,
        caps: TextureHostCaps,
    ) -> Self::Texture {
        let device = Arc::clone(&self.device);
        let texture = VulkanTexture::from_create_info_with_caps(device, &info, is_sampled, caps)
            .expect("create texture with caps");
        texture.with_buffer_registry(Arc::clone(&self.buffers))
    }

    fn create_texture_sparse(&self, info: TextureCreateInfo) -> Self::Texture {
        let texture = VulkanTexture::from_create_info_sparse(Arc::clone(&self.device), &info)
            .expect("create sparse texture");
        texture.with_buffer_registry(Arc::clone(&self.buffers))
    }

    fn create_image_array(&self, size: i32, is_buffer: bool) -> Self::ImageArray {
        VulkanImageArray::new(size, is_buffer)
    }

    fn create_texture_array(&self, size: i32, is_buffer: bool) -> Self::TextureArray {
        VulkanTextureArray::new(size, is_buffer)
    }

    fn report_counter(
        &self,
        counter_type: CounterType,
        divisor: f32,
        _host_reserved: bool,
    ) -> Self::CounterEvent {
        self.pipeline
            .report_counter_async(counter_type, f64::from(divisor))
    }

    // -- Capabilities / info --

    fn get_capabilities(&self) -> Capabilities {
        self.device.query_capabilities()
    }

    fn get_hardware_info(&self) -> HardwareInfo {
        HardwareInfo {
            gpu_vendor: "Vulkan".to_owned(),
            gpu_model: self.device.device_name().to_owned(),
            gpu_driver: "ash".to_owned(),
        }
    }

    fn prepare_host_mapping(&self, _address: usize, _size: u64) -> bool {
        true
    }

    fn get_current_sync(&self) -> u64 {
        self.device.current_sync_fast()
    }

    fn get_cleanup_sync(&self) -> u64 {
        self.device.cleanup_sync_fast()
    }

    // -- Sync / lifecycle hooks --

    fn create_sync(&self, id: u64, strict: bool) {
        if self.device.is_shutting_down() {
            return;
        }
        self.device.recorder().create_sync(&self.device, id, strict);
    }
    fn update_counters(&self) {
        self.pipeline.update_counters();
    }
    fn has_ready_counters(&self) -> bool {
        self.device.has_ready_counters()
    }
    fn resolved_counter_generation(&self) -> u64 {
        self.device.resolved_counter_generation()
    }
    fn pre_frame(&self) {
        let _ = crate::cb_pool::poll_retired_readbacks(&self.device, &self.readback_watch);
        if self.pre_frame_count.fetch_add(1, Ordering::Relaxed) % 120 == 119 {
            let _ = self.buffers.prune_idle_shadows(&self.device);
        }
    }
    fn strict_flush_idle_timeout(&self) -> Option<std::time::Duration> {
        // Polled between batches, so it must not take the recorder lock.
        if self.device.strict_flush_pending_fast()
            || (self.device.waiting_sync_threads_fast() > 0
                && (self.device.active_slot_has_work_fast()
                    || self.device.active_slot_has_readbacks_fast()))
        {
            Some(std::time::Duration::from_micros(300))
        } else if self.device.active_slot_has_readbacks_fast() {
            Some(crate::cb_pool::READBACK_IDLE_FLUSH_INTERVAL)
        } else if self.device.idle_kick_eligible_fast() {
            Some(std::time::Duration::from_millis(2))
        } else {
            None
        }
    }
    fn flush_overdue_strict_sync(&self) {
        self.device
            .recorder()
            .flush_deferred_readback_or_strict(&self.device);
    }
    fn reset_counter(&self, counter_type: CounterType) {
        self.pipeline.reset_counter(counter_type);
    }
    fn wait_sync(&self, id: u64) {
        self.device.wait_sync(id);
        let _ = crate::cb_pool::poll_retired_readbacks(&self.device, &self.readback_watch);
    }
    fn note_guest_sync_waiter(&self, delta: i32) {
        self.device.note_guest_sync_waiter(delta);
    }
    fn snapshot_buffer_for_readback(
        &self,
        handle: BufferHandle,
        offset: usize,
        size: usize,
        sync_id: u64,
        on_retire: Box<dyn FnOnce(&[u8]) + Send>,
    ) -> bool {
        if self.device.is_shutting_down()
            || handle == BufferHandle::NULL
            || size > crate::cb_pool::READBACK_MAX_SNAPSHOT_BYTES
        {
            return false;
        }
        if size == 0 {
            // The caller reads the buffer itself once `sync_id` is done, and only wants
            // what was recorded for it to be submitted as early as a snapshot.
            self.device
                .recorder()
                .note_direct_readback(&self.device, sync_id);
            return false;
        }
        let Some((vk_buf, buf_size)) = self.buffers.vk_buffer_and_size(handle) else {
            return false;
        };
        if offset.checked_add(size).is_none_or(|end| end > buf_size) {
            return false;
        }
        let tracked = self.device.recorder().snapshot_buffer_for_readback_tracked(
            &self.device,
            vk_buf,
            offset,
            size,
            sync_id,
            on_retire,
        );
        if let Some((copy_sub_id, retired)) = tracked {
            self.ensure_readback_watcher();
            self.buffers
                .mark_ranges_used(&[(handle, offset, size)], copy_sub_id, retired);
            true
        } else {
            false
        }
    }
    fn set_interrupt_action(&self, _action: Box<Self::InterruptAction>) {}

    fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
        self.window.take_screenshot()
    }

    fn flush_caches(&self) {
        if !self.device.finish_startup_lookup() {
            self.device.save_pipeline_cache();
        }
    }

    fn begin_shutdown(&self) {
        self.device.begin_shutdown();
        self.readback_watch.stop();
    }

    fn shutdown(&self) {
        self.device.begin_shutdown();
        self.join_readback_watcher();
        self.device.finish_pipeline_cache();
    }

    fn dump_diag_stats(&self) {
        BufferRegistry::dump_diag_stats();
        crate::cb_pool::dump_desc_diag_stats();
        crate::queries::dump_diag_stats();
        self.device.dump_diag_stats();
    }

    fn vram_usage_mib(&self) -> (u64, u64) {
        self.device.vram_usage_mib()
    }

    fn vram_spill_bytes(&self) -> u64 {
        self.device.vram_spill_bytes()
    }

    fn vram_suballocator_free_bytes(&self) -> u64 {
        self.device.vram_suballocator_free_bytes()
    }

    fn is_foreground_pso_compiling(&self) -> bool {
        self.device.is_foreground_pso_compiling()
    }

    // -- Buffers (functional: placed according to `BufferAccess`) --

    fn create_buffer(&self, size: i32, access: BufferAccess) -> BufferHandle {
        let size = usize::try_from(size).unwrap_or(0);
        self.buffers
            .create_with_access(&self.device, size, access)
            .expect("create buffer")
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)] // GAL contract: caller guarantees validity.
    fn create_buffer_from_host(&self, pointer: *const u8, size: i32) -> BufferHandle {
        let len = usize::try_from(size).unwrap_or(0);
        let handle = self.create_buffer(size, BufferAccess::DEFAULT);
        if len > 0 && !pointer.is_null() {
            // SAFETY: the caller guarantees `pointer` is valid for `len` bytes.
            let data = unsafe { std::slice::from_raw_parts(pointer, len) };
            self.buffers.set_data(handle, 0, data);
        }
        handle
    }

    fn delete_buffer(&self, buffer: BufferHandle) {
        self.buffers.delete(&self.device, buffer);
    }

    fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        let offset = usize::try_from(offset).unwrap_or(0);
        let size = usize::try_from(size).unwrap_or(0);
        self.buffers.get_data(buffer, offset, size)
    }

    fn get_buffer_data_synced(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        let offset = usize::try_from(offset).unwrap_or(0);
        let size = usize::try_from(size).unwrap_or(0);
        self.buffers.get_data_synced(buffer, offset, size)
    }

    fn try_get_retired_buffer_data(
        &self,
        buffer: BufferHandle,
        offset: i32,
        size: i32,
    ) -> Option<Vec<u8>> {
        let (Ok(offset), Ok(size)) = (usize::try_from(offset), usize::try_from(size)) else {
            return None;
        };
        if size == 0 {
            return None;
        }
        self.buffers
            .read_retired_snapshot(&self.device, buffer, offset, size)
    }

    fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        if self.device.is_shutting_down() {
            return;
        }
        let offset = usize::try_from(offset).unwrap_or(0);
        self.buffers
            .set_data_with_device(Some(&self.device), buffer, offset, data);
    }

    fn set_buffer_data_engine(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        if self.device.is_shutting_down() {
            return;
        }
        let offset = usize::try_from(offset).unwrap_or(0);
        self.buffers
            .set_data_engine(Some(&self.device), buffer, offset, data);
    }

    fn set_buffer_data_cpu_sync(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        if self.device.is_shutting_down() {
            return;
        }
        let offset = usize::try_from(offset).unwrap_or(0);
        self.buffers
            .set_data_cpu_sync(Some(&self.device), buffer, offset, data);
    }

    fn set_buffer_data_batch_cpu_sync(&self, buffer: BufferHandle, spans: &[(i32, &[u8])]) {
        if self.device.is_shutting_down() {
            return;
        }
        self.buffers
            .set_data_batch_cpu_sync(Some(&self.device), buffer, spans);
    }

    fn set_buffer_data_ubo_inline(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        if self.device.is_shutting_down() {
            return;
        }
        let offset = usize::try_from(offset).unwrap_or(0);
        self.buffers
            .set_data_ubo_inline(Some(&self.device), buffer, offset, data);
    }

    fn set_buffer_data_ubo_inline_with(
        &self,
        buffer: BufferHandle,
        offset: usize,
        size: usize,
        write_fn: &mut dyn FnMut(&mut [u8]),
    ) {
        if self.device.is_shutting_down() || size == 0 {
            return;
        }
        if size <= 4096 {
            let mut stack = [0u8; 4096];
            write_fn(&mut stack[..size]);
            self.buffers
                .set_data_ubo_inline(Some(&self.device), buffer, offset, &stack[..size]);
        } else {
            let mut tmp = vec![0u8; size];
            write_fn(&mut tmp);
            self.buffers
                .set_data_ubo_inline(Some(&self.device), buffer, offset, &tmp);
        }
    }

    fn all_buffers_are_host_visible(&self) -> bool {
        self.device.all_buffers_are_host_visible()
    }

    fn host_buffers_are_cached(&self) -> bool {
        self.device.host_buffers_are_cached()
    }

    fn get_buffer_device_address(&self, buffer: BufferHandle) -> u64 {
        self.buffers.get_device_address(buffer)
    }

    fn get_stream_buffer_mapped_ptr(&self, buffer: BufferHandle) -> Option<(usize, usize, bool)> {
        self.buffers.get_stream_mapped_ptr(buffer)
    }

    fn create_buffer_from_host_memory(&self, host_ptr: usize, size: i32) -> BufferHandle {
        let len = usize::try_from(size).unwrap_or(0);
        if len == 0 || host_ptr == 0 {
            return BufferHandle::NULL;
        }
        self.buffers
            .create_from_host_memory(&self.device, host_ptr, len)
    }

    fn create_buffer_sparse(&self, storage_buffers: &[BufferRange]) -> BufferHandle {
        self.buffers
            .create_sparse(&self.device, storage_buffers)
            .expect("create sparse buffer")
    }
    fn load_program_binary(
        &self,
        program_binary: &[u8],
        _has_fragment_shader: bool,
        info: ShaderInfo,
    ) -> Self::Program {
        // Reconstruct the program from the SPIR-V the disk cache exported via
        // `VulkanProgram::get_binary`. A corrupt/empty blob yields an empty
        // (failing-link) program, which the caller falls back to recompiling.
        let sources = crate::program::deserialize_program_binary(program_binary);
        VulkanProgram::new_with_info(Arc::clone(&self.device), &sources, Some(&info))
            .expect("load_program_binary: module creation from cached SPIR-V")
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        self.join_readback_watcher();
        // Nothing is dispatched anymore, so do not start further compute compiles while
        // the remaining resources are released.
        self.device.compute_prewarm().cancel();
        // Free any buffers still registered before the device tears down.
        self.buffers.clear(&self.device);
    }
}

#[cfg(test)]
mod tests {
    use super::VulkanRenderer;
    use ryujinx_graphics_gal::{
        BackendRenderer, DepthStencilMode, Format, SwizzleComponent, Target, Texture as _,
        TextureCreateInfo,
    };

    #[test]
    fn new_compute_programs_are_compiled_without_a_dispatch() {
        use ryujinx_graphics_gal::{
            Program as _, ResourceDescriptor, ResourceDescriptorCollection, ResourceLayout,
            ResourceStages, ResourceType, ShaderInfo, ShaderSource, ShaderStage, TargetLanguage,
        };
        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let bytes: Vec<u8> = crate::shaders::FILL_COMP_SPV
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let sources = [ShaderSource {
            code: None,
            binary_code: Some(bytes),
            stage: ShaderStage::Compute,
            language: TargetLanguage::Spirv,
        }];
        let info = |from_cache| ShaderInfo {
            fragment_output_map: 0,
            resource_layout: ResourceLayout {
                sets: vec![ResourceDescriptorCollection {
                    descriptors: vec![ResourceDescriptor {
                        binding: 0,
                        count: 1,
                        resource_type: ResourceType::StorageBuffer,
                        stages: ResourceStages::COMPUTE,
                    }],
                }],
                set_usages: Vec::new(),
            },
            pipeline_state: None,
            from_cache,
            uses_hmma: false,
        };
        let compiled = || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while renderer.device.compute_prewarm().has_active_workers() {
                assert!(std::time::Instant::now() < deadline, "workers finish");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            renderer.device.pipeline_stats().0
        };

        // The loader decides itself what to do with programs of the disk cache.
        let cached = renderer.create_program(&sources, info(true));
        let restored = renderer.load_program_binary(&cached.get_binary(), false, info(true));
        // These are most likely replaced instead of dispatched.
        let hmma_info = ShaderInfo {
            uses_hmma: true,
            ..info(false)
        };
        let hmma = renderer.create_program(&sources, hmma_info);
        assert_eq!(compiled(), 0);

        let new = renderer.create_program(&sources, info(false));
        assert_eq!(compiled(), 1);
        // The threaded renderer creates its programs through these instead.
        let hooks = renderer.direct_resource_hooks();
        let direct = (hooks.create_program)(&sources, info(false));
        assert_eq!(compiled(), 2);
        drop((cached, restored, hmma, new, direct, hooks));
    }

    #[test]
    fn renderer_creates_a_real_texture() {
        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        // Create a texture through the GAL Renderer interface and round-trip
        // data through it -- proving the backend produces real, working textures.
        let info = TextureCreateInfo {
            width: 2,
            height: 2,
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
        let texture = renderer.create_texture(info);

        let data: Vec<u8> = (0..(2 * 2 * 4u32))
            .map(|i| u8::try_from(i).unwrap())
            .collect();
        texture.set_data(data.clone());
        assert_eq!(
            texture.get_data(),
            data,
            "renderer texture round-trips data"
        );
    }

    fn rgba8_info(width: i32, height: i32) -> TextureCreateInfo {
        TextureCreateInfo {
            width,
            height,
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
        }
    }

    /// Drives the real `VulkanRenderer` through the multithreaded command stream:
    /// the renderer is owned by the render thread, and a `ThreadedTexture` proxy
    /// routes `set_data`/`get_data` to it -- round-tripping on the real GPU.
    #[test]
    fn threaded_texture_proxy_round_trips_through_the_render_thread() {
        use ryujinx_graphics_gal::multithreading::{RenderThread, ThreadedTexture};
        use std::sync::Arc;

        // Probe GPU availability (skip cleanly if absent).
        if VulkanRenderer::new().is_err() {
            eprintln!("skipping: Vulkan unavailable");
            return;
        }

        // The renderer is constructed ON, and owned BY, the render thread.
        let rt = Arc::new(RenderThread::new(|| {
            VulkanRenderer::new().expect("vulkan renderer")
        }));

        // Create the backend texture on the render thread; wrap it in the proxy.
        let info = rgba8_info(2, 2);
        let backend = rt.invoke(move |r| r.create_texture(info));
        let texture = ThreadedTexture::new(Arc::new(backend), Arc::clone(&rt), 2, 2);

        // Proxy `set_data`/`get_data` are shipped to the render thread.
        let data: Vec<u8> = (0..(2 * 2 * 4u32))
            .map(|i| u8::try_from(i).unwrap())
            .collect();
        texture.set_data(data.clone());
        assert_eq!(texture.width(), 2);
        assert_eq!(
            texture.get_data(),
            data,
            "threaded proxy round-trips through the render thread on the real GPU",
        );
    }

    /// The full multithreaded stack: a `ThreadedRenderer<VulkanRenderer>` is a
    /// `Send + Sync` GAL `Renderer` whose backend lives on a render thread, and
    /// driving it (texture + buffer round-trips) works on the real GPU.
    #[test]
    fn threaded_renderer_drives_the_backend_on_the_render_thread() {
        use ryujinx_graphics_gal::BufferAccess;
        use ryujinx_graphics_gal::multithreading::ThreadedRenderer;

        // The whole point: the threaded wrapper is `Send + Sync` (the bare
        // `VulkanRenderer` happens to be too, but the wrapper holds regardless).
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ThreadedRenderer<VulkanRenderer>>();

        if VulkanRenderer::new().is_err() {
            eprintln!("skipping: Vulkan unavailable");
            return;
        }
        let renderer = ThreadedRenderer::new(|| VulkanRenderer::new().expect("vulkan renderer"));

        // Texture created + round-tripped through the GAL `Renderer` interface.
        let texture = renderer.create_texture(rgba8_info(2, 2));
        let data: Vec<u8> = (0..(2 * 2 * 4u32))
            .map(|i| u8::try_from(i).unwrap())
            .collect();
        texture.set_data(data.clone());
        assert_eq!(
            texture.get_data(),
            data,
            "threaded texture round-trips on the real GPU"
        );

        // Buffer created + round-tripped likewise.
        let buffer = renderer.create_buffer(64, BufferAccess::DEFAULT);
        renderer.set_buffer_data(buffer, 0, &data);
        assert_eq!(
            renderer.get_buffer_data(buffer, 0, i32::try_from(data.len()).unwrap()),
            data,
            "threaded buffer round-trips on the real GPU",
        );
        renderer.delete_buffer(buffer);
    }

    #[test]
    fn try_get_retired_buffer_data_reads_retired_snapshot_nonblockingly() {
        use ryujinx_graphics_gal::{BufferAccess, BufferHandle};

        let Ok(mut device) = crate::device::VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        device.force_vram_buffers();
        let renderer = VulkanRenderer::from_device(device);
        let hooks = renderer.direct_threading_hooks();

        assert_eq!(
            renderer.try_get_retired_buffer_data(BufferHandle::NULL, 0, 64),
            None
        );
        assert_eq!(
            renderer.try_get_retired_buffer_data(BufferHandle::from_raw(1), -4, 64),
            None
        );
        assert_eq!(
            renderer.try_get_retired_buffer_data(BufferHandle::from_raw(1), 0, 0),
            None
        );

        let size = 64 * 1024;
        let handle = renderer.create_buffer(
            i32::try_from(size).expect("size fits i32"),
            BufferAccess::DEVICE_MEMORY,
        );
        let payload: Vec<u8> = (0..size).map(|i| u8::try_from(i % 251).unwrap()).collect();
        renderer.set_buffer_data(handle, 0, &payload);
        // Mark as GPU-written so the snapshot path exercises the VRAM readback ring.
        renderer.buffers.mark_gpu_written_ranges(
            &[(handle, 0, size)],
            renderer.device.current_submission_id_fast(),
            renderer.device.retired_submission_id_fast(),
        );
        assert!(renderer.snapshot_buffer_for_readback(handle, 1024, 256, 1, Box::new(|_| {})));
        // Before submission retires, non-blocking read must return `None`.
        assert_eq!(
            renderer.try_get_retired_buffer_data(handle, 1024, 256),
            None
        );

        renderer.device.flush_and_wait().expect("flush");
        renderer.pre_frame();

        let has_kept = renderer
            .device
            .readback_ring()
            .lock()
            .find_retired_slice(handle, 1024, 256, 0)
            .is_some();
        if has_kept {
            assert_eq!(
                renderer
                    .try_get_retired_buffer_data(handle, 1024, 256)
                    .as_deref(),
                Some(&payload[1024..1280]),
                "VulkanRenderer::try_get_retired_buffer_data must return retired snapshot bytes"
            );
            assert_eq!(
                (hooks.try_get_retired_buffer_data)(handle, 1088, 64).as_deref(),
                Some(&payload[1088..1152]),
                "DirectBackendHooks::try_get_retired_buffer_data must forward non-blockingly"
            );
        }
        renderer.delete_buffer(handle);
    }
}
