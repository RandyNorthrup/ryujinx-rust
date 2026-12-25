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

use ryujinx_graphics_gal::*;

use crate::buffer::BufferRegistry;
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
        let device = Arc::new(device);
        let buffers = Arc::new(BufferRegistry::default());
        buffers.attach_device(&device);
        Self {
            pipeline: VulkanPipeline::new(Arc::clone(&device), Arc::clone(&buffers)),
            window: Arc::new(VulkanWindow::new(Arc::clone(&device))),
            buffers,
            device,
        }
    }

    /// The underlying device (for resource creation in tests/integration).
    #[must_use]
    pub const fn device(&self) -> &Arc<VulkanDevice> {
        &self.device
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
        let dev_cur = Arc::clone(&self.device);
        let dev_bg = Arc::clone(&self.device);
        let dev_vram = Arc::clone(&self.device);
        let dev_spill = Arc::clone(&self.device);
        let dev_fg_pso = Arc::clone(&self.device);
        let dev_flush = Arc::clone(&self.device);
        let dev_shutdown = Arc::clone(&self.device);
        let dev_finish = Arc::clone(&self.device);
        let bufs_read = Arc::clone(&self.buffers);
        let bufs_bda = Arc::clone(&self.buffers);
        ryujinx_graphics_gal::multithreading::DirectBackendHooks {
            wait_sync: Arc::new(move |id| {
                dev_wait.wait_sync(id);
            }),
            get_current_sync: Arc::new(move || dev_cur.highest_retired_sync_fast()),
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
            get_buffer_device_address: Arc::new(move |handle| bufs_bda.get_device_address(handle)),
            vram_usage_mib: Arc::new(move || dev_vram.vram_usage_mib()),
            vram_spill_bytes: Arc::new(move || dev_spill.vram_spill_bytes()),
            is_foreground_pso_compiling: Arc::new(move || dev_fg_pso.is_foreground_pso_compiling()),
            flush_caches: Arc::new(move || dev_flush.save_pipeline_cache_in_background()),
            begin_shutdown: Arc::new(move || dev_shutdown.begin_shutdown()),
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
                VulkanProgram::new_with_info(Arc::clone(&shader_device), shaders, Some(&info))
                    .expect("create program")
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
        VulkanProgram::new_with_info(Arc::clone(&self.device), shaders, Some(&info))
            .expect("create program")
    }

    fn create_sampler(&self, info: SamplerCreateInfo) -> Self::Sampler {
        VulkanSampler::new(Arc::clone(&self.device), &info).expect("create sampler")
    }

    fn create_texture(&self, info: TextureCreateInfo) -> Self::Texture {
        let texture = VulkanTexture::from_create_info(Arc::clone(&self.device), &info)
            .expect("create texture");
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
        self.device.recorder().current_sync()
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
    fn pre_frame(&self) {}
    fn reset_counter(&self, counter_type: CounterType) {
        self.pipeline.reset_counter(counter_type);
    }
    fn wait_sync(&self, id: u64) {
        self.device.wait_sync(id);
    }
    fn set_interrupt_action(&self, _action: Box<Self::InterruptAction>) {}

    fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
        self.window.take_screenshot()
    }

    fn flush_caches(&self) {
        self.device.save_pipeline_cache();
    }

    fn begin_shutdown(&self) {
        self.device.begin_shutdown();
    }

    fn shutdown(&self) {
        self.device.begin_shutdown();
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

    fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        if self.device.is_shutting_down() {
            return;
        }
        let offset = usize::try_from(offset).unwrap_or(0);
        self.buffers.set_data(buffer, offset, data);
    }

    fn get_buffer_device_address(&self, buffer: BufferHandle) -> u64 {
        self.buffers.get_device_address(buffer)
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
}
