// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The top-level `Send + Sync` renderer proxy over the batched `BatchStream`
//! and [`RenderThread`].
//!
//! [`ThreadedRenderer`] wraps a backend renderer `R` (either thread-affine such
//! as OpenGL or thread-safe such as Vulkan), which is owned by a dedicated
//! render thread, and exposes the full `Send + Sync` GAL [`Renderer`] interface
//! by batching hot-path commands into zero-allocation recycled slabs. Resource
//! creation returns the `Threaded*` proxies. Mirrors C#
//! `Ryujinx.Graphics.GAL.Multithreading.ThreadedRenderer`.

#![allow(clippy::wildcard_imports)] // The GAL Renderer trait references many types.

use std::sync::{Arc, OnceLock};

use super::batch_stream::{BatchStream, RenderCmd};
use super::render_thread::RenderThread;
use super::threaded_pipeline::ThreadedPipeline;
use super::threaded_resources::{
    ThreadedCounterEvent, ThreadedImageArray, ThreadedProgram, ThreadedSampler, ThreadedTexture,
    ThreadedTextureArray,
};
use crate::enums::*;
use crate::traits::*;
use crate::types::*;

/// Callback that schedules a background closure on the backend's worker pool.
pub type BackgroundActionFn = Arc<dyn Fn(Box<dyn FnOnce() + Send>, bool) + Send + Sync>;

/// Optional direct thread-safe hooks for backends with off-thread sync.
///
/// Used by backends whose synchronization and background compilation primitives
/// (e.g. Vulkan 1.2 timeline semaphores and thread-safe `VkDevice` worker
/// pools) can run off the render thread without stalling command recording.
pub struct DirectBackendHooks {
    /// Wait for guest sync `id` on the calling thread once `create_sync(id)` has
    /// executed on the render thread.
    pub wait_sync: Arc<dyn Fn(u64) + Send + Sync>,
    /// Lock-free query of the current completed GPU sync number.
    pub get_current_sync: Arc<dyn Fn() -> u64 + Send + Sync>,
    /// Dispatch a background action (e.g. async shader/pipeline compilation)
    /// directly onto the backend's worker pool without touching the render thread.
    pub background_action: BackgroundActionFn,
    /// Read buffer bytes directly on the calling thread after `wait_sync` has
    /// already guaranteed GPU completion, bypassing the render-thread command
    /// stream and avoiding mid-frame flushes.
    pub get_buffer_data_synced: Arc<dyn Fn(BufferHandle, i32, i32) -> Vec<u8> + Send + Sync>,
    /// Query a buffer's immutable Vulkan 64-bit device address directly on the
    /// calling thread without flushing or synchronizing the render thread.
    pub get_buffer_device_address: Arc<dyn Fn(BufferHandle) -> u64 + Send + Sync>,
    /// Query live `(used_vram_mib, budget_vram_mib)` on the calling thread
    /// without stalling the render thread (cached at 4 Hz by the backend).
    pub vram_usage_mib: Arc<dyn Fn() -> (u64, u64) + Send + Sync>,
}

/// A render-thread-backed window proxy.
pub struct ThreadedWindow<R: BackendRenderer + 'static> {
    stream: Arc<BatchStream<R>>,
}

impl<R: BackendRenderer + 'static> ThreadedWindow<R> {
    /// Create a window proxy bound directly to `thread`.
    #[must_use]
    pub fn new(thread: Arc<RenderThread<R>>) -> Self {
        Self {
            stream: Arc::new(BatchStream::new(thread, false)),
        }
    }

    /// Create a window proxy sharing `stream` with [`ThreadedRenderer`].
    #[must_use]
    pub(crate) const fn with_stream(stream: Arc<BatchStream<R>>) -> Self {
        Self { stream }
    }
}

impl<R: BackendRenderer + 'static> Window for ThreadedWindow<R> {
    type Texture = ThreadedTexture<R>;

    fn present(
        &self,
        texture: &Self::Texture,
        crop: ImageCrop,
        swap_buffers: Box<dyn FnOnce() + Send>,
    ) {
        self.stream
            .push_present(Arc::clone(texture.inner()), crop, swap_buffers);
    }

    fn set_size(&self, width: i32, height: i32) {
        self.stream.run(move |r| r.window().set_size(width, height));
    }

    fn change_vsync_mode(&self, mode: VSyncMode) {
        self.stream.run(move |r| r.window().change_vsync_mode(mode));
    }

    fn set_anti_aliasing(&self, anti_aliasing: AntiAliasing) {
        self.stream
            .run(move |r| r.window().set_anti_aliasing(anti_aliasing));
    }

    fn set_scaling_filter(&self, filter_type: ScalingFilter) {
        self.stream
            .run(move |r| r.window().set_scaling_filter(filter_type));
    }

    fn set_scaling_filter_level(&self, level: f32) {
        self.stream
            .run(move |r| r.window().set_scaling_filter_level(level));
    }

    fn set_color_space_passthrough(&self, enabled: bool) {
        self.stream
            .run(move |r| r.window().set_color_space_passthrough(enabled));
    }
}

/// Optional direct thread-safe resource-creation hooks.
///
/// Used by backends whose resource constructors (e.g. Vulkan `VkSampler`,
/// `VkImage`, `VkBuffer`, `VkShaderModule`, descriptor-array wrappers) are
/// safe to execute off the render thread without draining the command stream.
#[allow(clippy::type_complexity)]
pub struct DirectResourceHooks<R: BackendRenderer + 'static> {
    /// Direct off-thread `BackendRenderer::create_texture`.
    pub create_texture: Arc<dyn Fn(TextureCreateInfo) -> R::Texture + Send + Sync>,
    /// Direct off-thread `BackendRenderer::create_texture_sparse`.
    pub create_texture_sparse: Arc<dyn Fn(TextureCreateInfo) -> R::Texture + Send + Sync>,
    /// Direct off-thread `BackendRenderer::create_sampler`.
    pub create_sampler: Arc<dyn Fn(SamplerCreateInfo) -> R::Sampler + Send + Sync>,
    /// Direct off-thread `BackendRenderer::create_program`.
    pub create_program: Arc<dyn Fn(&[ShaderSource], ShaderInfo) -> R::Program + Send + Sync>,
    /// Direct off-thread `BackendRenderer::load_program_binary`.
    pub load_program_binary: Arc<dyn Fn(&[u8], bool, ShaderInfo) -> R::Program + Send + Sync>,
    /// Direct off-thread `BackendRenderer::create_image_array`.
    pub create_image_array: Arc<dyn Fn(i32, bool) -> R::ImageArray + Send + Sync>,
    /// Direct off-thread `BackendRenderer::create_texture_array`.
    pub create_texture_array: Arc<dyn Fn(i32, bool) -> R::TextureArray + Send + Sync>,
    /// Direct off-thread `BackendRenderer::create_buffer`.
    pub create_buffer: Arc<dyn Fn(i32, BufferAccess) -> BufferHandle + Send + Sync>,
    /// Direct off-thread `BackendRenderer::create_buffer_from_host_memory`.
    pub create_buffer_from_host_memory: Arc<dyn Fn(usize, i32) -> BufferHandle + Send + Sync>,
}

/// The top-level threaded renderer proxy.
pub struct ThreadedRenderer<R: BackendRenderer + 'static> {
    stream: Arc<BatchStream<R>>,
    pipeline: ThreadedPipeline<R>,
    window: ThreadedWindow<R>,
    hooks: Option<DirectBackendHooks>,
    direct_resources: Option<DirectResourceHooks<R>>,
    cached_caps: OnceLock<Capabilities>,
    cached_hw_info: OnceLock<HardwareInfo>,
}

impl<R: BackendRenderer + 'static> ThreadedRenderer<R> {
    fn from_thread(
        thread: Arc<RenderThread<R>>,
        hooks: Option<DirectBackendHooks>,
        direct_resources: Option<DirectResourceHooks<R>>,
    ) -> Self {
        let direct_reads = hooks.is_some();
        let stream = Arc::new(BatchStream::new(thread, direct_reads));
        Self {
            pipeline: ThreadedPipeline::with_stream(Arc::clone(&stream)),
            window: ThreadedWindow::with_stream(Arc::clone(&stream)),
            stream,
            hooks,
            direct_resources,
            cached_caps: OnceLock::new(),
            cached_hw_info: OnceLock::new(),
        }
    }

    /// Spawn the render thread (which builds the backend renderer via `factory`,
    /// so `R` need not be `Send`) and wrap it.
    #[must_use]
    pub fn new<F>(factory: F) -> Self
    where
        F: FnOnce() -> R + Send + 'static,
    {
        Self::from_thread(Arc::new(RenderThread::new(factory)), None, None)
    }

    /// Spawn the render thread taking ownership of an already-constructed `Send`
    /// backend renderer `renderer` (e.g. a pre-initialized `VulkanRenderer`).
    #[must_use]
    pub fn from_existing(renderer: R) -> Self
    where
        R: Send + 'static,
    {
        Self::from_thread(Arc::new(RenderThread::from_existing(renderer)), None, None)
    }

    /// Spawn the render thread taking ownership of `renderer` with optional
    /// direct thread-safe backend hooks (e.g. lock-free Vulkan timeline waits
    /// and worker-pool shader compilation).
    #[must_use]
    pub fn from_existing_with_hooks(renderer: R, hooks: Option<DirectBackendHooks>) -> Self
    where
        R: Send + 'static,
    {
        Self::from_thread(Arc::new(RenderThread::from_existing(renderer)), hooks, None)
    }

    /// Spawn the render thread taking ownership of `renderer` with both direct
    /// synchronization hooks and direct off-thread resource-creation hooks.
    #[must_use]
    pub fn from_existing_with_direct(
        renderer: R,
        hooks: Option<DirectBackendHooks>,
        direct_resources: Option<DirectResourceHooks<R>>,
    ) -> Self
    where
        R: Send + 'static,
    {
        Self::from_thread(
            Arc::new(RenderThread::from_existing(renderer)),
            hooks,
            direct_resources,
        )
    }

    /// Spawn the render thread with a fallible `factory`, returning its error
    /// if the backend cannot initialize (e.g. headless OpenGL unavailable).
    ///
    /// # Errors
    ///
    /// Returns the error produced by `factory`.
    pub fn try_new<F, E>(factory: F) -> Result<Self, E>
    where
        F: FnOnce() -> Result<R, E> + Send + 'static,
        E: Send + 'static,
    {
        let thread = Arc::new(RenderThread::try_new(factory)?);
        Ok(Self::from_thread(thread, None, None))
    }

    /// The render thread handle (for direct command submission / shutdown).
    #[must_use]
    pub fn thread(&self) -> &Arc<RenderThread<R>> {
        self.stream.thread()
    }
}

impl<R: BackendRenderer + 'static> Drop for ThreadedRenderer<R> {
    fn drop(&mut self) {
        self.stream.shutdown();
    }
}

impl<R: BackendRenderer + 'static> BackendRenderer for ThreadedRenderer<R> {
    type Texture = ThreadedTexture<R>;
    type Sampler = ThreadedSampler<R>;
    type Program = ThreadedProgram<R>;
    type CounterEvent = ThreadedCounterEvent<R>;
    type ImageArray = ThreadedImageArray<R>;
    type TextureArray = ThreadedTextureArray<R>;
    type Window = ThreadedWindow<R>;
    type Pipeline = ThreadedPipeline<R>;
    type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

    fn prefer_threading(&self) -> bool {
        // This *is* the threading layer; do not request another above it.
        false
    }

    fn pipeline(&self) -> &Self::Pipeline {
        &self.pipeline
    }

    fn window(&self) -> &Self::Window {
        &self.window
    }

    fn program_count(&self) -> u32 {
        self.stream.invoke(|r| r.program_count())
    }

    fn initialize(&mut self, log_level: GraphicsDebugLevel) {
        self.stream.run(move |r| r.initialize(log_level));
    }

    fn background_context_action(&self, action: Box<dyn FnOnce() + Send>, always_background: bool) {
        if let Some(ref hooks) = self.hooks {
            (hooks.background_action)(action, always_background);
        } else {
            self.stream
                .run(move |r| r.background_context_action(action, always_background));
        }
    }

    // -- Resource creation (returns `Threaded*` proxies) --

    fn create_texture(&self, info: TextureCreateInfo) -> Self::Texture {
        let (width, height) = (info.width, info.height);
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_texture)(info)
        } else {
            self.stream.invoke(move |r| r.create_texture(info))
        };
        ThreadedTexture::with_stream(Arc::new(backend), Arc::clone(&self.stream), width, height)
    }

    fn create_texture_sparse(&self, info: TextureCreateInfo) -> Self::Texture {
        let (width, height) = (info.width, info.height);
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_texture_sparse)(info)
        } else {
            self.stream.invoke(move |r| r.create_texture_sparse(info))
        };
        ThreadedTexture::with_stream(Arc::new(backend), Arc::clone(&self.stream), width, height)
    }

    fn create_sampler(&self, info: SamplerCreateInfo) -> Self::Sampler {
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_sampler)(info)
        } else {
            self.stream.invoke(move |r| r.create_sampler(info))
        };
        ThreadedSampler::with_stream(Arc::new(backend), Arc::clone(&self.stream))
    }

    fn create_program(&self, shaders: &[ShaderSource], info: ShaderInfo) -> Self::Program {
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_program)(shaders, info)
        } else {
            let owned = shaders.to_vec();
            self.stream.invoke(move |r| r.create_program(&owned, info))
        };
        ThreadedProgram::with_stream(Arc::new(backend), Arc::clone(&self.stream))
    }

    fn create_image_array(&self, size: i32, is_buffer: bool) -> Self::ImageArray {
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_image_array)(size, is_buffer)
        } else {
            self.stream
                .invoke(move |r| r.create_image_array(size, is_buffer))
        };
        ThreadedImageArray::with_stream(Arc::new(backend), Arc::clone(&self.stream))
    }

    fn create_texture_array(&self, size: i32, is_buffer: bool) -> Self::TextureArray {
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.create_texture_array)(size, is_buffer)
        } else {
            self.stream
                .invoke(move |r| r.create_texture_array(size, is_buffer))
        };
        ThreadedTextureArray::with_stream(Arc::new(backend), Arc::clone(&self.stream))
    }

    fn report_counter(
        &self,
        counter_type: CounterType,
        divisor: f32,
        host_reserved: bool,
    ) -> Self::CounterEvent {
        let slot = Arc::new(OnceLock::new());
        self.stream.push(RenderCmd::ReportCounter {
            slot: Arc::clone(&slot),
            counter_type,
            divisor,
            host_reserved,
        });
        ThreadedCounterEvent::from_slot(slot, Arc::clone(&self.stream))
    }

    fn load_program_binary(
        &self,
        program_binary: &[u8],
        has_fragment_shader: bool,
        info: ShaderInfo,
    ) -> Self::Program {
        let backend = if let Some(ref direct) = self.direct_resources {
            (direct.load_program_binary)(program_binary, has_fragment_shader, info)
        } else {
            let owned = program_binary.to_vec();
            self.stream
                .invoke(move |r| r.load_program_binary(&owned, has_fragment_shader, info))
        };
        ThreadedProgram::with_stream(Arc::new(backend), Arc::clone(&self.stream))
    }

    // -- Capabilities / info (cached once after first read-back) --

    fn get_capabilities(&self) -> Capabilities {
        self.cached_caps
            .get_or_init(|| self.stream.invoke(|r| r.get_capabilities()))
            .clone()
    }

    fn get_hardware_info(&self) -> HardwareInfo {
        self.cached_hw_info
            .get_or_init(|| self.stream.invoke(|r| r.get_hardware_info()))
            .clone()
    }

    fn prepare_host_mapping(&self, address: usize, size: u64) -> bool {
        self.stream
            .invoke(move |r| r.prepare_host_mapping(address, size))
    }

    fn get_current_sync(&self) -> u64 {
        self.hooks.as_ref().map_or_else(
            || self.stream.invoke(|r| r.get_current_sync()),
            |hooks| (hooks.get_current_sync)(),
        )
    }

    fn get_buffer_device_address(&self, buffer: BufferHandle) -> u64 {
        if let Some(ref hooks) = self.hooks {
            let addr = (hooks.get_buffer_device_address)(buffer);
            if addr != 0 {
                return addr;
            }
        }
        self.stream
            .invoke(move |r| r.get_buffer_device_address(buffer))
    }

    fn create_buffer_from_host_memory(&self, host_ptr: usize, size: i32) -> BufferHandle {
        if let Some(ref direct) = self.direct_resources {
            return (direct.create_buffer_from_host_memory)(host_ptr, size);
        }
        self.stream
            .invoke(move |r| r.create_buffer_from_host_memory(host_ptr, size))
    }

    fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
        self.stream.invoke(|r| r.screenshot())
    }

    fn flush_caches(&self) {
        if self.stream.thread().is_closed() {
            return;
        }
        self.stream.invoke(|r| r.flush_caches());
    }

    fn flush_commands(&self) {
        self.stream.flush();
    }

    fn dump_diag_stats(&self) {
        if self.stream.thread().is_closed() {
            return;
        }
        self.stream.invoke(|r| r.dump_diag_stats());
    }

    fn vram_usage_mib(&self) -> (u64, u64) {
        self.hooks.as_ref().map_or((0, 0), |h| (h.vram_usage_mib)())
    }

    fn shutdown(&self) {
        self.stream.shutdown();
    }

    // -- Lifecycle hooks --

    fn create_sync(&self, id: u64, strict: bool) {
        self.stream.push_create_sync(id, strict);
    }

    fn update_counters(&self) {
        self.stream.push(RenderCmd::UpdateCounters);
    }

    fn pre_frame(&self) {
        self.stream.push(RenderCmd::PreFrame);
    }

    fn reset_counter(&self, counter_type: CounterType) {
        self.stream.push(RenderCmd::ResetCounter(counter_type));
    }

    fn wait_sync(&self, id: u64) {
        if let Some(ref hooks) = self.hooks {
            // Wait only for `create_sync(id)` to execute on the render thread,
            // then wait on the GPU timeline semaphore on the calling thread so
            // the render thread keeps recording subsequent draws uninterrupted.
            self.stream.wait_sync_created(id);
            (hooks.wait_sync)(id);
        } else {
            self.stream.invoke(move |r| r.wait_sync(id));
        }
    }

    fn set_interrupt_action(&self, _action: Box<Self::InterruptAction>) {
        // Interrupt routing is handled above the GAL; accepted and dropped (the
        // backend renderers treat this as a no-op too).
    }

    // -- Buffers --

    fn create_buffer(&self, size: i32, access: BufferAccess) -> BufferHandle {
        if let Some(ref direct) = self.direct_resources {
            return (direct.create_buffer)(size, access);
        }
        self.stream.invoke(move |r| r.create_buffer(size, access))
    }

    // The GAL contract passes a raw host pointer; reading it requires `unsafe`
    // even in this otherwise-`unsafe`-free crate (the only such site here).
    #[allow(unsafe_code, clippy::not_unsafe_ptr_arg_deref)]
    fn create_buffer_from_host(&self, pointer: *const u8, size: i32) -> BufferHandle {
        let len = usize::try_from(size).unwrap_or(0);
        if let Some(ref direct) = self.direct_resources {
            let handle = (direct.create_buffer)(size, BufferAccess::DEFAULT);
            if len > 0 && !pointer.is_null() {
                // SAFETY: the caller guarantees `pointer` is valid for `len` bytes.
                let slice = unsafe { std::slice::from_raw_parts(pointer, len) };
                self.set_buffer_data(handle, 0, slice);
            }
            return handle;
        }
        let data = if len > 0 && !pointer.is_null() {
            // SAFETY: the caller guarantees `pointer` is valid for `len` bytes.
            unsafe { std::slice::from_raw_parts(pointer, len) }.to_vec()
        } else {
            Vec::new()
        };
        self.stream.invoke(move |r| {
            let handle = r.create_buffer(size, BufferAccess::DEFAULT);
            if !data.is_empty() {
                r.set_buffer_data(handle, 0, &data);
            }
            handle
        })
    }

    fn create_buffer_sparse(&self, storage_buffers: &[BufferRange]) -> BufferHandle {
        let owned = storage_buffers.to_vec();
        self.stream.invoke(move |r| r.create_buffer_sparse(&owned))
    }

    fn delete_buffer(&self, buffer: BufferHandle) {
        self.stream.push(RenderCmd::DeleteBuffer(buffer));
    }

    fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        self.stream
            .invoke(move |r| r.get_buffer_data(buffer, offset, size))
    }

    fn get_buffer_data_synced(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        if let Some(ref hooks) = self.hooks {
            (hooks.get_buffer_data_synced)(buffer, offset, size)
        } else {
            self.stream
                .invoke(move |r| r.get_buffer_data_synced(buffer, offset, size))
        }
    }

    fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        self.stream.with_batch(|batch| {
            let bytes = batch.push_bytes(data);
            batch.cmds.push(RenderCmd::SetBufferData {
                buffer,
                offset,
                bytes,
            });
        });
    }
}
