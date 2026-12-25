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

use std::sync::atomic::{AtomicBool, Ordering};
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
    /// Lock-free query of cumulative VRAM overflow spill bytes.
    pub vram_spill_bytes: Arc<dyn Fn() -> u64 + Send + Sync>,
    /// Lock-free query of whether foreground PSO compilation is active.
    pub is_foreground_pso_compiling: Arc<dyn Fn() -> bool + Send + Sync>,
    /// Start saving the backend's caches to disk without waiting for it.
    pub flush_caches: Arc<dyn Fn() + Send + Sync>,
    /// Make the backend skip all rendering from now on, including commands that
    /// are already queued. Must not wait for the render thread.
    pub begin_shutdown: Arc<dyn Fn() + Send + Sync>,
    /// Save whatever the backend's caches gained since the last save, on the
    /// calling thread. Called once the render thread is gone.
    pub finish_caches: Arc<dyn Fn() + Send + Sync>,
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
    /// Set by the first `begin_shutdown`.
    shutting_down: AtomicBool,
    /// Set by the first `shutdown` (or drop).
    shut_down: AtomicBool,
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
            shutting_down: AtomicBool::new(false),
            shut_down: AtomicBool::new(false),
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

    /// Whether [`BackendRenderer::begin_shutdown`] was called.
    #[must_use]
    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::Acquire)
    }

    /// Tell the backend to stop rendering, then run what is left in the queue and
    /// join the render thread.
    ///
    /// The order matters: a heavy game can have a minute of draws and pipeline
    /// compiles queued, and the queue has to be run to the end because it also holds
    /// the last references to backend resources.
    fn stop_render_thread(&self) {
        self.begin_shutdown();
        self.stream.shutdown();
        if !self.shut_down.swap(true, Ordering::AcqRel) {
            if let Some(ref hooks) = self.hooks {
                (hooks.finish_caches)();
            }
        }
    }
}

impl<R: BackendRenderer + 'static> Drop for ThreadedRenderer<R> {
    fn drop(&mut self) {
        self.stop_render_thread();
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
        // Going through the stream would first run everything queued in it. That
        // used to be where closing a game hung, just before `shutdown`.
        if let Some(ref hooks) = self.hooks {
            (hooks.flush_caches)();
        } else {
            self.stream.invoke(|r| r.flush_caches());
        }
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

    fn vram_spill_bytes(&self) -> u64 {
        self.hooks.as_ref().map_or(0, |h| (h.vram_spill_bytes)())
    }

    fn is_foreground_pso_compiling(&self) -> bool {
        self.hooks
            .as_ref()
            .is_some_and(|h| (h.is_foreground_pso_compiling)())
    }

    fn begin_shutdown(&self) {
        if self.shutting_down.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(ref hooks) = self.hooks {
            (hooks.begin_shutdown)();
        }
    }

    fn shutdown(&self) {
        self.stop_render_thread();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Format;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc::{Sender, channel};

    /// What the backend and its hooks did, in order.
    type Log = Arc<Mutex<Vec<&'static str>>>;

    /// A backend whose every resource, window, and pipeline is this type. Draws stop
    /// having an effect once `skip` is set, as in a real backend.
    struct Stub {
        kind: &'static str,
        log: Log,
        skip: Arc<AtomicBool>,
    }

    impl Stub {
        fn part(&self, kind: &'static str) -> Self {
            Self {
                kind,
                log: Arc::clone(&self.log),
                skip: Arc::clone(&self.skip),
            }
        }

        fn note(&self, event: &'static str) {
            self.log.lock().expect("log").push(event);
        }

        fn render(&self) {
            if !self.skip.load(Ordering::Acquire) {
                self.note("draw");
            }
        }
    }

    impl Drop for Stub {
        fn drop(&mut self) {
            if self.kind == "texture" {
                self.note("texture freed");
            }
        }
    }

    impl Texture for Stub {
        fn width(&self) -> i32 {
            1
        }
        fn height(&self) -> i32 {
            1
        }
        fn set_data(&self, _: Vec<u8>) {}
        fn set_data_layer_level(&self, _: Vec<u8>, _: i32, _: i32) {}
        fn set_data_region(&self, _: Vec<u8>, _: i32, _: i32, _: Rectangle<i32>) {}
        fn get_data(&self) -> Vec<u8> {
            Vec::new()
        }
        fn get_data_layer_level(&self, _: i32, _: i32) -> Vec<u8> {
            Vec::new()
        }
        fn copy_to(&self, _: &Self, _: i32, _: i32) {}
        fn copy_to_layer(&self, _: &Self, _: i32, _: i32, _: i32, _: i32) {}
        fn copy_to_region(&self, _: &Self, _: Extents2D, _: Extents2D, _: bool) {}
        fn copy_to_buffer(&self, _: BufferRange, _: i32, _: i32, _: i32) {}
        fn create_view(&self, _: TextureCreateInfo, _: i32, _: i32) -> Self {
            self.part("texture")
        }
        fn set_storage(&self, _: BufferRange) {}
        fn release(&self) {}
    }

    impl Sampler for Stub {}

    impl Program for Stub {
        fn check_program_link(&self, _: bool) -> ProgramLinkStatus {
            ProgramLinkStatus::Success
        }
        fn get_binary(&self) -> Vec<u8> {
            Vec::new()
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }

    impl CounterEvent for Stub {
        fn invalid(&self) -> bool {
            false
        }
        fn set_invalid(&self, _: bool) {}
        fn reserve_for_host_access(&self) -> bool {
            false
        }
        fn flush(&self) {}
        fn poll_result(&self) -> Option<u64> {
            None
        }
    }

    impl ImageArray for Stub {
        type Texture = Self;
        fn set_images(&self, _: i32, _: &[&Self::Texture]) {}
    }

    impl TextureArray for Stub {
        type Texture = Self;
        type Sampler = Self;
        fn set_samplers(&self, _: i32, _: &[&Self::Sampler]) {}
        fn set_textures(&self, _: i32, _: &[&Self::Texture]) {}
    }

    impl Window for Stub {
        type Texture = Self;
        fn present(&self, _: &Self::Texture, _: ImageCrop, _: Box<dyn FnOnce() + Send>) {}
        fn set_size(&self, _: i32, _: i32) {}
        fn change_vsync_mode(&self, _: VSyncMode) {}
        fn set_anti_aliasing(&self, _: AntiAliasing) {}
        fn set_scaling_filter(&self, _: ScalingFilter) {}
        fn set_scaling_filter_level(&self, _: f32) {}
        fn set_color_space_passthrough(&self, _: bool) {}
    }

    impl Pipeline for Stub {
        type Texture = Self;
        type Sampler = Self;
        type Program = Self;
        type CounterEvent = Self;
        type ImageArray = Self;
        type TextureArray = Self;
        fn barrier(&self) {}
        fn begin_transform_feedback(&self, _: PrimitiveTopology) {}
        fn clear_buffer(&self, _: BufferHandle, _: i32, _: i32, _: u32) {}
        fn clear_render_target_color(&self, _: i32, _: i32, _: i32, _: u32, _: ColorF) {}
        fn clear_render_target_depth_stencil(
            &self,
            _: i32,
            _: i32,
            _: f32,
            _: bool,
            _: i32,
            _: i32,
        ) {
        }
        fn command_buffer_barrier(&self) {}
        fn copy_buffer(&self, _: BufferHandle, _: BufferHandle, _: i32, _: i32, _: i32) {}
        fn dispatch_compute(&self, _: i32, _: i32, _: i32) {}
        fn draw(&self, _: i32, _: i32, _: i32, _: i32) {
            self.render();
        }
        fn draw_indexed(&self, _: i32, _: i32, _: i32, _: i32, _: i32) {}
        fn draw_indexed_indirect(&self, _: BufferRange) {}
        fn draw_indexed_indirect_count(&self, _: BufferRange, _: BufferRange, _: i32, _: i32) {}
        fn draw_indirect(&self, _: BufferRange) {}
        fn draw_indirect_count(&self, _: BufferRange, _: BufferRange, _: i32, _: i32) {}
        fn draw_texture(&self, _: &Self::Texture, _: &Self::Sampler, _: Extents2DF, _: Extents2DF) {
        }
        fn end_host_conditional_rendering(&self) {}
        fn end_transform_feedback(&self) {}
        fn set_alpha_test(&self, _: bool, _: f32, _: CompareOp) {}
        fn set_blend_state(&self, _: i32, _: BlendDescriptor) {}
        fn set_blend_state_advanced(&self, _: AdvancedBlendDescriptor) {}
        fn set_depth_bias(&self, _: PolygonModeMask, _: f32, _: f32, _: f32) {}
        fn set_depth_clamp(&self, _: bool) {}
        fn set_depth_mode(&self, _: DepthMode) {}
        fn set_depth_test(&self, _: DepthTestDescriptor) {}
        fn set_face_culling(&self, _: bool, _: Face) {}
        fn set_front_face(&self, _: FrontFace) {}
        fn set_image(&self, _: ShaderStage, _: i32, _: &Self::Texture) {}
        fn set_image_array(&self, _: ShaderStage, _: i32, _: &Self::ImageArray) {}
        fn set_image_array_separate(&self, _: ShaderStage, _: i32, _: &Self::ImageArray) {}
        fn set_index_buffer(&self, _: BufferRange, _: IndexType) {}
        fn set_line_parameters(&self, _: f32, _: bool) {}
        fn set_logic_op_state(&self, _: bool, _: LogicalOp) {}
        fn set_multisample_state(&self, _: MultisampleDescriptor) {}
        fn set_patch_parameters(&self, _: i32, _: &[f32], _: &[f32]) {}
        fn set_point_parameters(&self, _: f32, _: bool, _: bool, _: Origin) {}
        fn set_polygon_mode(&self, _: PolygonMode, _: PolygonMode) {}
        fn set_primitive_restart(&self, _: bool, _: i32) {}
        fn set_primitive_topology(&self, _: PrimitiveTopology) {}
        fn set_program(&self, _: &Self::Program) {}
        fn set_rasterizer_discard(&self, _: bool) {}
        fn set_render_target_color_masks(&self, _: &[u32]) {}
        fn set_render_targets(&self, _: &[Option<&Self::Texture>], _: Option<&Self::Texture>) {}
        fn set_scissors(&self, _: &[Rectangle<i32>]) {}
        fn set_stencil_test(&self, _: StencilTestDescriptor) {}
        fn set_storage_buffers(&self, _: &[BufferAssignment]) {}
        fn set_texture_and_sampler(
            &self,
            _: ShaderStage,
            _: i32,
            _: &Self::Texture,
            _: Option<&Self::Sampler>,
        ) {
        }
        fn set_texture_array(&self, _: ShaderStage, _: i32, _: &Self::TextureArray) {}
        fn set_texture_array_separate(&self, _: ShaderStage, _: i32, _: &Self::TextureArray) {}
        fn set_transform_feedback_buffers(&self, _: &[BufferRange]) {}
        fn set_uniform_buffers(&self, _: &[BufferAssignment]) {}
        fn set_user_clip_distance(&self, _: i32, _: bool) {}
        fn set_vertex_attribs(&self, _: &[VertexAttribDescriptor]) {}
        fn set_vertex_buffers(&self, _: &[VertexBufferDescriptor]) {}
        fn set_viewports(&self, _: &[Viewport]) {}
        fn texture_barrier(&self) {}
        fn texture_barrier_tiled(&self) {}
        fn begin_host_conditional_rendering_event(
            &self,
            _: &Self::CounterEvent,
            _: &Self::CounterEvent,
            _: bool,
        ) {
        }
        fn begin_host_conditional_rendering_value(&self, _: &Self::CounterEvent, _: u64, _: bool) {}
        fn try_host_conditional_rendering_event(
            &self,
            _: &Self::CounterEvent,
            _: &Self::CounterEvent,
            _: bool,
        ) -> bool {
            false
        }
        fn try_host_conditional_rendering_value(
            &self,
            _: &Self::CounterEvent,
            _: u64,
            _: bool,
        ) -> bool {
            false
        }
    }

    impl BackendRenderer for Stub {
        type Texture = Self;
        type Sampler = Self;
        type Program = Self;
        type CounterEvent = Self;
        type ImageArray = Self;
        type TextureArray = Self;
        type Window = Self;
        type Pipeline = Self;
        type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

        fn pipeline(&self) -> &Self::Pipeline {
            self
        }
        fn window(&self) -> &Self::Window {
            self
        }
        fn create_texture(&self, _: TextureCreateInfo) -> Self::Texture {
            self.part("texture")
        }
        fn create_sampler(&self, _: SamplerCreateInfo) -> Self::Sampler {
            self.part("sampler")
        }
        fn create_program(&self, _: &[ShaderSource], _: ShaderInfo) -> Self::Program {
            self.part("program")
        }
        fn create_image_array(&self, _: i32, _: bool) -> Self::ImageArray {
            self.part("image array")
        }
        fn create_texture_array(&self, _: i32, _: bool) -> Self::TextureArray {
            self.part("texture array")
        }
        fn report_counter(&self, _: CounterType, _: f32, _: bool) -> Self::CounterEvent {
            self.part("counter")
        }
        fn load_program_binary(&self, _: &[u8], _: bool, _: ShaderInfo) -> Self::Program {
            self.part("program")
        }
        fn create_buffer(&self, _: i32, _: BufferAccess) -> BufferHandle {
            BufferHandle::NULL
        }
        fn create_buffer_from_host(&self, _: *const u8, _: i32) -> BufferHandle {
            BufferHandle::NULL
        }
        fn create_buffer_sparse(&self, _: &[BufferRange]) -> BufferHandle {
            BufferHandle::NULL
        }
        fn delete_buffer(&self, _: BufferHandle) {
            self.note("buffer freed");
        }
        fn get_buffer_data(&self, _: BufferHandle, _: i32, _: i32) -> Vec<u8> {
            Vec::new()
        }
        fn set_buffer_data(&self, _: BufferHandle, _: i32, _: &[u8]) {}
        fn get_capabilities(&self) -> Capabilities {
            Capabilities::default()
        }
        fn get_hardware_info(&self) -> HardwareInfo {
            HardwareInfo {
                gpu_vendor: String::new(),
                gpu_model: String::new(),
                gpu_driver: String::new(),
            }
        }
        fn prepare_host_mapping(&self, _: usize, _: u64) -> bool {
            false
        }
        fn prefer_threading(&self) -> bool {
            false
        }
        fn get_current_sync(&self) -> u64 {
            0
        }
        fn create_sync(&self, _: u64, _: bool) {}
        fn wait_sync(&self, _: u64) {}
        fn update_counters(&self) {}
        fn pre_frame(&self) {}
        fn reset_counter(&self, _: CounterType) {}
        fn initialize(&mut self, _: GraphicsDebugLevel) {}
        fn background_context_action(&self, action: Box<dyn FnOnce() + Send>, _: bool) {
            action();
        }
        fn set_interrupt_action(&self, _: Box<Self::InterruptAction>) {}
        fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
            None
        }
        fn program_count(&self) -> u32 {
            0
        }
        fn flush_caches(&self) {
            self.note("caches flushed by the render thread");
        }
    }

    fn stub(log: &Log) -> Stub {
        Stub {
            kind: "renderer",
            log: Arc::clone(log),
            skip: Arc::new(AtomicBool::new(false)),
        }
    }

    fn noting(log: &Log, event: &'static str) -> Arc<dyn Fn() + Send + Sync> {
        let log = Arc::clone(log);
        Arc::new(move || log.lock().expect("log").push(event))
    }

    /// A renderer with hooks that write to `log`, like the Vulkan backend's.
    fn hooked(log: &Log) -> ThreadedRenderer<Stub> {
        let backend = stub(log);
        let skip = Arc::clone(&backend.skip);
        let begun = noting(log, "shutdown begun");
        let hooks = DirectBackendHooks {
            wait_sync: Arc::new(|_| {}),
            get_current_sync: Arc::new(|| 0),
            background_action: Arc::new(|action, _| action()),
            get_buffer_data_synced: Arc::new(|_, _, _| Vec::new()),
            get_buffer_device_address: Arc::new(|_| 0),
            vram_usage_mib: Arc::new(|| (0, 0)),
            vram_spill_bytes: Arc::new(|| 0),
            is_foreground_pso_compiling: Arc::new(|| false),
            flush_caches: noting(log, "cache save started"),
            begin_shutdown: Arc::new(move || {
                skip.store(true, Ordering::Release);
                begun();
            }),
            finish_caches: noting(log, "caches saved"),
        };
        ThreadedRenderer::from_existing_with_hooks(backend, Some(hooks))
    }

    /// Keep the render thread busy until something is sent (or the sender is dropped).
    fn block(renderer: &ThreadedRenderer<Stub>) -> Sender<()> {
        let (release, blocked) = channel::<()>();
        renderer.thread().run(move |_| {
            let _ = blocked.recv();
        });
        release
    }

    fn events(log: &Log) -> Vec<&'static str> {
        log.lock().expect("log").clone()
    }

    #[test]
    fn shutdown_skips_queued_rendering_but_frees_every_resource() {
        let log = Log::default();
        let renderer = hooked(&log);
        let texture = renderer.create_texture(TextureCreateInfo {
            width: 1,
            height: 1,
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
        });
        renderer.pipeline().draw(3, 1, 0, 0);
        let _ = renderer.program_count();
        assert_eq!(events(&log), ["draw"], "draws run during the session");

        let release = block(&renderer);
        for _ in 0..1000 {
            renderer.pipeline().draw(3, 1, 0, 0);
        }
        drop(texture);
        renderer.delete_buffer(BufferHandle::NULL);

        // The render thread is stuck, so these calls would never return if they
        // waited for it.
        renderer.flush_caches();
        assert!(!renderer.is_shutting_down());
        renderer.begin_shutdown();
        renderer.begin_shutdown();
        assert!(renderer.is_shutting_down());
        assert_eq!(
            events(&log),
            ["draw", "cache save started", "shutdown begun"]
        );

        release.send(()).expect("render thread waiting");
        renderer.shutdown();
        let expected = [
            "draw",
            "cache save started",
            "shutdown begun",
            "texture freed",
            "buffer freed",
            "caches saved",
        ];
        assert_eq!(events(&log), expected);

        // Neither a second call nor the drop repeats any of it.
        renderer.shutdown();
        renderer.flush_caches();
        drop(renderer);
        assert_eq!(events(&log), expected);
    }

    #[test]
    fn shutdown_tells_the_backend_before_it_drains_the_queue() {
        for explicit in [true, false] {
            let log = Log::default();
            let renderer = hooked(&log);
            let release = block(&renderer);
            renderer.pipeline().draw(3, 1, 0, 0);
            let closer = std::thread::spawn(move || {
                if explicit {
                    renderer.shutdown();
                }
                drop(renderer);
            });
            // The render thread only gets to the draw after this.
            while events(&log).is_empty() {
                std::thread::yield_now();
            }
            drop(release);
            closer.join().expect("shutdown finishes");
            assert_eq!(events(&log), ["shutdown begun", "caches saved"]);
        }
    }

    #[test]
    fn a_backend_without_hooks_flushes_caches_on_its_own_thread() {
        let log = Log::default();
        let backend = stub(&log);
        let calls = Arc::new(AtomicUsize::new(0));
        let renderer = ThreadedRenderer::from_existing(backend);
        let seen = Arc::clone(&calls);
        renderer.thread().run(move |_| {
            seen.fetch_add(1, Ordering::AcqRel);
        });
        renderer.flush_caches();
        assert_eq!(calls.load(Ordering::Acquire), 1, "queue order is kept");
        assert_eq!(events(&log), ["caches flushed by the render thread"]);
        renderer.shutdown();
        assert!(renderer.is_shutting_down());
    }
}
